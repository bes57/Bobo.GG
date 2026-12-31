#!/usr/bin/env python3
"""Incremental, resumable VLR match-page enrichment orchestrator (Tier 1).

Reads the existing (read-only) match list from data/match_results.csv and dates
from data/match_dates.json, then for each match that hasn't been enriched yet:
fetch the 3 VLR pages, parse, and write data/enriched/vlr/<MatchID>.json.

Fully isolated: never writes outside data/enriched/, never imported by the app.
Re-running only processes matches that are new since last run (dynamic), so it
slots in right after the site's own scrape step.

Usage:
  python -m scrapers.enriched.enrich                 # enrich all new matches
  python -m scrapers.enriched.enrich --limit 25      # cap this run
  python -m scrapers.enriched.enrich --match 314622  # specific match(es)
  python -m scrapers.enriched.enrich --refresh       # re-enrich existing too
  python -m scrapers.enriched.enrich --rebuild-csv   # only rebuild flat CSVs
  python -m scrapers.enriched.enrich --status        # counts, no fetching
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import vlr_client as C
from .parse import parse_match

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
MATCH_RESULTS = DATA / "match_results.csv"
MATCH_DATES = DATA / "match_dates.json"

OUT_DIR = DATA / "enriched"
VLR_DIR = OUT_DIR / "vlr"
INDEX_PATH = VLR_DIR / "_index.json"
TOMB_PATH = VLR_DIR / "_tombstones.json"

SLEEP_BETWEEN_PAGES = 0.35
SLEEP_BETWEEN_MATCHES = 0.7
CHECKPOINT_EVERY = 20


# --------------------------------------------------------------- helpers -----
def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_json(path: Path, default):
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            return default
    return default


def _save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))
    tmp.replace(path)


def _offseason_match_ids():
    """MatchIDs of the offseason events behind the preseason ratings
    (data/preseason_<year>.json -> offseason_events). They are in
    match_results.csv so the rating solve can read them, but they are not part
    of the Match Data dataset: most are open-qualifier matches between sides
    the site does not otherwise cover."""
    out = set()
    groups = []
    for pf in DATA.glob("preseason_*.json"):
        try:
            groups.append(json.loads(pf.read_text()).get("offseason_events", []))
        except Exception:
            continue
    # ... and every event in data/offseason_manifest.json, used or not: those
    # are offseason matches imported to TEST as rating inputs (Ascension runs,
    # open qualifiers). Unlisted here, 97 of them were enriched into Match Data
    # on 2026-12-30 before the gap was noticed.
    try:
        man = json.loads((DATA / "offseason_manifest.json").read_text())
        groups.append([it["id"] for items in man.values() if isinstance(items, list)
                       for it in items if isinstance(it, dict) and it.get("id")])
    except Exception:
        pass
    for events in groups:
        for eid in events:
            mp = DATA / "maps" / f"{eid}.csv"
            if not mp.exists():
                continue
            with mp.open() as f:
                for row in csv.DictReader(f):
                    mid = (row.get("MatchID") or "").strip()
                    if mid:
                        out.add(mid)
    return out


def load_match_list():
    """Distinct MatchIDs from the existing results file, newest-first by date.

    `n_maps` is how many maps the site already has for the match — the automated
    path uses it to spot a series whose stats VLR has only half-published."""
    dates = _load_json(MATCH_DATES, {})
    skip = _offseason_match_ids()
    seen = {}
    with MATCH_RESULTS.open() as f:
        for row in csv.DictReader(f):
            mid = (row.get("MatchID") or "").strip()
            if not mid or mid in skip:
                continue
            e = seen.setdefault(mid, {"match_id": mid, "date": dates.get(mid),
                                      "_maps": set()})
            mapnum = (row.get("MapNum") or "").strip()
            if mapnum and mapnum != "all":   # "all" is the series aggregate row
                e["_maps"].add(mapnum)
    matches = [{"match_id": e["match_id"], "date": e["date"],
                "n_maps": len(e["_maps"])} for e in seen.values()]
    matches.sort(key=lambda m: (m["date"] or "0000-00-00"), reverse=True)
    return matches


# --------------------------------------------------------------- enrich ------
def enrich_one(match_id: str, date=None):
    """Fetch + parse one match. Returns the record (>=1 map) or None (tombstone)."""
    urls = C.match_urls(match_id)
    html = {}
    for i, (name, url) in enumerate(urls.items()):
        html[name] = C.fetch(url)
        if i < len(urls) - 1:
            time.sleep(SLEEP_BETWEEN_PAGES)
    rec = parse_match(
        match_id, html["overview"], html["economy"], html["performance"],
        date=date, enriched_at=_now(),
    )
    return rec if rec["n_maps"] > 0 else None


def _is_recent(date, days):
    """True if `date` ("YYYY-MM-DD") is within the last `days` days."""
    if not date or not days:
        return False
    cut = (datetime.now(timezone.utc).date() - timedelta(days=days)).isoformat()
    return str(date) >= cut


def run(limit=None, only=None, refresh=False, event=None,
        deadline=None, defer_recent_days=0):
    """Enrich matches that have no JSON yet, newest-first.

    deadline           — time.monotonic() value to stop at (None = no limit).
                         Lets the automated runner cap how long a pass takes.
    defer_recent_days  — matches this recent whose pages have no round data yet
                         are LEFT ALONE instead of tombstoned. VLR publishes
                         round/economy data minutes-to-hours after a match ends,
                         so tombstoning on the automated path would permanently
                         drop matches that simply weren't ready.
    """
    VLR_DIR.mkdir(parents=True, exist_ok=True)
    index = _load_json(INDEX_PATH, {})
    tombstones = _load_json(TOMB_PATH, {})

    if only:
        dates = _load_json(MATCH_DATES, {})
        todo = [{"match_id": str(m), "date": dates.get(str(m))} for m in only]
    else:
        todo = load_match_list()
        if not refresh:
            todo = [m for m in todo
                    if not (VLR_DIR / f"{m['match_id']}.json").exists()
                    and m["match_id"] not in tombstones]

    if limit:
        todo = todo[:limit]

    total = len(todo)
    print(f"[enrich] {total} match(es) to process "
          f"(refresh={refresh}{', only='+str(only) if only else ''})")

    done = fail = tomb = defer = 0
    for n, m in enumerate(todo, 1):
        mid = m["match_id"]
        if deadline is not None and time.monotonic() >= deadline:
            print(f"[enrich] time budget reached — stopping at {n - 1}/{total}")
            break
        try:
            rec = enrich_one(mid, date=m["date"])
            if rec is None:
                if _is_recent(m["date"], defer_recent_days):
                    defer += 1
                    print(f"  [{n}/{total}] {mid}  · no rounds yet — will retry")
                else:
                    tombstones[mid] = {"reason": "no round data", "at": _now()}
                    tomb += 1
                    print(f"  [{n}/{total}] {mid}  · tombstoned (no rounds)")
            elif (_is_recent(m["date"], defer_recent_days)
                  and m.get("n_maps") and rec["n_maps"] < m["n_maps"]):
                # VLR has published only part of the series' per-map stats. Save
                # nothing — a short record would look complete forever, since the
                # incremental pass skips any match that already has a file.
                defer += 1
                print(f"  [{n}/{total}] {mid}  · only {rec['n_maps']}/{m['n_maps']} "
                      f"maps published — will retry")
            else:
                _save_json(VLR_DIR / f"{mid}.json", rec)
                index[mid] = {
                    "date": rec["date"], "event": rec["event"],
                    "team1": rec["team1"]["org"], "team2": rec["team2"]["org"],
                    "n_maps": rec["n_maps"], "enriched_at": rec["enriched_at"],
                }
                done += 1
                print(f"  [{n}/{total}] {mid}  · {rec['n_maps']} map(s) "
                      f"{rec['team1']['org']} vs {rec['team2']['org']}  ({rec['event']})")
        except KeyboardInterrupt:
            print("\n[enrich] interrupted — saving progress…")
            break
        except Exception as e:  # noqa: BLE001
            fail += 1
            print(f"  [{n}/{total}] {mid}  · FAILED: {type(e).__name__}: {e}")
        if n % CHECKPOINT_EVERY == 0:
            _save_json(INDEX_PATH, index)
            _save_json(TOMB_PATH, tombstones)
        time.sleep(SLEEP_BETWEEN_MATCHES)

    _save_json(INDEX_PATH, index)
    _save_json(TOMB_PATH, tombstones)
    print(f"[enrich] done: {done} enriched, {tomb} tombstoned, "
          f"{defer} deferred, {fail} failed")
    return done, tomb, fail


# ------------------------------------------------------- flat CSV exports ----
def rebuild_csvs():
    """Regenerate analyst-friendly flat CSVs from all per-match JSONs."""
    rounds_rows, econ_rows, player_rows, matrix_rows = [], [], [], []
    files = sorted(p for p in VLR_DIR.glob("*.json") if not p.name.startswith("_"))
    for p in files:
        rec = json.loads(p.read_text())
        mid, date, event = rec["match_id"], rec.get("date"), rec.get("event")
        for mp in rec["maps"]:
            base = {"match_id": mid, "map_num": mp["map_num"],
                    "map_name": mp["map_name"], "date": date, "event": event}
            for r in mp["rounds"]:
                rounds_rows.append({**base, "round": r["round"],
                                    "winner_org": r["winner_org"],
                                    "winner_side": r["winner_side"],
                                    "win_condition": r["win_condition"],
                                    "score_after": r["score_after"]})
            for org, e in mp["economy"].items():
                econ_rows.append({**base, "org": org, "pistol_won": e["pistol_won"],
                                  "eco_n": e["eco"]["n"], "eco_won": e["eco"]["won"],
                                  "semi_eco_n": e["semi_eco"]["n"], "semi_eco_won": e["semi_eco"]["won"],
                                  "semi_buy_n": e["semi_buy"]["n"], "semi_buy_won": e["semi_buy"]["won"],
                                  "full_buy_n": e["full_buy"]["n"], "full_buy_won": e["full_buy"]["won"]})
            for pl in mp["players"]:
                player_rows.append({**base, "player": pl["player"], "org": pl["org"],
                                    "player_id": pl["player_id"],
                                    "mk2": pl["multikills"]["2k"], "mk3": pl["multikills"]["3k"],
                                    "mk4": pl["multikills"]["4k"], "mk5": pl["multikills"]["5k"],
                                    "c1v1": pl["clutches"]["1v1"], "c1v2": pl["clutches"]["1v2"],
                                    "c1v3": pl["clutches"]["1v3"], "c1v4": pl["clutches"]["1v4"],
                                    "c1v5": pl["clutches"]["1v5"], "econ": pl["econ"],
                                    "plants": pl["plants"], "defuses": pl["defuses"]})
            for km in mp["kill_matrix"]:
                matrix_rows.append({"match_id": mid, "map_num": mp["map_num"],
                                    "killer": km["killer"], "victim": km["victim"],
                                    "kills": km["kills"], "deaths": km.get("deaths")})

    def write(path, rows, cols):
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    write(OUT_DIR / "round_outcomes.csv", rounds_rows,
          ["match_id", "map_num", "map_name", "round", "winner_org", "winner_side",
           "win_condition", "score_after", "date", "event"])
    write(OUT_DIR / "map_economy.csv", econ_rows,
          ["match_id", "map_num", "map_name", "org", "pistol_won", "eco_n", "eco_won",
           "semi_eco_n", "semi_eco_won", "semi_buy_n", "semi_buy_won",
           "full_buy_n", "full_buy_won", "date", "event"])
    write(OUT_DIR / "player_map_advanced.csv", player_rows,
          ["match_id", "map_num", "map_name", "player", "org", "player_id",
           "mk2", "mk3", "mk4", "mk5", "c1v1", "c1v2", "c1v3", "c1v4", "c1v5",
           "econ", "plants", "defuses", "date", "event"])
    write(OUT_DIR / "kill_matrix.csv", matrix_rows,
          ["match_id", "map_num", "killer", "victim", "kills", "deaths"])
    print(f"[csv] {len(files)} matches -> {len(rounds_rows)} rounds, "
          f"{len(econ_rows)} econ rows, {len(player_rows)} player rows, "
          f"{len(matrix_rows)} matrix rows")


def status():
    matches = load_match_list()
    have = {p.stem for p in VLR_DIR.glob("*.json") if not p.name.startswith("_")}
    tombstones = _load_json(TOMB_PATH, {})
    remaining = [m for m in matches
                 if m["match_id"] not in have and m["match_id"] not in tombstones]
    print(f"[status] total matches in DB: {len(matches)}")
    print(f"         enriched:   {len(have)}")
    print(f"         tombstoned: {len(tombstones)}")
    print(f"         remaining:  {len(remaining)}")


# ----------------------------------------------------------------- cli -------
def main(argv=None):
    ap = argparse.ArgumentParser(description="VLR Tier-1 match enrichment")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--match", nargs="+", default=None, help="specific MatchID(s)")
    ap.add_argument("--refresh", action="store_true", help="re-enrich existing matches")
    ap.add_argument("--rebuild-csv", action="store_true", help="only regenerate flat CSVs")
    ap.add_argument("--status", action="store_true", help="print counts and exit")
    args = ap.parse_args(argv)

    if args.status:
        status()
        return
    if args.rebuild_csv:
        rebuild_csvs()
        return

    run(limit=args.limit, only=args.match, refresh=args.refresh)
    rebuild_csvs()


if __name__ == "__main__":
    sys.exit(main())
