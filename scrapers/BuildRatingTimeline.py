"""
BuildRatingTimeline.py — builds the PUBLIC BenPom v6 rating timeline.

OPERATOR DIRECTIVE 2026-07-30: "deploy v6 to BenPom in BoboGG on all fronts."
This reverses the earlier "v6 stays private" decision. As of that date this
file no longer runs the calendar-decay Massey + intl-weights + CN-shrinkage
pipeline; it runs the exact v6 champion solve (testing_lab v9 protocol
winner), ported NATIVELY — scrapers must not import testing_lab (the lab
harness drags the VCTMM sys.path into the process).

The v6 spec (walk-forward Massey; ratings used for day D are solved from
games with date strictly before D):
  - games-counted consistency decay: each game's weight decays by how many
    games THAT team has played since (information replacement — breaks don't
    burn weight). Results consistent with the team's decayed map winrate
    (HL 16 games) persist with HL 20 games; anomalies decay with HL 12.
    Per-side ages, combined as sqrt(w_winner_side * w_loser_side).
  - margin target sign(rd) * |rd|^0.75 * 2.5
  - year-boundary roster continuity 0.3-style factor: per (team, year)
    carryover = min(overlap_of_5 / 5, 1) between the last event roster of the
    previous active year and the first of the next; applied as
    sqrt(cont_w * cont_l) on prior-year games.
  - ridge 0.5 toward 0 PLUS region-prior ridge 1.5 toward each region's
    PREVIOUS-day solved mean (>=4 rated teams per region group).
  - playoff/grand-final solve weight x1.6; Champions x2.0 with the
    EXACT-SHAPE id guard: only "YYYY_champions" (fullmatch) counts — the
    2026-07-28 corpus backfill added off-season ids (2025_super_champions_cup,
    2023_china_champions_qual) that substring tests would wrongly boost.

CN shrinkage: GONE from the timeline. v6's region-prior ridge (solve-side)
plus the prediction-layer cross-region offsets in data/site_model.json
replace the v10 cluster-offset pipeline entirely.

Outputs (schema unchanged — site pages + the testing-lab harness read these):
  data/rating_timeline.json        (2026, live)
  data/rating_timeline_<year>.json (2023/2024/2025)
    { year, lambda_decay, checkpoints:[{date, ratings:{org:val}}],
      match_events:[{match_id, date, event_id, winner, loser, series_score,
                     maps:[...], winner_before/after/delta,
                     loser_before/after/delta}], generated }
  data/site_model.json — the single source stage 2 wires every prediction
    surface to: {model_version, generated_utc, beta, xregion_offsets,
    region_priors, gf_upper_logit, b_pick, ratings_as_of}.

Semantics notes vs the pre-v6 file:
  - checkpoints[D].ratings = solve INCLUDING day D's games (ref date D);
    match_events[*]_before = the leak-free pre-day solve (games < D) — the
    exact engine daily_r the harness scores against. Within a season the
    pre-day solve at the next match day equals the previous checkpoint, so
    chart dots still sit on the line.
  - checkpoint membership: orgs with >=1 map game in that calendar year on or
    before D (the historical-rankings page drops teams the timeline doesn't
    rate at a cutoff; ghost ratings for long-dead orgs would pollute it).
  - incremental checkpoint reuse is deleted: the vectorized solve rebuilds
    all four years in seconds, and stale checkpoints would fight the
    region-prior chain (each day's solve depends on the previous day's).

Parity gates (run for the deploy; see testing_lab/v9/briefs/deploy_solve.md):
  gate A (--verify-parity): candidate timelines are written to a temp dir,
    testing_lab/engine.py is run in a SUBPROCESS (no import) against those
    candidates, and 20 sampled solved days across 2023-2026 must match this
    file's ratings to <= 1e-9 before anything is promoted into data/.
    Evidence: testing_lab/v9/stats/deploy_solve_parity.json.
  gate B (always on): the beta refit (minimize_scalar, bounded 0.03-0.6, all
    valid completed series to date, engine-parity math) must land in
    [0.115, 0.145] (v9 protocol refit was 0.128512 through 2026-07-28) or the
    build aborts with no files written.

Requires: data/match_dates.json (from ScrapeMatchDates.py)
Usage: python scrapers/BuildRatingTimeline.py [--live] [--verify-parity]
                                              [--dry-run]
"""

import os, sys, json, math, re, subprocess, tempfile
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scrapers"))
from MoreTestingMaybeFiles import ALL_EVENTS, CURRENT_SEASON

# TEAM_REGIONS is the site's own org->region map. It is byte-identical to
# vctmm.benpom.teams.ORG_REGIONS (which is just a re-export of the vendored
# copy of this dict), so the region-prior ridge here matches the lab engine
# exactly; gate A verifies that numerically at deploy time.
# BMR_EVENT_DATES (not the local EVENT_DATES below) drives roster-continuity
# event ordering — same source the lab engine uses.
from BuildMapRatings import TEAM_REGIONS as ORG_REGIONS
from BuildMapRatings import EVENT_DATES as BMR_EVENT_DATES

# Matches on or after this date against a side with no region are excluded
# from the fit. The date is the START OF THE STAGE 2 PLAY-INS (first map
# 2026-08-05), which is the situation this rule is about: non-franchised T2
# sides playing into a T1 event, and from there potentially into Champions.
#
# NOTHING BEFORE THE PLAY-INS IS TOUCHED, and that is the point of the gate,
# not a side effect of it. The same "no region" test also matches ~20 maps
# scattered through 2023-2025 — INTL, EMEA, CN, FRA, "Team", "tarik", parsing
# artifacts that were never orgs — and excluding those re-solves three years
# of history. Real, and a separate cleanup.
#
# Verified at the time of writing: 29 maps removed, all between 2026-08-05
# and 2026-08-09, zero before.
UNGAUGED_FROM = datetime(2026, 8, 1)

DATA_DIR = os.path.join(ROOT, "data")
# BENPOM_OUT_SUFFIX lets the refresh pipeline write a second variant of the
# outputs (e.g. "_not2" = solved with BENPOM_KEEP_UNGAUGED=0) for the hub's
# include-T2 toggle, without touching the canonical files.
_OUT_SUFFIX = os.environ.get("BENPOM_OUT_SUFFIX", "")
OUT_PATH  = os.path.join(DATA_DIR, f"rating_timeline{_OUT_SUFFIX}.json")  # CURRENT_SEASON (live; used by Modern Hub)
SITE_MODEL_PATH = os.path.join(DATA_DIR, f"site_model{_OUT_SUFFIX}.json")

def out_path_for_year(year):
    """Historical years write to rating_timeline_<year>.json. The current
    season (MoreTestingMaybeFiles.CURRENT_SEASON) is live and keeps the bare
    filename so the Modern Hub doesn't need to change."""
    if year == CURRENT_SEASON:
        return OUT_PATH
    return os.path.join(DATA_DIR, f"rating_timeline_{year}.json")

# ── v6 champion constants (do not tune here; retune via the testing lab) ──────
REGS               = ["Americas", "EMEA", "Pacific", "CN"]
HL_CONSISTENT      = 20.0   # games half-life, result consistent with team level
HL_ANOMALY         = 12.0   # games half-life, anomalous result
WR_HALF_LIFE       = 16.0   # games half-life of the running map-winrate used
                            # to classify consistency
RD_POWER           = 0.75
RD_SCALE           = 2.5
RIDGE              = 0.5
REGION_PRIOR_RIDGE = 1.5
CHAMP_MULT         = 2.0
PLAYOFF_MULT       = 1.6
# NB: there is no ROSTER_CONT knob. The year-boundary factor is the MEASURED
# roster carryover, min(overlap/5, 1) (see _build_year_continuity) — mean 0.63
# on this corpus. A `ROSTER_CONT = 0.3` constant sat here until 2026-08-12 and
# was never read by anything; removed rather than left to mislead.
MIN_HIST_GAMES     = 30     # days with fewer prior games get no chain solve
BETA_FIT_BOUNDS    = (0.03, 0.6)
BETA_GATE          = (0.115, 0.155)   # deploy gate B. v6 with no preseason layer refits to 0.1272
                                      # (v9 reference 0.128512); the season chain (2024+ walked
                                      # forward from preseason anchors) refits to 0.1400. Upper bound
                                      # widened from 0.145 on 2026-12-30 to leave the chain the same
                                      # headroom v6 had.
GF_UPPER_LOGIT     = 0.25
PARITY_TOL         = 1e-9
N_PARITY_DAYS      = 20
ENGINE_PROBE = os.path.join(ROOT, "testing_lab", "v9", "scratch", "deploy",
                            "engine_probe.py")

# lambda_decay is kept as a top-level key for schema stability. Under v6 there
# is no calendar decay; this reports the consistent-result games half-life.
LAMBDA_DECAY = math.log(2) / HL_CONSISTENT

# Keep these dates in sync with BuildMapRatings._HISTORICAL_EVENT_DATES —
# they're the real first/last match days per event (from match_dates.json).
# They gate + date-interpolate load_all_games() and MUST NOT change meaning:
# testing_lab/engine.py imports load_all_games() for its frozen frame.
EVENT_DATES = {
    "2023_lock_in":          ("2023-02-13", "2023-03-04"),
    "2023_league":           ("2023-03-25", "2023-05-28"),
    "2023_masters_tokyo":    ("2023-06-10", "2023-06-25"),
    "2023_champions":        ("2023-08-06", "2023-08-26"),
    "2024_kickoff":          ("2024-02-16", "2024-03-03"),
    "2024_china_kickoff":    ("2024-02-22", "2024-03-02"),
    "2024_masters_madrid":   ("2024-03-14", "2024-03-24"),
    "2024_stage1":           ("2024-04-03", "2024-05-12"),
    "2024_china_stage1":     ("2024-04-05", "2024-05-12"),
    "2024_masters_shanghai": ("2024-05-23", "2024-06-09"),
    "2024_stage2":           ("2024-06-15", "2024-07-21"),
    "2024_china_stage2":     ("2024-06-15", "2024-07-20"),
    "2024_champions":        ("2024-08-01", "2024-08-25"),
    "2025_kickoff":          ("2025-01-15", "2025-02-09"),
    "2025_china_kickoff":    ("2025-01-11", "2025-01-25"),
    "2025_masters_bangkok":  ("2025-02-20", "2025-03-02"),
    "2025_stage1":           ("2025-03-21", "2025-05-18"),
    "2025_china_stage1":     ("2025-03-13", "2025-05-04"),
    "2025_masters_toronto":  ("2025-06-07", "2025-06-22"),
    "2025_stage2":           ("2025-07-15", "2025-08-31"),
    "2025_china_stage2":     ("2025-07-03", "2025-08-24"),
    "2025_champions":        ("2025-09-12", "2025-10-05"),
    "2026_kickoff":          ("2026-01-15", "2026-02-16"),
    "2026_china_kickoff":    ("2026-01-21", "2026-02-09"),
    "2026_masters_santiago": ("2026-02-28", "2026-03-15"),
    "2026_stage1":           ("2026-04-01", "2026-05-25"),
}

# Auto-extend with any ALL_EVENTS entry not already covered. Hardcoded entries
# above use real first/last match dates (better date interpolation when
# match_dates.json is missing IDs); new events fall back to the declared
# start/end window from ALL_EVENTS so they aren't silently dropped from the
# timeline by the `eid not in EVENT_DATES` gate in load_all_games().
for _e in ALL_EVENTS:
    _eid = _e.get("id")
    if _eid and _e.get("start") and _e.get("end"):
        EVENT_DATES.setdefault(_eid, (_e["start"], _e["end"]))


# ── Preseason layer (see scrapers/BuildPreseasonRatings.py) ───────────────────

def load_preseason(year=None):
    """data/preseason_<year>.json as a dict, or None when the season has no
    preseason file. The file carries each team's player-sum prior, the roster
    overlap of every past match with the season five, and the list of
    offseason events that feed the season's day-0 solve."""
    year = CURRENT_SEASON if year is None else year
    path = os.path.join(DATA_DIR, f"preseason_{year}.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        print(f"  WARNING: could not read {path}: {e}")
        return None


def _load_offseason_games(pre):
    """Offseason-event maps as games dated on the season's PRESEASON DAY.

    Dating them there is what keeps history untouched: every solve for a day
    before the new season sees a chronological prefix that ends before them,
    so last season's ratings, checkpoints and the beta fit are byte-identical
    with or without this layer. Rows are flagged `pre` so the walk never
    reports them as matches."""
    if not pre:
        return []
    pday = datetime.strptime(pre["preseason_day"], "%Y-%m-%d")
    mr = pd.read_csv(os.path.join(DATA_DIR, "match_results.csv"))
    mr = mr[mr["MapNum"] != "all"].copy()
    mr["MapNum"] = mr["MapNum"].astype(str)
    mr_idx = mr.drop_duplicates(["MatchID", "MapNum"]).set_index(["MatchID", "MapNum"])
    out = []
    for eid in pre.get("offseason_events", []):
        path = os.path.join(DATA_DIR, "maps", f"{eid}.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        df["MapNum"] = df["MapNum"].astype(str)
        df["MapName"] = df["MapName"].astype(str).str.replace("PICK", "", regex=False).str.strip()
        meta = df.groupby(["MatchID", "MapNum"], sort=False).agg(
            orgs=("Org", lambda x: list(x.unique())),
            map_name=("MapName", "first")).reset_index()
        for _, row in meta.iterrows():
            key = (int(row["MatchID"]), row["MapNum"])
            if key not in mr_idx.index:
                continue
            winner = mr_idx.loc[key]["WinnerOrg"]
            losers = [o for o in row["orgs"] if o != winner]
            if not losers or winner not in row["orgs"]:
                continue
            try:
                wr, lr = map(int, str(mr_idx.loc[key]["Score"]).split("-"))
            except Exception:
                continue
            out.append({"match_id": int(row["MatchID"]), "event_id": eid,
                        "map_name": row["map_name"], "winner": winner,
                        "loser": losers[0], "wr": wr, "lr": lr, "date": pday,
                        "_date_known": True, "pre": True})
    scope = (pre.get("params") or {}).get("OFFSEASON_SCOPE", "all")
    if scope != "all":
        al = pre.get("org_aliases") or {}
        T = pre.get("teams", {})
        def kind(o):
            o = al.get(o, o)
            t = T.get(o)
            if t is None:
                return "aux"
            return "est" if (t.get("partner") and t.get("last_rating") is not None) else "open"
        keep = []
        for g in out:
            k = {kind(g["winner"]), kind(g["loser"])}
            # an established team against a side the model knows nothing
            # about says little about the established team
            if scope == "no_est_vs_aux" and k == {"est", "aux"}:
                continue
            if scope == "board_only" and "aux" in k:
                continue
            keep.append(g)
        out = keep
    return out


# ── Data loading ───────────────────────────────────────────────────────────────

def load_all_games(include_offseason=False, offseason_pre="auto"):
    """
    Load every scraped map-level game and attach an actual date.
    Falls back to match_id-rank interpolation within an event if the date
    is not in match_dates.json.
    Returns list of game dicts.

    include_offseason=True appends the current season's offseason games (see
    _load_offseason_games). The DEFAULT stays False on purpose:
    testing_lab/engine.py calls load_all_games() for its frozen frame.
    """
    dates_path = os.path.join(DATA_DIR, "match_dates.json")
    match_dates = {}
    if os.path.exists(dates_path):
        with open(dates_path) as f:
            match_dates = json.load(f)
        print(f"  Loaded {len(match_dates)} match dates from match_dates.json")
    else:
        print("  WARNING: match_dates.json not found — dates will be interpolated")

    mr = pd.read_csv(os.path.join(DATA_DIR, "match_results.csv"))
    mr = mr[mr["MapNum"] != "all"].copy()
    mr["MapNum"] = mr["MapNum"].astype(str)
    mr_idx = mr.set_index(["MatchID", "MapNum"])

    games = []
    # Maps dropped for involving a side we hold no prior on, by org.
    ungauged_drops = {}

    for event in ALL_EVENTS:
        eid  = event["id"]
        path = os.path.join(DATA_DIR, "maps", f"{eid}.csv")
        if not os.path.exists(path):
            continue
        if eid not in EVENT_DATES:
            continue

        df = pd.read_csv(path)
        df["event_id"] = eid
        df["MapNum"]   = df["MapNum"].astype(str)
        df["MapName"]  = df["MapName"].str.replace("PICK", "", regex=False).str.strip()

        meta = df.groupby(["MatchID", "MapNum"]).agg(
            orgs=("Org",     lambda x: list(x.unique())),
            map_name=("MapName",  "first"),
            event_id=("event_id", "first"),
        ).reset_index()

        for _, row in meta.iterrows():
            key = (int(row["MatchID"]), row["MapNum"])
            if key not in mr_idx.index:
                continue
            mr_row = mr_idx.loc[key]
            winner = mr_row["WinnerOrg"]
            losers = [o for o in row["orgs"] if o != winner]
            if not losers:
                continue
            try:
                wr, lr = map(int, str(mr_row["Score"]).split("-"))
            except Exception:
                continue

            mid_str = str(int(row["MatchID"]))
            date_str = match_dates.get(mid_str)  # may be None

            # ── play-in matches against sides we hold no prior on ─────────
            # From the Stage 2 play-ins, non-franchised T2 sides play into
            # T1 events and can reach Champions. They arrive with no
            # history, so a franchised side that plays one is scored against
            # a rating built from a single weekend, which moves ITS rating.
            #
            # They do not enter the fit, and with no games they are solved
            # no rating at all — which is the point: nothing downstream
            # should be able to look one up.
            #
            # Date-gated to the play-ins. The same "no region" test also
            # matches ~20 maps of 2023-2025 junk (INTL, EMEA, "Team",
            # "tarik" — parsing artifacts, never orgs); touching those
            # re-solves three years of history and is a separate cleanup.
            # An UNKNOWN date never qualifies: it would apply the rule to
            # history through the back door.
            _gd = (datetime.strptime(date_str, "%Y-%m-%d")
                   if date_str else None)
            unknown = ([] if (os.environ.get("BENPOM_KEEP_UNGAUGED", "1") != "0"
                              or _gd is None or _gd < UNGAUGED_FROM)
                       else [o for o in (winner, losers[0])
                             if o not in ORG_REGIONS])
            if unknown:
                for o in unknown:
                    ungauged_drops[o] = ungauged_drops.get(o, 0) + 1
                continue

            games.append({
                "match_id":   int(row["MatchID"]),
                "event_id":   eid,
                "map_name":   row["map_name"],
                "winner":     winner,
                "loser":      losers[0],
                "wr":         wr,
                "lr":         lr,
                "date":       datetime.strptime(date_str, "%Y-%m-%d") if date_str else None,
                "_date_known": date_str is not None,
            })

    if ungauged_drops:
        tot = sum(ungauged_drops.values())
        detail = ", ".join(f"{o} {n}" for o, n in
                           sorted(ungauged_drops.items(), key=lambda kv: -kv[1]))
        print(f"  dropped {tot} map(s) involving {len(ungauged_drops)} "
              f"ungauged side(s) — no prior to score against: {detail}")

    # Fill interpolated dates for games without real dates
    gdf = pd.DataFrame(games)
    for eid, (start_str, end_str) in EVENT_DATES.items():
        mask = (gdf["event_id"] == eid) & gdf["date"].isna()
        if not mask.any():
            continue
        start_dt = datetime.strptime(start_str, "%Y-%m-%d")
        end_dt   = datetime.strptime(end_str,   "%Y-%m-%d")
        span     = max(1, (end_dt - start_dt).days)

        mids         = gdf.loc[mask, "match_id"].values
        sorted_uniq  = sorted(set(mids))
        rank_map     = {mid: i for i, mid in enumerate(sorted_uniq)}
        max_rank     = max(rank_map.values()) if rank_map else 1

        for i_row, mid in zip(gdf.index[mask], mids):
            frac = rank_map[mid] / max_rank
            gdf.at[i_row, "date"] = start_dt + timedelta(days=int(frac * span))

    gdf = gdf.dropna(subset=["date"])
    games = gdf.to_dict("records")
    if include_offseason:
        extra = _load_offseason_games(load_preseason() if offseason_pre == "auto"
                                      else offseason_pre)
        if extra:
            print(f"  + {len(extra)} offseason maps dated on the preseason day")
        games = games + extra
    return games


# ── series enrichment (native ports of the harness helpers) ────────────────────

def _stage(match_name):
    """Verbatim port of testing_lab/harness._stage (drives the playoff x1.6)."""
    s = (match_name or "").lower()
    if "grand final" in s:
        return "grand_final"
    if re.search(r"playoff|bracket|upper|lower|semifinal|quarterfinal|round of|"
                 r"knockout|final", s):
        return "playoffs"
    if re.search(r"group|swiss|league|regular|week ", s):
        return "groups"
    return "other"


def _match_names():
    mr = pd.read_csv(os.path.join(DATA_DIR, "match_results.csv"),
                     usecols=["MatchID", "MatchName"])
    return dict(mr.drop_duplicates("MatchID").values)


def _derive_day_matches(games_sorted):
    """(date_s, match_id) -> [game rows], insertion order = solve order."""
    by_day_match = {}
    for g in games_sorted:
        by_day_match.setdefault((g["date_s"], g["match_id"]), []).append(g)
    return by_day_match


def _series_outcome(maps):
    """Winner/loser/map counts for one match, exactly as the old timeline
    derived match_events (harness re-derives validity from these fields)."""
    map_wins, teams_seen = {}, set()
    for g in maps:
        map_wins[g["winner"]] = map_wins.get(g["winner"], 0) + 1
        teams_seen.add(g["winner"])
        teams_seen.add(g["loser"])
    if len(teams_seen) < 2:
        return None
    teams  = list(teams_seen)
    winner = max(teams, key=lambda t: map_wins.get(t, 0))
    loser  = min(teams, key=lambda t: map_wins.get(t, 0))
    return winner, loser, map_wins.get(winner, 0), map_wins.get(loser, 0)


# ── the v6 solver ──────────────────────────────────────────────────────────────

class V6Solver:
    """Native, vectorized replica of testing_lab/engine.py run() games-decay
    branch under the v6 champion config. Gate A checks it against the real
    engine to <= 1e-9 on sampled days at deploy time."""

    def __init__(self, games, preseason="auto"):
        for g in games:
            g["date_s"] = g["date"].strftime("%Y-%m-%d")
        games.sort(key=lambda g: (g["date_s"], g["match_id"]))
        self.games = games
        n_g = len(games)
        self.pre = load_preseason() if preseason == "auto" else preseason
        self.is_pre = np.array([bool(g.get("pre")) for g in games])

        # Team order. The solve pins the scale by replacing the LAST team's
        # equation with sum(r) = 0, so the order is part of the model: orgs
        # that only exist in offseason games are slotted in before the last
        # historical team, never after it. With no games in a prefix such an
        # org solves to exactly 0 and drops out of the sum, which keeps every
        # pre-season solve identical to the solve without them.
        base = sorted({g[k] for g in games if not g.get("pre")
                       for k in ("winner", "loser")})
        extra = sorted(({g["winner"] for g in games} | {g["loser"] for g in games}
                        | set((self.pre or {}).get("teams", {}))) - set(base))
        teams = (base[:-1] + extra + base[-1:]) if base else extra
        self.teams = teams
        # The sum(r) = 0 row runs over the historical teams only. Offseason-only
        # sides carry priors far below zero (open-bracket filler); summing them
        # in would force the pinned team to absorb hundreds of points.
        _extra = set(extra)
        self.sum_row = np.array([0.0 if t in _extra else 1.0 for t in teams])
        self.tidx = {t: i for i, t in enumerate(teams)}
        self.n_t = len(teams)
        self.wi = np.array([self.tidx[g["winner"]] for g in games])
        self.li = np.array([self.tidx[g["loser"]] for g in games])
        rd_raw = np.array([g["wr"] - g["lr"] for g in games], dtype=float)
        rd_t = np.abs(rd_raw) ** RD_POWER * RD_SCALE
        self.rd_t = np.copysign(rd_t, rd_raw)
        self.g_date = np.array([g["date_s"] for g in games])
        self.g_dnum = pd.to_datetime(self.g_date).values.astype("datetime64[D]").astype(int)
        # exact-shape Champions guard (keep: off-season ids must NOT match)
        self.champ = np.array([re.fullmatch(r"\d{4}_champions", g["event_id"])
                               is not None for g in games])
        self.region_idx = np.array(
            [REGS.index(ORG_REGIONS[t]) if ORG_REGIONS.get(t) in REGS else -1
             for t in teams])
        # sides that only appear as offseason opponents of this solver's
        # season (set by the preseason layer; see AUX_OUT_OF_REGION)
        self.pre_aux = np.zeros(len(teams), dtype=bool)
        self.pre_auxset = np.zeros(len(teams), dtype=bool)
        self.pre_aux_ridge = 1.0
        # one constant the season's starting levels sit below last season's
        # closing levels (LEVEL_CENTRE in BuildPreseasonRatings); 0 = none
        self.pre_level = 0.0

        # per-team game rows (chronological because games are sorted)
        self.team_game_rows = defaultdict(list)
        for i, g in enumerate(games):
            self.team_game_rows[g["winner"]].append(i)
            self.team_game_rows[g["loser"]].append(i)

        self._build_series()
        self._build_po()
        self._build_consistency()
        self._build_year_continuity()
        self._build_preseason()

        self.daily_before = {}       # date_s -> r_vec (chain-solved days only)
        self._chain = None
        self._chain_pre = False      # True once _chain was solved inside the preseason season

    # -- series table (native port of harness.load_series validity) ----------
    def _build_series(self):
        names = _match_names()
        self.by_day_match = _derive_day_matches(self.games)
        rows, seen_mid = [], set()
        for (ds, mid), maps in sorted(self.by_day_match.items()):
            if maps[0].get("pre"):
                continue          # offseason games are never scored series
            out = _series_outcome(maps)
            if out is None:
                continue
            w, l, wm, lm = out
            if w not in ORG_REGIONS or l not in ORG_REGIONS:
                continue
            if wm <= lm or wm not in (1, 2, 3):
                continue
            if mid in seen_mid:
                continue
            seen_mid.add(mid)
            mname = names.get(mid, "")
            fmt = {1: "bo1", 2: "bo3", 3: "bo5"}[wm]
            stage = _stage(mname)
            if fmt == "bo5" and stage == "grand_final":
                fmt = "bo5_gf"
            rows.append({"match_id": mid, "date": ds, "winner": w, "loser": l,
                         "fmt": fmt, "stage": stage,
                         "reg_w": ORG_REGIONS[w], "reg_l": ORG_REGIONS[l]})
        self.series = rows
        self.grid_days = sorted({r["date"] for r in rows})

    def _build_po(self):
        stage_by_mid = {r["match_id"]: r["stage"] for r in self.series}
        g_stage = np.array([stage_by_mid.get(g["match_id"], "groups")
                            for g in self.games])
        self.po = np.where(np.isin(g_stage, ("playoffs", "grand_final")),
                           PLAYOFF_MULT, 1.0)

    # -- consistency-conditioned games decay ----------------------------------
    def _build_consistency(self):
        """Per (org, game): was the result consistent with the org's decayed
        map winrate AT THE TIME (HL 16)? Fixes floor-team inflation: wins by
        weak teams (anomalies) age out faster than their losses."""
        lam20 = math.log(2) / HL_CONSISTENT
        lam12 = math.log(2) / HL_ANOMALY
        dec = math.exp(-(math.log(2) / WR_HALF_LIFE))
        self.org_rows, self.org_iswin, self.org_lam = {}, {}, {}
        for org, rows_all in self.team_game_rows.items():
            wr_num = wr_den = 0.0
            lam_arr = np.empty(len(rows_all))
            iswin = np.empty(len(rows_all), dtype=bool)
            for k, ri in enumerate(rows_all):
                won = self.games[ri]["winner"] == org
                wr = wr_num / wr_den if wr_den > 0.5 else 0.5
                ok = (won and wr >= 0.5) or ((not won) and wr < 0.5)
                lam_arr[k] = lam20 if ok else lam12
                iswin[k] = won
                wr_num = wr_num * dec + (1.0 if won else 0.0)
                wr_den = wr_den * dec + 1.0
            self.org_rows[org] = np.array(rows_all)
            self.org_iswin[org] = iswin
            self.org_lam[org] = lam_arr

    # -- year-boundary roster continuity --------------------------------------
    def _build_year_continuity(self):
        """min(roster_overlap/5, 1) between the last event of a team's previous
        active year and the first of the next; multiplies through skipped
        boundaries. Same roster source as the lab engine (data/<eid>.csv +
        BuildMapRatings.EVENT_DATES)."""
        hist = defaultdict(list)
        for ev in ALL_EVENTS:
            eid = ev["id"]
            path = os.path.join(DATA_DIR, f"{eid}.csv")
            if not os.path.exists(path):
                continue
            try:
                df = pd.read_csv(path, usecols=["Org", "ProfileURL"])
            except Exception:
                continue
            end = BMR_EVENT_DATES.get(eid, (None, None))[1]
            if not end:
                continue
            for org, grp in df.groupby("Org"):
                urls = frozenset(grp["ProfileURL"].dropna().unique())
                if urls:
                    hist[org].append((end, eid, urls))
        year_cont = {}
        for org, evs in hist.items():
            evs.sort()
            by_year = defaultdict(list)
            for end, eid, r in evs:
                by_year[int(end[:4])].append((end, eid, r))
            ys = sorted(by_year)
            for i in range(1, len(ys)):
                prev = max(by_year[ys[i - 1]])
                curr = min(by_year[ys[i]])
                year_cont[(org, ys[i])] = min(len(prev[2] & curr[2]) / 5.0, 1.0)
        self.year_cont = year_cont

        # continuity factor per game per possible ref-year, precomputed
        gyears = self.g_date.astype("U4").astype(int)
        ref_years = sorted({int(ds[:4]) for ds in self.g_date} |
                           {datetime.now().year} |
                           ({int(self.pre["year"])} if self.pre else set()))
        cache = {}

        def f(org, gyear, ref_year):
            key = (org, gyear, ref_year)
            if key not in cache:
                v = 1.0
                for by in range(gyear + 1, ref_year + 1):
                    c = self.year_cont.get((org, by))
                    if c is not None:
                        v *= c
                cache[key] = v
            return cache[key]

        self.cw_by_ref, self.cl_by_ref = {}, {}
        for ry in ref_years:
            cw = np.ones(len(self.games))
            cl = np.ones(len(self.games))
            for i, g in enumerate(self.games):
                cw[i] = f(g["winner"], gyears[i], ry)
                cl[i] = f(g["loser"], gyears[i], ry)
            self.cw_by_ref[ry] = cw
            self.cl_by_ref[ry] = cl

    # -- preseason layer --------------------------------------------------------
    def _build_preseason(self):
        """Per-game weights and the per-team prior for the preseason season.
        Everything here is only ever applied when ref_year == self.pre_year."""
        self.pre_year = None
        pre = self.pre
        if not pre:
            return
        prm = pre.get("params", {})
        self.pre_year = int(pre["year"])
        self.pre_k0 = float(prm.get("PRIOR_K", 12.0))
        self.pre_h = float(prm.get("PRIOR_HALF_LIFE", 12.0))
        off_w = float(prm.get("OFFSEASON_WEIGHT", 0.5))
        self.pre_ov_pow = float(prm.get("OVERLAP_POWER", 1.0) or 1.0)
        _lp = prm.get("OVERLAP_LOW_POWER")
        self.pre_ov_low = self.pre_ov_pow if _lp is None else float(_lp)
        self.pre_ov_fade = float(prm.get("OVERLAP_LOW_FADE") or 0.0)
        ov = pre.get("overlap_lt1", {})
        # orgs whose current five is known (the board + every side that
        # played an offseason event) — their past games use roster overlap
        season = set(pre.get("overlap_orgs") or pre.get("teams", {}))
        n = len(self.games)
        # continuity of PAST games for the season's teams = share of that
        # match's five still on the roster. Other orgs keep v6's factor.
        cw = self.cw_by_ref.get(self.pre_year, np.ones(n)).copy()
        cl = self.cl_by_ref.get(self.pre_year, np.ones(n)).copy()
        gm = np.ones(n)
        # the raw share (0..1) behind each weight, kept for the fading
        # one-stayer exponent (1.0 where no overlap applies)
        raw_w, raw_l = np.ones(n), np.ones(n)
        for i, g in enumerate(self.games):
            if g["winner"] in season:
                raw_w[i] = ov.get(f"{g['match_id']}|{g['winner']}", 1.0)
                cw[i] = self._ov_weight(raw_w[i])
            if g["loser"] in season:
                raw_l[i] = ov.get(f"{g['match_id']}|{g['loser']}", 1.0)
                cl[i] = self._ov_weight(raw_l[i])
            if self.is_pre[i]:
                gm[i] = off_w
            elif g["date_s"][:4] >= str(self.pre_year):
                cw[i] = cl[i] = 1.0      # the new season's own games
                raw_w[i] = raw_l[i] = 1.0
        self.pre_cw, self.pre_cl, self.pre_gm = cw, cl, gm
        self.pre_raw_w, self.pre_raw_l = raw_w, raw_l
        # carried results corrected for who left: a per-side shift in rating
        # points (BuildPreseasonRatings "carry_adj"), winner's minus loser's
        ca = pre.get("carry_adj") or {}
        adj_w = np.zeros(n)          # shift from the winner's side
        adj_l = np.zeros(n)          # shift from the loser's side
        if ca:
            pyr = str(self.pre_year)
            for i, g in enumerate(self.games):
                # carried results only: never a game of the season itself
                if not self.is_pre[i] and g["date_s"][:4] >= pyr:
                    continue
                adj_w[i] = ca.get(f"{g['match_id']}|{g['winner']}", 0.0)
                adj_l[i] = ca.get(f"{g['match_id']}|{g['loser']}", 0.0)
        adj = adj_w - adj_l
        # REGION_CARRY (BuildPreseasonRatings): each region's starting level is
        # its closing level minus "region_shift". The priors in the file are
        # already built on the shifted level; last season's cross-region
        # results are shifted to match, so the carried games and the priors
        # agree on the gap. Offseason and new-season games are evidence about
        # the new season and are left as played.
        self.pre_level = float(pre.get("level_shift") or 0.0)
        rs = pre.get("region_shift") or {}
        dv = np.array([float(rs.get(REGS[ri], 0.0)) if 0 <= ri < len(REGS) else 0.0
                       for ri in self.region_idx])
        self.pre_reg_dv = dv
        adj_reg = np.zeros(n)
        if np.any(dv != 0.0):
            old = (~self.is_pre) & (self.g_date.astype("U4") < str(self.pre_year))
            adj_reg = -np.where(old, dv[self.wi] - dv[self.li], 0.0)
        self.pre_adj_w, self.pre_adj_l, self.pre_adj_reg = adj_w, adj_l, adj_reg
        self.pre_adj = adj + adj_reg
        # per-team anchor strength, and the game index a team's season maps
        # count from when fading it (both move when a team is re-anchored on
        # a new five: see reanchor())
        self.pre_k0_t = np.full(self.n_t, self.pre_k0)
        self.pre_era_start = np.zeros(self.n_t, dtype=int)
        self.pre_prior = np.full(self.n_t, np.nan)
        # unrated offseason opponents: region mean + the estimated T2 offset
        aux_k = prm.get("AUX_PRIOR_K")
        self.pre_aux_ridge = float(prm.get("AUX_RIDGE_SCALE", 1.0) or 1.0)
        for org, v in (pre.get("aux_priors") or {}).items():
            if org in self.tidx:
                self.pre_prior[self.tidx[org]] = float(v)
                if org not in pre.get("teams", {}):
                    self.pre_auxset[self.tidx[org]] = True
                # a side we only know as "an unrated team from that region"
                # is a much vaguer statement than a five built from player
                # values: its prior is worth AUX_PRIOR_K maps, not PRIOR_K
                if aux_k is not None:
                    self.pre_k0_t[self.tidx[org]] = float(aux_k)
                # ... and it is not one of the season's teams: it stays out
                # of its region's average (the level every team of the region
                # is gently pulled to) and is held to its own prior instead.
                # Left in, two unrated Pacific sides from a December qualifier
                # sat at -4 inside "the Pacific average" all of 2024.
                if prm.get("AUX_OUT_OF_REGION") and org not in pre.get("teams", {}):
                    self.pre_aux[self.tidx[org]] = True
        self.pre_prior_extra = np.zeros(self.n_t)
        self.pre_extra_fade = float(prm.get("INDIV_OLDER_FADE") or 0.0)
        for org, t in pre.get("teams", {}).items():
            if org in self.tidx and t.get("prior") is not None:
                self.pre_prior[self.tidx[org]] = float(t["prior"])
                self.pre_prior_extra[self.tidx[org]] = float(t.get("prior_extra") or 0.0)
        # games that count toward fading the prior: real new-season games
        self.pre_live = (~self.is_pre) & (self.g_date.astype("U4") == str(self.pre_year))

    def _ov_weight(self, x):
        """Weight of a carried result on one side, from the share of that
        match's five still playing (BuildPreseasonRatings OVERLAP_POWER)."""
        x = float(x)
        return x ** (self.pre_ov_low if x <= 0.2 + 1e-9 else self.pre_ov_pow)

    # -- one solve -------------------------------------------------------------
    def solve(self, n_hist, ref_year, chain, use_prior=True, old_chain=None):
        """Massey solve over the first n_hist games (chronological prefix),
        viewed from a day in ref_year, with region priors from `chain` (the
        previous chain day's solve). Mirrors engine.run()'s inner loop."""
        n_t = self.n_t
        w_w = np.ones(n_hist)
        w_l = np.ones(n_hist)
        for org, rows_arr in self.org_rows.items():
            m = int(np.searchsorted(rows_arr, n_hist, side="left"))
            if m == 0:
                continue
            ago = np.arange(m - 1, -1, -1, dtype=float)
            vals = np.exp(-(self.org_lam[org][:m] * ago))
            rows = rows_arr[:m]
            iw = self.org_iswin[org][:m]
            w_w[rows[iw]] = vals[iw]
            w_l[rows[~iw]] = vals[~iw]
        base = np.sqrt(w_w * w_l)
        in_pre = self.pre_year is not None and ref_year == self.pre_year
        if in_pre:
            cwv, clv = self.pre_cw[:n_hist], self.pre_cl[:n_hist]
            if self.pre_ov_fade and self.pre_ov_low != self.pre_ov_pow:
                # the one-stayer exponent relaxes toward the ordinary one as
                # the team plays the new season (same count as the anchor's fade)
                wi_, li_ = self.wi[:n_hist], self.li[:n_hist]
                live_, gi_ = self.pre_live[:n_hist], np.arange(n_hist)
                pl = np.zeros(n_t)
                np.add.at(pl, wi_[live_ & (gi_ >= self.pre_era_start[wi_])], 1.0)
                np.add.at(pl, li_[live_ & (gi_ >= self.pre_era_start[li_])], 1.0)
                ex = self.pre_ov_pow + (self.pre_ov_low - self.pre_ov_pow) * 0.5 ** (pl / self.pre_ov_fade)
                rw, rl = self.pre_raw_w[:n_hist], self.pre_raw_l[:n_hist]
                mw, ml = rw <= 0.2 + 1e-9, rl <= 0.2 + 1e-9
                cwv, clv = cwv.copy(), clv.copy()
                cwv[mw] = rw[mw] ** ex[wi_[mw]]
                clv[ml] = rl[ml] ** ex[li_[ml]]
            base = base * np.sqrt(cwv * clv)
        elif ref_year in self.cw_by_ref:
            base = base * np.sqrt(self.cw_by_ref[ref_year][:n_hist] *
                                  self.cl_by_ref[ref_year][:n_hist])
        mult = np.where(self.champ[:n_hist], CHAMP_MULT, 1.0)
        mult = mult * self.po[:n_hist]
        w = base * mult
        if in_pre:
            w = w * self.pre_gm[:n_hist]

        wi, li, rdv = self.wi[:n_hist], self.li[:n_hist], self.rd_t[:n_hist]
        if in_pre:
            rdv = rdv + self.pre_adj[:n_hist]
        M = np.zeros((n_t, n_t))
        p = np.zeros(n_t)
        np.add.at(M, (wi, wi), w)
        np.add.at(M, (li, li), w)
        np.add.at(M, (wi, li), -w)
        np.add.at(M, (li, wi), -w)
        np.add.at(p, wi, w * rdv)
        np.add.at(p, li, -w * rdv)
        M[np.diag_indices(n_t)] += RIDGE
        prior = np.zeros(n_t)
        if chain is not None:
            # a chain solved BEFORE the preseason season still carries last
            # season's region levels; the season's own chain already has the
            # REGION_CARRY shift in it
            if old_chain is None:
                old_chain = not (chain is self._chain and self._chain_pre)
            old_chain = bool(old_chain) and in_pre
            for ri_ in range(4):
                m_reg = self.region_idx == ri_
                if in_pre:
                    m_reg = m_reg & ~self.pre_aux
                if m_reg.sum() >= 4:
                    prior[m_reg] = chain[m_reg].mean()
                    if old_chain:
                        prior[m_reg] -= self.pre_reg_dv[m_reg] + self.pre_level
        M[np.diag_indices(n_t)] += REGION_PRIOR_RIDGE
        p += REGION_PRIOR_RIDGE * prior
        if in_pre and use_prior:
            # player-sum prior, worth pre_k0 maps on day 0 and halving every
            # pre_h maps the team plays in the new season
            live = self.pre_live[:n_hist]
            gidx = np.arange(n_hist)
            played = np.zeros(n_t)
            np.add.at(played, wi[live & (gidx >= self.pre_era_start[wi])], 1.0)
            np.add.at(played, li[live & (gidx >= self.pre_era_start[li])], 1.0)
            has = ~np.isnan(self.pre_prior)
            pv = np.where(has, self.pre_prior, 0.0)
            if self.pre_extra_fade:
                # the older season's share of the anchor fades on its own, faster clock
                pv = pv - np.where(has, self.pre_prior_extra * (1.0 - 0.5 ** (played / self.pre_extra_fade)), 0.0)
            k = np.where(has, self.pre_k0_t * 0.5 ** (played / self.pre_h), 0.0)
            M[np.diag_indices(n_t)] += k
            p += k * pv
            # Sides outside the four region groups (open-qualifier teams and
            # their unrated opponents) have no region mean, so the two generic
            # ridges above pull them to 0 — the level of an average partner
            # team. Point those ridges at the side's own prior instead.
            noreg = has & ((self.region_idx < 0) | self.pre_aux)
            p += np.where(noreg, (RIDGE + REGION_PRIOR_RIDGE) * pv, 0.0)
            if self.pre_aux_ridge != 1.0:
                # unrated offseason sides: the hold on their own prior is
                # scaled down so they, not the team they met, take a surprise
                am = noreg & self.pre_auxset
                cut = (1.0 - self.pre_aux_ridge) * (RIDGE + REGION_PRIOR_RIDGE)
                M[np.diag_indices(n_t)] -= np.where(am, cut, 0.0)
                p -= np.where(am, cut * pv, 0.0)
        if not in_pre:
            # v6's scale pin (kept bit-for-bit for seasons without a layer).
            # It replaces the last team's own equation, so that one team
            # absorbs the sum of everyone else; in v6 the last team is a
            # show-match artifact nobody real has played, so real ratings
            # never depended on it. A layered season does not pin at all:
            # the ridge terms make the system full rank, every team keeps
            # its own equation, and the artifact no longer has to soak up
            # the priors' mean (it sat at -50 when it did).
            M[-1, :] = self.sum_row
            p[-1] = 0.0
        try:
            return np.linalg.solve(M, p)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(M, p, rcond=None)[0]

    # -- a team fields a new five during the season ----------------------------
    def reanchor(self, org, start_idx, anchor, k0, overlap, shift, keep_fade=False):
        """From game index start_idx on, `org` is the five it now fields.

        The preseason logic applied at a roster change: every earlier result
        of the org (this season's included) is re-weighted by the share of
        that match's five still playing (`overlap`: game index -> 0..1) and
        shifted for who left (`shift`: game index -> rating points), and the
        org gets a fresh anchor `anchor` worth `k0` maps that fades with the
        maps it plays from here on."""
        t = self.tidx[org]
        for i in self.team_game_rows[org]:
            if i >= start_idx:
                break
            if self.games[i]["winner"] == org:
                self.pre_raw_w[i] = overlap.get(i, 1.0)
                self.pre_cw[i] = self._ov_weight(self.pre_raw_w[i])
                self.pre_adj_w[i] = shift.get(i, 0.0)
            else:
                self.pre_raw_l[i] = overlap.get(i, 1.0)
                self.pre_cl[i] = self._ov_weight(self.pre_raw_l[i])
                self.pre_adj_l[i] = shift.get(i, 0.0)
        self.pre_adj = self.pre_adj_w - self.pre_adj_l + self.pre_adj_reg
        self.pre_prior[t] = float(anchor)
        if keep_fade:
            # the anchor only moves; its weight keeps fading on the schedule
            # it was already on
            return
        self.pre_k0_t[t] = float(k0)
        self.pre_era_start[t] = int(start_idx)

    def anchor_weight(self, org, n_hist):
        """Maps the org's anchor is still worth at game index n_hist."""
        t = self.tidx[org]
        if np.isnan(self.pre_prior[t]):
            return 0.0
        played = sum(1 for i in self.team_game_rows[org]
                     if self.pre_era_start[t] <= i < n_hist and self.pre_live[i])
        return float(self.pre_k0_t[t] * 0.5 ** (played / self.pre_h))

    def _n_hist(self, dnum, inclusive):
        return int(np.searchsorted(self.g_dnum, dnum,
                                   side="right" if inclusive else "left"))

    # -- full walk -------------------------------------------------------------
    def walk(self, today_s, start_day=None, end_day=None, seed_chain=None, follower=None):
        """One chronological pass over every game day 2023->now. Chain solves
        (region-prior carrier + parity surface) happen only on valid-series
        days with >= MIN_HIST_GAMES prior games — exactly the engine's rule.
        Returns {year: (checkpoints, match_events)}.

        start_day / end_day restrict the pass to one season's days, and
        seed_chain is the region-prior carrier its first solve starts from
        (SeasonChain: the levels the previous season closed on)."""
        grid = set(self.grid_days)
        all_days = sorted({g["date_s"] for g in self.games})
        # first game dnum per (org, year) for checkpoint membership
        first_in_year = defaultdict(dict)
        pre_day = (self.pre or {}).get("preseason_day")
        if self.pre_year is not None:
            # the season's board is rated from the preseason day on
            pd0 = int(np.datetime64(pre_day, "D").astype(int))
            for org in self.pre.get("teams", {}):
                if org in self.tidx:
                    first_in_year[org][self.pre_year] = pd0
            if pre_day not in all_days:
                all_days = sorted(all_days + [pre_day])
        if start_day is not None:
            all_days = [d for d in all_days if d >= start_day]
        if end_day is not None:
            all_days = [d for d in all_days if d <= end_day]
        if seed_chain is not None:
            self._chain = np.asarray(seed_chain, dtype=float)
            self._chain_pre = False
        for i, g in enumerate(self.games):
            if self.is_pre[i]:
                continue
            yr = int(g["date_s"][:4])
            for org in (g["winner"], g["loser"]):
                if yr not in first_in_year[org]:
                    first_in_year[org][yr] = self.g_dnum[i]

        out = defaultdict(lambda: ([], []))
        for di, day_s in enumerate(all_days):
            dnum = int(np.datetime64(day_s, "D").astype(int))
            ry = int(day_s[:4])
            n_before = self._n_hist(dnum, inclusive=False)
            if follower is not None and self.pre_year is not None and ry == self.pre_year:
                # teams confirmed on a new five by the matches played so far
                # are re-anchored before today is solved
                follower.before_day(self, day_s, n_before)
            if day_s in grid and n_before >= MIN_HIST_GAMES:
                r_before = self.solve(n_before, ry, self._chain)
                self._chain = r_before
                self._chain_pre = self.pre_year is not None and ry == self.pre_year
                self.daily_before[day_s] = r_before
            else:
                r_before = self.solve(n_before, ry, self._chain)
            r_after = self.solve(self._n_hist(dnum, inclusive=True), ry,
                                 self._chain)

            checkpoints, match_events = out[ry]
            ratings = {}
            for org, fy in first_in_year.items():
                d0 = fy.get(ry)
                if d0 is not None and d0 <= dnum:
                    ratings[org] = round(float(r_after[self.tidx[org]]), 4)
            cp = {"date": day_s, "ratings": ratings}
            if day_s == pre_day:
                cp["preseason"] = True
            checkpoints.append(cp)

            for (ds, mid), maps in self.by_day_match.items():
                if ds != day_s or maps[0].get("pre"):
                    continue
                oc = _series_outcome(maps)
                if oc is None:
                    continue
                winner, loser, w_maps, l_maps = oc
                wb = float(r_before[self.tidx[winner]])
                wa = float(r_after[self.tidx[winner]])
                lb = float(r_before[self.tidx[loser]])
                la = float(r_after[self.tidx[loser]])
                match_events.append({
                    "match_id":      mid,
                    "date":          day_s,
                    "event_id":      maps[0]["event_id"],
                    "winner":        winner,
                    "loser":         loser,
                    "series_score":  f"{w_maps}-{l_maps}",
                    "maps":          [{"map": g["map_name"], "wr": g["wr"],
                                       "lr": g["lr"], "winner": g["winner"]}
                                      for g in maps],
                    "winner_before": round(wb, 4),
                    "winner_after":  round(wa, 4),
                    "winner_delta":  round(wa - wb, 4),
                    "loser_before":  round(lb, 4),
                    "loser_after":   round(la, 4),
                    "loser_delta":   round(la - lb, 4),
                })
            if (di + 1) % 100 == 0 or (di + 1) == len(all_days):
                print(f"  Day {di+1}/{len(all_days)}: {day_s} — "
                      f"{len(out[ry][0][-1]['ratings'])} teams rated")

        # as-of-now chain solve (games strictly before today), like the lab
        # snapshot builder appending `today` to pred_days
        in_window = ((start_day is None or today_s >= start_day)
                     and (end_day is None or today_s <= end_day))
        if in_window and today_s not in self.daily_before:
            dnum = int(np.datetime64(today_s, "D").astype(int))
            n_b = self._n_hist(dnum, inclusive=False)
            if n_b >= MIN_HIST_GAMES:
                r = self.solve(n_b, int(today_s[:4]), self._chain)
                self._chain = r
                self._chain_pre = self.pre_year is not None and int(today_s[:4]) == self.pre_year
                self.daily_before[today_s] = r
        self.asof_day = max(self.daily_before) if self.daily_before else None
        return dict(out)

    # -- prediction-layer fits (engine-parity math) ---------------------------
    def series_arrays(self):
        rat_w = np.full(len(self.series), np.nan)
        rat_l = np.full(len(self.series), np.nan)
        for i, r in enumerate(self.series):
            vec = self.daily_before.get(r["date"])
            if vec is not None:
                rat_w[i] = vec[self.tidx[r["winner"]]]
                rat_l[i] = vec[self.tidx[r["loser"]]]
        fmts = np.array([r["fmt"] for r in self.series])
        return rat_w, rat_l, fmts

    @staticmethod
    def _p_series(pm, fm):
        return np.where(np.isin(fm, ("bo5", "bo5_gf")),
                        pm ** 3 * (1 + 3 * (1 - pm) + 6 * (1 - pm) ** 2),
                        np.where(fm == "bo1", pm, pm ** 2 * (3 - 2 * pm)))

    def refit_beta(self):
        """minimize_scalar bounded fit on ALL valid completed series to date."""
        from scipy.optimize import minimize_scalar
        rat_w, rat_l, fmts = self.series_arrays()
        rdiff = rat_w - rat_l
        valid = ~np.isnan(rdiff)

        def nll(beta):
            pm = 1 / (1 + np.exp(-beta * rdiff[valid]))
            p = self._p_series(pm, fmts[valid])
            return -np.mean(np.log(np.clip(p, 1e-9, 1)))

        beta = float(minimize_scalar(nll, bounds=BETA_FIT_BOUNDS,
                                     method="bounded").x)
        return beta, int(valid.sum())

    def fit_xregion(self, beta):
        """Cross-region additive offsets, CN pinned 0 — the exact
        trading_model/build_model_snapshot.py method."""
        from scipy.optimize import minimize
        rat_w, rat_l, fmts = self.series_arrays()
        rdiff = rat_w - rat_l
        valid = ~np.isnan(rdiff)
        reg_w = np.array([REGS.index(r["reg_w"]) for r in self.series])
        reg_l = np.array([REGS.index(r["reg_l"]) for r in self.series])
        cross = (reg_w != reg_l) & valid

        def nll_off(d3):
            d4 = np.append(d3, 0.0)
            adj = rdiff[cross] + d4[reg_w[cross]] - d4[reg_l[cross]]
            p = self._p_series(1 / (1 + np.exp(-beta * adj)), fmts[cross])
            return -np.mean(np.log(np.clip(p, 1e-9, 1)))

        res = minimize(nll_off, np.zeros(3), method="Nelder-Mead")
        return {reg: round(float(v), 4)
                for reg, v in zip(REGS, np.append(res.x, 0.0))}, int(cross.sum())

    def latest_ratings(self):
        """org -> rating as of self.asof_day, only orgs with game history."""
        vec = self.daily_before[self.asof_day]
        return {t: round(float(vec[self.tidx[t]]), 4)
                for t in self.teams if t in self.team_game_rows}

    def region_priors(self):
        ratings = self.latest_ratings()
        priors = {}
        for reg in REGS:
            vals = [ratings[t] for t in ratings if ORG_REGIONS.get(t) == reg]
            if len(vals) >= 6:
                priors[reg] = round(float(np.percentile(vals, 25)), 4)
        return priors

    def b_pick(self):
        """Picker-winrate logit over all vetoes to date (snapshot method)."""
        v = pd.read_csv(os.path.join(DATA_DIR, "map_vetos.csv"))
        picker = {(int(r.MatchID), str(r.map).strip()): r.team
                  for r in v.itertuples(index=False) if r.action == "pick"}
        n_pick = n_win = 0
        for g in self.games:
            pk = picker.get((g["match_id"], g["map_name"]))
            if pk == g["winner"]:
                n_pick += 1
                n_win += 1
            elif pk == g["loser"]:
                n_pick += 1
        pw = n_win / max(n_pick, 1)
        return round(math.log(pw / (1 - pw)), 4)


# ── season chain: every season solved with its own preseason layer ────────────

SEASON_CLOSES_AT_CHAMPIONS = False   # tested 2026-12-30: closing each season at its Champions final instead of Dec 31 does not help (+0.6m, 90% [-0.3, +1.4], on 1,835 series): the invitationals played after Champions carry a little real information about the orgs


def preseason_years():
    """Seasons that have a preseason file on disk, oldest first."""
    out = []
    for y in range(2020, CURRENT_SEASON + 1):
        if os.path.exists(os.path.join(DATA_DIR, f"preseason_{y}.json")):
            out.append(y)
    return out


def _pday_num(day_s):
    return int(np.datetime64(day_s, "D").astype(int))


class SeasonChain:
    """BenPom walked season by season.

    A season with a preseason file (data/preseason_<year>.json) is solved by
    its own V6Solver carrying that season's preseason layer: the day-0 rating
    is the anchor, and it fades as the season's maps are played, exactly as
    the live season does. Each season starts from where the one before it
    closed: its region-prior carrier is seeded with the previous season's
    closing region levels, and its preseason file was built from the previous
    season's closing ratings (BuildPreseasonRatings reads them from here via
    closing_state). A season with no file (2023: nothing earlier on disk) is
    the plain v6 solve.

    `plain` is always built too: it is the v6 solve with no preseason layer
    anywhere, kept as the reference arm for the labs and for gate A.
    """

    def __init__(self, docs=None, today_s=None, base_games=None, quiet=True,
                 years=None):
        self.today_s = today_s or datetime.now().strftime("%Y-%m-%d")
        self.quiet = quiet
        if base_games is None:
            base_games = self._q(load_all_games, include_offseason=False)
        self.base_games = base_games
        self.plain = V6Solver(list(base_games), preseason=None)
        self.plain_per_year = self._q(self.plain.walk, self.today_s)
        self.docs, self.solvers, self._season_out = {}, {}, {}
        if docs is None:
            docs = {y: load_preseason(y) for y in (years or preseason_years())}
        for y in sorted(docs):
            if docs[y]:
                self.add_season(docs[y])

    def _q(self, fn, *a, **k):
        if not self.quiet:
            return fn(*a, **k)
        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            return fn(*a, **k)

    # -- the solver that owns a season --------------------------------------
    def owner(self, year):
        return self.solvers.get(int(year), self.plain)

    def closing_state(self, year):
        """Where season `year` - 1 closed, as the chain itself rated it:
        (ratings by org, orgs that played that season, region means of the
        last chain day). Everything is read strictly before `year`'s
        preseason day."""
        year = int(year)
        s = self.owner(year - 1)
        pday = f"{year}-01-01"
        # A season closes with its Champions final. Registered events played
        # after it (invitationals in November and December) are next season's
        # rosters trying things out: they stay in the timeline as results, and
        # next season carries them weighted by roster overlap like any other
        # game, but they are not part of what last season's teams "closed on".
        close_day = pday
        if SEASON_CLOSES_AT_CHAMPIONS:
            champs = [g["date_s"] for g in s.games
                      if g["event_id"] == f"{year - 1}_champions"]
            if champs:
                close_day = (datetime.strptime(max(champs), "%Y-%m-%d")
                             + timedelta(days=1)).strftime("%Y-%m-%d")
        dn = _pday_num(close_day)
        n = s._n_hist(dn, inclusive=False)
        # last SERIES day of the season (not an as-of day, which moves with
        # the date the build is run on)
        grid = set(s.grid_days)
        prev_days = [d for d in s.daily_before if d < close_day and d in grid]
        if not prev_days:
            raise RuntimeError(f"no solved day before {close_day}")
        chain = s.daily_before[max(prev_days)]
        # the season's own chain day already carries its layer
        r = s.solve(n, year - 1, chain, old_chain=False)
        rated, played = {}, set()
        for t, rows in s.team_game_rows.items():
            # rated = has a registered game before the season closed
            reg_rows = [j for j in rows if j < n and not s.is_pre[j]]
            if not reg_rows:
                continue
            rated[t] = float(r[s.tidx[t]])
            if any(s.games[j]["date_s"][:4] == str(year - 1) for j in reg_rows):
                played.add(t)
        reg_means = {}
        for ri, reg in enumerate(REGS):
            m = (s.region_idx == ri) & ~s.pre_aux
            if m.sum() >= 4:
                reg_means[reg] = float(chain[m].mean())
        return {"ratings": rated, "played": played, "region_chain_means": reg_means}

    def season_solver(self, doc):
        """A V6Solver for doc's season (its offseason games + its layer) and
        the seed its first solve starts from."""
        games = list(self.base_games) + _load_offseason_games(doc)
        al = doc.get("org_aliases") or {}
        if al:
            # a five that moved to another name (see ALIAS_MIN_SHARED): its
            # results are the board team's; a game between the old and the
            # new name would be the team against itself and is left out
            out = []
            for g in games:
                if g["winner"] in al or g["loser"] in al:
                    w, l = al.get(g["winner"], g["winner"]), al.get(g["loser"], g["loser"])
                    if w == l:
                        continue
                    g = dict(g, winner=w, loser=l)
                out.append(g)
            games = out
        s = V6Solver(games, preseason=doc)
        means = self.closing_state(int(doc["year"]))["region_chain_means"]
        seed = np.zeros(s.n_t)
        for ri, reg in enumerate(REGS):
            if reg in means:
                seed[s.region_idx == ri] = means[reg]
        return s, seed

    def add_season(self, doc):
        year = int(doc["year"])
        s, seed = self.season_solver(doc)
        follower = None
        if (doc.get("params") or {}).get("LINEUP_FOLLOW"):
            # the anchor follows the five a team actually fields
            import BuildPreseasonRatings as _BP
            follower = _BP.LineupFollower(doc)
        self.followers = getattr(self, "followers", {})
        self.followers[year] = follower
        per = self._q(s.walk, self.today_s, start_day=doc["preseason_day"],
                      end_day=f"{year}-12-31", seed_chain=seed, follower=follower)
        self.docs[year] = doc
        self.solvers[year] = s
        self._season_out[year] = per.get(year, ([], []))
        return s

    # -- outputs -------------------------------------------------------------
    @property
    def per_year(self):
        out = dict(self.plain_per_year)
        out.update(self._season_out)
        return out

    @property
    def series(self):
        return self.plain.series

    def series_arrays(self, arm="chain"):
        """(rating of winner, of loser, format) before each valid series.
        arm="plain" is v6 with no preseason layer anywhere."""
        ser = self.plain.series
        rat_w = np.full(len(ser), np.nan)
        rat_l = np.full(len(ser), np.nan)
        for i, r in enumerate(ser):
            s = self.plain if arm == "plain" else self.owner(int(r["date"][:4]))
            vec = s.daily_before.get(r["date"])
            if vec is not None:
                rat_w[i] = vec[s.tidx[r["winner"]]]
                rat_l[i] = vec[s.tidx[r["loser"]]]
        return rat_w, rat_l, np.array([r["fmt"] for r in ser])

    def refit_beta(self, arm="chain"):
        from scipy.optimize import minimize_scalar
        rat_w, rat_l, fmts = self.series_arrays(arm)
        rdiff = rat_w - rat_l
        valid = ~np.isnan(rdiff)

        def nll(beta):
            pm = 1 / (1 + np.exp(-beta * rdiff[valid]))
            p = V6Solver._p_series(pm, fmts[valid])
            return -np.mean(np.log(np.clip(p, 1e-9, 1)))

        beta = float(minimize_scalar(nll, bounds=BETA_FIT_BOUNDS, method="bounded").x)
        return beta, int(valid.sum())

    def fit_xregion(self, beta, arm="chain"):
        from scipy.optimize import minimize
        rat_w, rat_l, fmts = self.series_arrays(arm)
        rdiff = rat_w - rat_l
        valid = ~np.isnan(rdiff)
        ser = self.plain.series
        reg_w = np.array([REGS.index(r["reg_w"]) for r in ser])
        reg_l = np.array([REGS.index(r["reg_l"]) for r in ser])
        cross = (reg_w != reg_l) & valid

        def nll_off(d3):
            d4 = np.append(d3, 0.0)
            adj = rdiff[cross] + d4[reg_w[cross]] - d4[reg_l[cross]]
            p = V6Solver._p_series(1 / (1 + np.exp(-beta * adj)), fmts[cross])
            return -np.mean(np.log(np.clip(p, 1e-9, 1)))

        res = minimize(nll_off, np.zeros(3), method="Nelder-Mead")
        return {reg: round(float(v), 4)
                for reg, v in zip(REGS, np.append(res.x, 0.0))}, int(cross.sum())

    def xregion_asof(self, day_s):
        """Cross-region offsets (and the beta they sit on) fitted on the
        series played strictly before day_s — what the site model would have
        held that morning."""
        from scipy.optimize import minimize, minimize_scalar
        rat_w, rat_l, fmts = self.series_arrays()
        ser = self.plain.series
        rdiff = rat_w - rat_l
        before = np.array([r["date"] < day_s for r in ser])
        valid = ~np.isnan(rdiff) & before
        if valid.sum() < 50:
            return {}

        def nll(beta):
            p = V6Solver._p_series(1 / (1 + np.exp(-beta * rdiff[valid])), fmts[valid])
            return -np.mean(np.log(np.clip(p, 1e-9, 1)))
        beta = float(minimize_scalar(nll, bounds=BETA_FIT_BOUNDS, method="bounded").x)
        reg_w = np.array([REGS.index(r["reg_w"]) for r in ser])
        reg_l = np.array([REGS.index(r["reg_l"]) for r in ser])
        cross = (reg_w != reg_l) & valid
        if cross.sum() < 20:
            return {}

        def nll_off(d3):
            d4 = np.append(d3, 0.0)
            adj = rdiff[cross] + d4[reg_w[cross]] - d4[reg_l[cross]]
            p = V6Solver._p_series(1 / (1 + np.exp(-beta * adj)), fmts[cross])
            return -np.mean(np.log(np.clip(p, 1e-9, 1)))
        res = minimize(nll_off, np.zeros(3), method="Nelder-Mead")
        return {reg: round(float(v), 4) for reg, v in zip(REGS, np.append(res.x, 0.0))}

    def asof_solver(self):
        """The solver that owns today's ratings (falls back to the latest one
        that has a solved day)."""
        s = self.owner(int(self.today_s[:4]))
        if getattr(s, "asof_day", None):
            return s
        for y in sorted(self.solvers, reverse=True):
            if getattr(self.solvers[y], "asof_day", None):
                return self.solvers[y]
        return self.plain


# ── parity gate A (engine subprocess on candidate files) ──────────────────────

def verify_parity(solver, candidate_paths, today_s, evidence_path):
    """Run testing_lab/engine.py in a subprocess against the CANDIDATE
    timeline files and require <= PARITY_TOL agreement on sampled solved days.
    Subprocess (not import): the lab harness drags the VCTMM sys.path."""
    solved_days = sorted(solver.daily_before)
    idx = [round(i * (len(solved_days) - 1) / (N_PARITY_DAYS - 1))
           for i in range(N_PARITY_DAYS)]
    sample_days = sorted({solved_days[i] for i in idx})

    workdir = tempfile.mkdtemp(prefix="benpom_parity_")
    req_path = os.path.join(workdir, "request.json")
    out_path = os.path.join(workdir, "engine_out.json")
    with open(req_path, "w") as f:
        json.dump({"days": sample_days, "today": today_s}, f)
    cmd = [sys.executable, ENGINE_PROBE,
           "--timelines", ",".join(candidate_paths),
           "--days", req_path, "--out", out_path]
    print(f"  [gate A] running engine probe: {' '.join(cmd)}")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-4000:])
        raise RuntimeError("engine probe subprocess failed")
    with open(out_path) as f:
        probe = json.load(f)

    ok = True
    detail = []
    if probe.get("n_games") != len(solver.games):
        ok = False
        detail.append({"error": "game-frame mismatch",
                       "engine_n_games": probe.get("n_games"),
                       "native_n_games": len(solver.games)})
    if probe["teams"] != solver.teams:
        ok = False
        detail.append({"error": "team universe mismatch"})
    eng_days = probe["pred_days_solved"]
    if eng_days != solved_days:
        ok = False
        detail.append({"error": "solved-day grid mismatch",
                       "only_native": sorted(set(solved_days) - set(eng_days))[:5],
                       "only_engine": sorted(set(eng_days) - set(solved_days))[:5]})
    global_max = 0.0
    for d in sample_days:
        if d not in probe["daily"]:
            ok = False
            detail.append({"date": d, "error": "missing from engine daily_r"})
            continue
        diff = float(np.max(np.abs(np.array(probe["daily"][d]) -
                                   solver.daily_before[d])))
        global_max = max(global_max, diff)
        detail.append({"date": d, "max_abs_diff": diff})
        if diff > PARITY_TOL:
            ok = False
    evidence = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "method": ("testing_lab/engine.py run in a subprocess with "
                   "harness.TIMELINE_FILES pointed at the candidate timeline "
                   "JSONs (pre-promotion), v6 champion config, daily_out; "
                   "compared to the native solver's chain solves"),
        "frame": {"engine_file": probe.get("engine_file"),
                  "n_games": len(solver.games),
                  "engine_n_games": probe.get("n_games"),
                  "n_valid_series": len(solver.series),
                  "n_grid_days": len(solver.grid_days),
                  "n_solved_days": len(solved_days),
                  "engine_n_valid_series": probe.get("n_series"),
                  "engine_beta_all_refit": probe.get("beta_all_refit")},
        "gate_a": {"tolerance": PARITY_TOL, "n_sampled_days": len(sample_days),
                   "global_max_abs_diff": global_max, "days": detail,
                   "pass": bool(ok)},
    }
    os.makedirs(os.path.dirname(evidence_path), exist_ok=True)
    return ok, evidence, global_max


# ── compat wrappers (old public API) ──────────────────────────────────────────

def build_year_timeline(all_games, year, existing=None):
    """Full v6 walk, returning (checkpoints, match_events) for one year.
    `existing` is accepted and ignored — incremental reuse is gone (the chain
    solve is seconds, and reused checkpoints would fight the region prior)."""
    solver = V6Solver(list(all_games))
    per_year = solver.walk(datetime.now().strftime("%Y-%m-%d"))
    return per_year.get(year, ([], []))


def build_2026_timeline(all_games, existing=None):
    return build_year_timeline(all_games, 2026, existing=existing)


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    do_parity = "--verify-parity" in sys.argv
    dry_run = "--dry-run" in sys.argv
    if "--live" in sys.argv:
        print("[--live] note: v6 always rebuilds all years (chain solve)")
    today_s = datetime.now().strftime("%Y-%m-%d")

    print("Loading all scraped games with actual dates...")
    all_games = load_all_games(include_offseason=False)
    print(f"Loaded {len(all_games)} map games across all events\n")

    pre_years = preseason_years()
    print(f"Building the season chain (2023-now; preseason layer in "
          f"{', '.join(map(str, pre_years)) or 'no season'})...")
    chain = SeasonChain(today_s=today_s, base_games=all_games, quiet=False)
    plain = chain.plain
    print(f"  {plain.n_t} teams, {len(plain.series)} valid series, "
          f"{len(plain.grid_days)} grid days")
    per_year = chain.per_year
    solver = chain.asof_solver()

    # ── prediction-layer fits ────────────────────────────────────────────────
    beta, n_valid = chain.refit_beta()
    print(f"\nbeta refit (all {n_valid} valid series): {beta:.6f}")

    # gate B — always on. Outside the window means the solve or the data
    # changed in a way v9 never validated: investigate, don't ship.
    if not (BETA_GATE[0] <= beta <= BETA_GATE[1]):
        print(f"GATE B FAILED: beta {beta:.6f} outside {BETA_GATE} — "
              f"no outputs written.")
        sys.exit(1)
    print(f"  gate B pass: {BETA_GATE[0]} <= {beta:.6f} <= {BETA_GATE[1]}")

    xregion, n_cross = chain.fit_xregion(beta)
    print(f"cross-region offsets ({n_cross} series): {xregion}")
    priors = solver.region_priors()
    print(f"region priors (25th pct): {priors}")
    b_pick = plain.b_pick()
    print(f"b_pick: {b_pick}")

    # ── write candidates, then gate A, then promote ─────────────────────────
    years = sorted(per_year)
    cand_dir = os.path.join(DATA_DIR, ".tl_candidates_tmp")
    os.makedirs(cand_dir, exist_ok=True)
    cand_paths = []
    for year in years:
        checkpoints, match_events = per_year[year]
        out = {
            "year":         year,
            "lambda_decay": round(LAMBDA_DECAY, 6),
            "checkpoints":  checkpoints,
            "match_events": match_events,
            "generated":    today_s,
        }
        cp = os.path.join(cand_dir, os.path.basename(out_path_for_year(year)))
        with open(cp, "w") as f:
            json.dump(out, f, separators=(",", ":"))
        cand_paths.append(cp)
        print(f"  candidate {os.path.basename(cp)}: {len(checkpoints)} "
              f"checkpoints, {len(match_events)} match events")

    evidence = None
    if do_parity:
        # Gate A checks the v6 base (no preseason layer) against the lab
        # engine, which knows nothing of the layer: the plain solve's own
        # timelines go to the probe, never the season chain's.
        par_dir = os.path.join(DATA_DIR, ".tl_parity_tmp")
        os.makedirs(par_dir, exist_ok=True)
        par_paths = []
        for year in sorted(chain.plain_per_year):
            cps_, mes_ = chain.plain_per_year[year]
            pp = os.path.join(par_dir, os.path.basename(out_path_for_year(year)))
            with open(pp, "w") as f:
                json.dump({"year": year, "lambda_decay": round(LAMBDA_DECAY, 6),
                           "checkpoints": cps_, "match_events": mes_,
                           "generated": today_s}, f, separators=(",", ":"))
            par_paths.append(pp)
        evidence_path = os.path.join(ROOT, "testing_lab", "v9", "stats",
                                     "deploy_solve_parity.json")
        ok, evidence, gmax = verify_parity(plain, par_paths, today_s,
                                           evidence_path)
        evidence["gate_b"] = {"beta": beta, "bounds": list(BETA_GATE),
                              "v9_reference_refit": 0.128512, "pass": True}
        with open(evidence_path, "w") as f:
            json.dump(evidence, f, indent=1)
        print(f"  [gate A] max |native - engine| over sampled days: {gmax:.3e} "
              f"(tol {PARITY_TOL:.0e}) -> {'PASS' if ok else 'FAIL'}")
        print(f"  evidence: {evidence_path}")
        if not ok:
            print(f"GATE A FAILED — candidates left in {cand_dir}, "
                  f"no outputs promoted.")
            sys.exit(1)

    if dry_run:
        print(f"\n[--dry-run] gates passed; candidates in {cand_dir}, "
              f"data/ untouched.")
        return

    for year, cp in zip(years, cand_paths):
        dest = out_path_for_year(year)
        os.replace(cp, dest)
        print(f"  Saved {os.path.basename(dest)}")
    try:
        os.rmdir(cand_dir)
    except OSError:
        pass

    site_model = {
        "model_version": f"benpom-v6-site-{today_s}",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "beta":            round(beta, 6),
        "xregion_offsets": xregion,
        "region_priors":   priors,
        "gf_upper_logit":  GF_UPPER_LOGIT,
        "b_pick":          b_pick,
        "ratings_as_of":   solver.asof_day,
    }
    with open(SITE_MODEL_PATH, "w") as f:
        json.dump(site_model, f, indent=1)
    print(f"  Saved site_model.json (beta {beta:.6f}, as of {solver.asof_day})")
    # every change of five the ratings acted on (LINEUP_FOLLOW), for the record
    try:
        logs = {str(y): list(fl.log) for y, fl in sorted(getattr(chain, "followers", {}).items()) if fl is not None}
        with open(os.path.join(DATA_DIR, "lineup_changes.json"), "w") as f:
            json.dump(logs, f, ensure_ascii=False, indent=1)
        print(f"  Saved lineup_changes.json ({sum(len(v) for v in logs.values())} changes of five)")
    except Exception as e:
        print(f"  [warn] lineup_changes.json not written: {e}")


if __name__ == "__main__":
    main()
