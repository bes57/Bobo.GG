"""
ScrapeChallengersStats.py — player stats for every Challengers (T2) event of a
year, for the preseason model's valuation of players with no VCT history.

    python3 scrapers/ScrapeChallengersStats.py 2026          # one year
    python3 scrapers/ScrapeChallengersStats.py 2023 2024 ... # several

VLR lists a year's Challengers events at /vcl-<year>; each event's stats page
(/event/stats/<id>/<slug>) has one row per player. Output is one file per
year, data/challengers/vcl_<year>.csv, one row per (event, player):

    eid, slug, player, team, url, maps, rnd, rating, acs, kd, kast, adr, k, d, a, fk, fd

The cells are keyed by VLR's data-col attribute, so a reordered table does not
shift columns. Nothing here feeds the live hub; BuildPreseasonRatings reads
the file for the year before the season it is building.
"""

import os, re, sys, csv, time
from bs4 import BeautifulSoup
from curl_cffi import requests

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "data", "challengers")
COLS    = ["eid", "slug", "player", "team", "url", "maps", "rnd", "rating", "acs",
           "kd", "kast", "adr", "k", "d", "a", "fk", "fd"]


def _get(url):
    for attempt in range(4):
        try:
            r = requests.get(url, impersonate="chrome", timeout=40)
            if r.status_code == 200:
                return r.text
        except Exception:
            pass
        time.sleep(2 + 2 * attempt)
    return None


def event_list(year):
    html = _get(f"https://www.vlr.gg/vcl-{year}")
    if html is None:
        raise SystemExit(f"could not load https://www.vlr.gg/vcl-{year}")
    out = {}
    for a in BeautifulSoup(html, "html.parser").select('a[href^="/event/"]'):
        m = re.match(r"/event/(\d+)/([^/?#]+)", a["href"])
        if m:
            out.setdefault(m.group(1), m.group(2))
    return out


def _page_rows(html, eid, slug):
    soup = BeautifulSoup(html, "html.parser")
    table = next((t for t in soup.find_all("table") if t.select_one("td.mod-player")), None)
    rows = []
    if table is not None:
        for tr in table.select("tbody tr"):
            cell = tr.select_one("td.mod-player")
            link = cell.find("a", href=True) if cell else None
            if not link:
                continue
            name, tag = cell.select_one(".st-pl-name"), cell.select_one(".st-pl-country")
            row = {"eid": eid, "slug": slug,
                   "player": name.get_text(strip=True) if name else "",
                   "team": tag.get_text(strip=True) if tag else "",
                   "url": "https://www.vlr.gg" + link["href"]}
            for td in tr.find_all("td"):
                col = td.get("data-col")
                if col in COLS:
                    row[col] = td.get_text(" ", strip=True).replace("%", "")
            rows.append(row)
    pages = [int(m.group(1)) for a in soup.select('a[href*="page="]')
             for m in [re.search(r"[?&]page=(\d+)", a.get("href", ""))] if m]
    return rows, (max(pages) if pages else 1)


def event_rows(eid, slug):
    """Every player row of the event's stats table. The table is PAGED (110
    rows a page, best rating first): until 2026-12-30 only page 1 was read, so
    a big event lost everyone below about a 1.0 rating — some players had no
    line at all and the rest were compared with only their team's best."""
    base = f"https://www.vlr.gg/event/stats/{eid}/{slug}"
    html = _get(base)
    if html is None:
        return None
    rows, last = _page_rows(html, eid, slug)
    for page in range(2, last + 1):
        time.sleep(0.4)
        html = _get(f"{base}/?page={page}")
        if html is None:
            return None
        more, _ = _page_rows(html, eid, slug)
        rows += more
    seen, out = set(), []
    for r in rows:                      # a player can straddle a page break
        if r["url"] in seen:
            continue
        seen.add(r["url"])
        out.append(r)
    return out


def scrape_year(year):
    events = event_list(year)
    print(f"{year}: {len(events)} Challengers events")
    all_rows, failed = [], []
    for n, (eid, slug) in enumerate(sorted(events.items(), key=lambda kv: int(kv[0]))):
        rows = event_rows(eid, slug)
        if rows is None:
            failed.append(slug)
            continue
        all_rows += rows
        if n % 15 == 0:
            print(f"  {n:3d} {slug}: {len(rows)} players", flush=True)
        time.sleep(0.5)
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"vcl_{year}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    print(f"Saved {path}: {len(all_rows)} rows" + (f" — {len(failed)} events FAILED: {failed}" if failed else ""))


if __name__ == "__main__":
    years = [int(a) for a in sys.argv[1:] if a.isdigit()]
    if not years:
        raise SystemExit("usage: python3 scrapers/ScrapeChallengersStats.py <year> [<year> ...]")
    for y in years:
        scrape_year(y)
