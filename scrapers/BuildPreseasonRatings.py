"""
BuildPreseasonRatings.py — preseason BenPom priors for the new season.

Run once per offseason (and again whenever rosters / offseason results move):

    python3 scrapers/BuildPreseasonRatings.py --scrape-rosters   # refresh rosters from VLR
    python3 scrapers/BuildPreseasonRatings.py                    # rebuild priors + ratings

What it produces
  data/rosters_<year>.json    season-opening five per team (from VLR team pages)
  data/preseason_<year>.json  per-team player-sum prior, roster overlap of every
                              offseason match, model constants, and (after the
                              timeline solve) the preseason rating + breakdown.

The model (KenPom-shaped: baseline + personnel, calibrated on past seasons)
---------------------------------------------------------------------------
The preseason rating is ONE Massey solve, done by BuildRatingTimeline's
V6Solver as the season's day-0 solve. Four things feed it:

 1. Last season's games, each weighted by ROSTER OVERLAP: the share of the
    five who played that match who are still on the team, and each shifted
    for WHO LEFT (the stayers' individual value at K_Z; see build_priors). (v6's old
    year-boundary continuity compared against the last *registered* event's
    roster, which for ~10 teams a year was an offseason event already played
    by the new roster — continuity read 1.0 for a rebuilt team.)

 2. Offseason games (RBHG, SEN City, Project Blender, Radiant, the Kickoff
    qualifiers, ...) at OFFSEASON_WEIGHT, again scaled by how much of the
    season roster actually played them. They enter the solve as games dated
    on the preseason day, so they never touch last season's ratings.

 3. A per-team PLAYER-SUM PRIOR worth PRIOR_K maps, fading by half every
    PRIOR_HALF_LIFE maps the team plays in the new season:

        prior = region_mean
              + sum over the five of
                  A_TEAM * (old team's rating - its region mean) / 5
                + K_Z    * (player's individual number vs his teammates, shrunk;
                            damage per round since 2026-12-30, see INDIVIDUAL_MEASURE)
              (a player with no rated history who played Challengers the
               year before is valued from that line — a level plus the same
               individual term, read off his T2 team; see T2 PLAYERS by the
               constants. With no Challengers line either he counts ROOKIE on
               a partner team and one fifth of T2_TOP_OFFSET on an open team.)

 4. A T2 BASELINE for sides the solve has never rated. Its default prior for
    an unknown side is 0 — an average partner team — so a qualifier run
    through thirty unknowns would read as beating thirty mid-table
    franchises. Instead:
      * an open-qualifier team's unknown players, and ex-partner sides now in
        the open circuit, sit at region_mean + T2_TOP_OFFSET. That number is
        measured: the 13 T2 sides in the 2026 Stage 2 play-ins closed the
        year at a mean of -2.44 against their region's mean.
      * the unrated open-bracket field sits at region_mean + filler_offset,
        ONE number for all regions that finalize() fits so those sides'
        solved ratings average their own prior (unweighted — weighting by
        maps played weights the sides that kept winning and drags it up).
    Only the filler level floats; everything it is measured against is
    pinned. Letting the open teams' or ex-partners' priors move with it, or
    fitting it per region, leaves the T2 pool free to drift as a block
    (tried: it ran away to +10 in Pacific, whose qualifiers barely touch a
    rated side).

Calibration (season openers 2024/2025/2026, 140 team-seasons, 284 Kickoff
series; see the write-up in data/preseason_<year>.json["calibration"]):
  - regression of first-half strength on returning/incoming/rookie parts gave
    A_TEAM 0.74, K_Z 4.4, ROOKIE -0.31; an incoming veteran's old-team share
    was worth as much as a returner's (0.94 +/- 0.41 vs 0.85 +/- 0.12), i.e.
    no measurable "transfer discount".
  - leave-one-year-out, the player-sum prior alone cut Kickoff log-loss
    0.6937 -> 0.6658 vs the deployed solve at season start (90% CI of the
    difference -49..-8 millinats) and lifted correlation with first-half
    strength 0.47 -> 0.51.
  - offseason weight: x0 and x2+ were both worse than x0.5-x1.
  - prior strength/half-life: flat between 6-24 maps / 6-24 maps; 12/12.
The constants below are deliberately round — three seasons cannot tell 0.74
from 0.75.
"""

import os, sys, json, re, time, math
from collections import defaultdict
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scrapers"))
import MoreTestingMaybeFiles as MTF

DATA_DIR = os.path.join(ROOT, "data")

# ── model constants ───────────────────────────────────────────────────────────
A_TEAM           = 0.75   # share of (old team rating - region mean) a player carries, /5
K_Z              = 8.0    # rating points per 1.00 of VLR rating above teammates.
                          # Regression says 4.4 +/- 2.2; 8 is the top of that range and
                          # scored marginally better on Kickoff series (0.6655 vs 0.6672).
                          # Raised from 4.5 on 2026-12-27: teams that lost one of their
                          # top-2 producers ran 1.1 +/- 0.6 below the 4.5 model.
Z_SHRINK_MAPS    = 10.0   # z reliability = n / (n + this)
MIN_PLAYER_MAPS  = 3      # fewer rated maps than this = "no history"
CROSS_REGION_CREDIT = 1.0 # share of the gap between two regions' levels that a
                          # cross-region signing carries (0 = standing relative to
                          # his old region only). Set to 1 on 2026-12-27 as a stated
                          # assumption, not a finding: three seasons hold 14 such
                          # signings and cannot tell 0 from 1 (free estimate
                          # -1.08 +/- 1.49; full credit scored 0.512 vs 0.516 overall
                          # and +0.34 [-0.24, +1.03] squared error on those 14 teams).
ROOKIE           = -0.3   # no-history player on a partner team, when there are no
                          # Challengers stats for him either (see T2 PLAYERS)
T2_TOP_OFFSET    = -2.5   # a qualifier-winning T2 side vs its region's partner mean.
                          # Measured, not guessed: the 13 T2 sides that reached the
                          # 2026 Stage 2 play-ins closed that year at a mean of
                          # -2.44 (median -3.00) against their region's mean.
FILLER_SEED      = -6.0   # seed for the open-bracket filler level; finalize()
                          # re-estimates it from results (see T2 BASELINE)
T2_EB_ITERS      = 40
# ── T2 PLAYERS: a no-history player who played Challengers the year before ───
# is valued from his own line there instead of the flat number:
#       level + K_Z * (his T2 rating above his T2 teammates, shrunk by rounds)
# Same individual term as a VCT player's, read off his T2 team. Backtest
# (2026-12-29; 146 such players on the 2024-26 season openers, 263 scraped
# Challengers events):
#   - who stood out: team-level coefficient 9.8, 90% [3.7, 16.8], on top of
#     the levels; significant on established teams (8.9) and new orgs (7.7)
#     separately; shuffling the standouts among the same players beat the real
#     thing on squared error in 3% of 300 shuffles.
#   - level: T2 rookies signed by ESTABLISHED teams ran +0.60 [0.25, 0.96] a
#     head above the flat -0.3, robust to the team's rating and last season
#     (the old -0.3 was fit on a pool that was 38% CN players with no
#     history on file, who sit at -0.4). Best fit is a level near +0.2;
#     T2_LEVEL_ESTABLISHED is set lower on purpose — teams with 3+ such
#     rookies missed by anything from -4.6 to +6.5.
#   - new orgs / open teams: no level change supported (-0.02 [-0.35, 0.31]).
#   - raw T2 rating, league-strength-adjusted rating, K/D and the T2 team's
#     own strength added nothing once the standout was in.
# Whole model, Kickoff series at day 0: log-loss 0.6589 -> 0.6486, 90%
# [-18, -3] millinats; favourite won 58.5% -> 64.4%; squared error vs
# first-half strength -0.56 [-0.95, -0.17]. Walk-forward through the first
# half (938 series): -3.5 [-6, -1], better in all three seasons.
T2_LEVEL_ESTABLISHED = -0.08  # level for a T2-known rookie on an established partner team
T2_LEVEL_NEW         = -0.54  # ... on an open team or an org new to the board (= T2_TOP_OFFSET/5,
                              # less the 0.04 an average such player's standout adds back)
T2_SHRINK_ROUNDS     = 220.0  # standout reliability = rounds / (rounds + this); ~10 maps, as Z_SHRINK_MAPS
STAR_LOSS_WEIGHT     = 20.0   # EXTRA charge when a star walks out, on top of the straight-line
STAR_LOSS_BAR        = 0.05   # one: prior -= WEIGHT x sum over last season's final five who left of
                              # (shrunk individual value above BAR). 0 = off.
                              # ON at the owner's call (2026-12-29): he judges the board without it
                              # wrong (LOUD, MIBR too high, PRX too low). It is NOT a backtest win —
                              # the evidence is weak and mixed; keep that distinction when asked.
                              # Effect: LOUD 4th -> 5th, MIBR 10th -> 13th, PRX 11th -> 8th, M8 7th -> 17th.
                              # Against what the model misses the
                              # term is -17.3, 90% [-31.6, -2.3] (25 teams), but by season -41 / -8 /
                              # -2; Kickoff log-loss +1.1 millinats [-2, +4] (no better), rest of the
                              # first half -1.2 [-2, -0]; weights chosen on held-out seasons are
                              # unstable (0 / 30 / 20) and show no held-out gain. The three elite
                              # cases behind it: LOUD 2024 and LEV 2025 after aspas left (-2.3 each),
                              # EG 2024 after Demon1 left (-2.9).
INDIVIDUAL_MEASURE   = "adr"  # what a player's individual number is built from: "adr" = damage per round
                              # minus his own five's on the map; "rating" = VLR rating (the model before
                              # 2026-12-30). VLR rating mixes firepower with staying alive, and only the
                              # firepower travels with the player. Evidence, nothing tuned (same weight
                              # K_Z, spread matched by DAMAGE_SCALE): season openers 2024-26, Kickoff
                              # log-loss -3.7 millinats, team-resampled 90% [-6.4, -1.0]; squared error vs
                              # first-half strength -0.22 [-0.38, -0.07]; the 654 first-half series AFTER
                              # Kickoff -1.3 [-2.0, -0.6], all three seasons. ACS and kills per round do
                              # the same; KAST +6.2, fewer deaths +10.7, assists +9.7 (all worse).
                              # Independent sample, 335 roster changes 2023-26: with both numbers in one
                              # regression of the new five's results, damage +22.3 [14.9, 30.5] and
                              # rating -12.9 [-21.0, -6.5]; same on the 202 mid-season changes that do
                              # not overlap the openers (+17.2 [5.2, 28.3] vs -11.8 [-21.5, -1.7]);
                              # damage ahead of rating in all four years, for the departing player too.
                              # Used in the prior AND the who-left shift. The star-loss charge is left on
                              # the VLR-rating number exactly as the owner set it (moving it to damage
                              # lost the gain on later matches: +0.1 [-1.0, +1.1]).
DAMAGE_SCALE         = 0.0058119  # rating points per 1 ADR above teammates: makes the damage number's
                              # spread over rostered players equal the rating number's (474 players,
                              # 2024-26), so K_Z keeps its meaning
REGION_CARRY         = 0.5    # share of last season's gap BETWEEN Americas, EMEA and Pacific that is
                              # carried into the new season (1 = all of it, the model before 2026-12-30).
                              # Each of the three regions' starting level is moved this far toward their
                              # common mean, in the priors AND in last season's cross-region results
                              # (BuildRatingTimeline "region_shift"), so a team's place inside its own
                              # region is untouched. Evidence, 2024-26 walk-forward: on the 159
                              # international series between the three regions every step of shrinking
                              # the carried gap lowered log-loss in all three seasons and every step of
                              # widening it raised it (x0.75 -1.8 millinats, x0.5 -3.3, x0 -5.2, x1.25
                              # +2.1); first international of the year (32 series) x0.5 -10.2, all three
                              # seasons. Fitted weight on the carried gap, with the rest of the rating
                              # free to rescale: -0.48, 90% [-2.27, +0.63]. Model-free: a pair of
                              # regions' head-to-head map margin one year against the next, 9
                              # pair-years, slope -0.22 [-0.38, +0.51]. Zero fits best but only ~2.3:1
                              # over full carry, and three seasons cannot tell 0 from 0.5; 0.5 is the
                              # fit-weighted middle (~0.4). Re-checked 2026-12-30 on the quantity this
                              # constant actually multiplies (each region's AVERAGE level among Kickoff
                              # teams vs the three-region mean, season-only Massey): carry-over into the
                              # first half +0.74 (by season +0.99/+0.55/+0.56), into the full season
                              # +0.33 (+0.44/+0.06/+0.92); squared miss of the region level is lowest at
                              # 0.75 (first half) and 0.25-0.5 (full season), and 0.5 is the best of the
                              # two combined. Win-based estimators say less, level-based say more; 0.25
                              # and 0.75 cannot be told apart from 0.5. No major-region cross-play in
                              # the 2026 offseason, so nothing newer to learn from. CN is NOT in the group: its gap has widened
                              # every year (fitted weight 2.5 [1.84, 3.24]).
REGION_CARRY_GROUP   = ("Americas", "EMEA", "Pacific")
WHO_LEFT_WEIGHT      = 1.0    # carried results shifted for who left, as a multiple of K_Z (0 = off).
                              # On the three season openers ALONE this cannot be told from nothing:
                              # Kickoff log-loss -0.7 millinats [-3, +2]; first-half map-margin squared
                              # error -0.086 [-0.262, +0.086] on 2,249 maps (better in 79% of resamples;
                              # 2024 and 2025 better, 2026 not). It is on because the mechanism is
                              # confirmed on a larger sample at exactly this weight (see WHO LEFT in
                              # build_priors) and it adds no constant. Set to 0 to drop it.
T2_TEAM_MIN_ROUNDS   = 30     # rounds in an event before a player counts toward his T2 team's average
PLAYER_WINDOW_D  = 400    # days of history behind a player's value
PRIOR_K          = 24.0   # prior strength in map-equivalents. Flat 6-24 in backtest
                          # (24: 0.6644, 12: 0.6672); the high end leans on the roster
                          # as it is now over results earned by players who have left.
PRIOR_HALF_LIFE  = 12.0   # maps played in the new season per halving of the prior
OFFSEASON_WEIGHT = 1.0    # an offseason map counts like a regular map. Was 0.5 until
                          # 2026-12-27. Per-team test on the 2024-26 offseasons (57
                          # teams with 3+ maps): what the season showed beyond the
                          # no-offseason rating, regressed on the move full-weight
                          # offseason games imply, has slope 1.44 [0.86, 2.06] — half
                          # weight is outside that interval. Kickoff series log-loss
                          # is flat from x0.25 to x2 (best at x1: 0.6621); x4 is worse.

# Offseason events that feed the season's preseason solve. They are NOT in
# ALL_EVENTS on purpose: they never enter last season's timeline. Files live
# in data/{maps,series}/<id>.csv like every other event.
OFFSEASON_EVENTS = {
    2027: ["2026_rbhg", "2026_sen_city", "2026_project_blender",
           "2026_radiant_intl", "2026_shanghai_masters", "2026_gwangju",
           "2026_china_threshold", "2026_vcnt_s7_finals",
           "2027_kq_americas", "2027_kq_emea", "2027_kq_pacific"],
}

# Display labels (team cards list these matches under "Recent matches").
OFFSEASON_EVENT_LABELS = {
    "2026_rbhg": "Red Bull Home Ground 2026", "2026_sen_city": "SEN City Classic 2026",
    "2026_project_blender": "Project Blender 2026",
    "2026_radiant_intl": "Radiant Invitational 2026",
    "2026_shanghai_masters": "Shanghai Esports Masters 2026",
    "2026_gwangju": "Gwangju Esports Series 2026",
    "2026_china_threshold": "China Threshold 2026",
    "2026_vcnt_s7_finals": "China National Tournament S7",
    "2027_kq_americas": "Americas Kickoff Qualifier",
    "2027_kq_emea": "EMEA Kickoff Qualifier",
    "2027_kq_pacific": "Pacific Kickoff Qualifier",
}

# Territory of an offseason event, used to place unrated sides seen in it.
OFFSEASON_EVENT_REGION = {
    "2027_kq_americas": "Americas", "2027_kq_emea": "EMEA", "2027_kq_pacific": "Pacific",
    "2026_project_blender": "EMEA", "2026_china_threshold": "CN",
    "2026_vcnt_s7_finals": "CN", "2026_gwangju": "Pacific",
}

# VLR team pages for the season's board (org code -> (vlr team id, slug)).
TEAM_PAGES = {
    2027: {
        "100T": (120, "100-thieves"), "G2": (11058, "g2-esports"), "KRÜ": (2355, "kr-esports"),
        "LEV": (2359, "leviat-n"), "LOUD": (6961, "loud"), "MIBR": (7386, "mibr"),
        "NRG": (1034, "nrg"), "SEN": (2, "sentinels"), "SRB": (9353, "shopify-rebellion-black"),
        "2G": (15072, "2game-esports"), "9ZG": (367, "9z-globant"), "YFP": (5038, "yfp"),
        "BBL": (397, "bbl-esports"), "FNC": (2593, "fnatic"), "FUT": (1184, "fut-esports"),
        "M8": (12694, "gentle-mates"), "KC": (8877, "karmine-corp"), "TH": (1001, "team-heretics"),
        "TL": (474, "team-liquid"), "VIT": (2059, "team-vitality"), "BAR": (14461, "bar-a-esports"),
        "MDR": (7967, "mandatory"), "MMM": (23069, "mix-my-miks"), "GS": (4572, "galatasaray"),
        "CR": (277, "crazy-raccoon"), "FS": (4050, "full-sense"), "GAM": (23700, "gam-esports"),
        "GEN": (17, "gen-g"), "PRX": (624, "paper-rex"), "RRQ": (878, "rex-regum-qeon"),
        "T1": (14, "t1"), "ZETA": (5448, "zeta-division"), "VL": (11229, "varrel"),
        "QTD": (18299, "qt-dig"), "XIP": (17167, "xipto-esports"), "SP": (623, "sharper-esports"),
        "AG": (1119, "all-gamers"), "EDG": (1120, "edward-gaming"), "BLG": (12010, "bilibili-gaming"),
        "JDG": (13576, "jd-gaming"), "TE": (12685, "trace-esports"), "TYL": (731, "tyloo"),
        "WBG": (1224, "weibo-gaming"), "XLG": (13581, "xi-lai-gaming"),
        "DRG": (11981, "dragon-ranger-gaming"), "NOVA": (12064, "nova-esports"),
        "AQ": (19531, "any-questions-gaming"), "AT": (20603, "a-team"),
    },
}


def rosters_path(year):   return os.path.join(DATA_DIR, f"rosters_{year}.json")
def preseason_path(year): return os.path.join(DATA_DIR, f"preseason_{year}.json")
def preseason_day(year):  return f"{year}-01-01"


# ── rosters ───────────────────────────────────────────────────────────────────

def _activity(urls, year):
    """ProfileURL -> (last match id played, maps played) over the last ~14
    months of map files, offseason events included — used to pick the active
    five when a team page lists more than five."""
    lo = f"{year - 2}_"
    last, n = defaultdict(int), defaultdict(int)
    mdir = os.path.join(DATA_DIR, "maps")
    for f in os.listdir(mdir):
        if not f.endswith(".csv") or f < lo:
            continue
        try:
            df = pd.read_csv(os.path.join(mdir, f), usecols=["ProfileURL", "MatchID"])
        except Exception:
            continue
        df = df[df["ProfileURL"].isin(urls)]
        for u, g in df.groupby("ProfileURL"):
            last[u] = max(last[u], int(g["MatchID"].max()))
            n[u] += len(g)
    return last, n


def scrape_rosters(year):
    from RefreshLiveData import _fetch
    teams = MTF.season_teams(year)
    partners = MTF.SEASON_PARTNERS.get(year, set())
    out = {}
    for org, (tid, slug) in TEAM_PAGES[year].items():
        soup = _fetch(f"https://www.vlr.gg/team/{tid}/{slug}", timeout=20)
        if soup is None:
            print(f"  {org}: team page fetch FAILED")
            continue
        name_el = soup.select_one(".team-header-name h1")
        listed, section = [], None
        cont = soup.select_one(".team-summary-container-1") or soup
        for el in cont.find_all(True):
            cls = el.get("class") or []
            if "wf-module-label" in cls:
                section = el.get_text(strip=True).lower()
            if "team-roster-item" in cls and section == "players":
                a = el.find("a", href=True)
                alias = el.select_one(".team-roster-item-name-alias")
                tags = [t.get_text(strip=True).lower() for t in el.select(".wf-tag")]
                if a and alias:
                    listed.append({"alias": alias.get_text(strip=True),
                                   "url": "https://www.vlr.gg" + a["href"],
                                   "tags": tags})
        active = [p for p in listed if not ({"sub", "inactive"} & set(p["tags"]))]
        note = ""
        if len(active) > 5:
            last, n = _activity({p["url"] for p in active}, year)
            active.sort(key=lambda p: (-last[p["url"]], -n[p["url"]]))
            note = f"{len(active)} active listed; kept the five who played most recently"
            active = active[:5]
        elif len(active) < 5:
            note = f"only {len(active)} active player(s) listed — roster not fully announced"
        out[org] = {"region": teams.get(org, ""), "name": name_el.get_text(strip=True) if name_el else org,
                    "partner": org in partners, "vlr_team_id": tid,
                    "players": [{"alias": p["alias"], "url": p["url"]} for p in active],
                    "benched": [p["url"] for p in listed
                                if {"sub", "inactive"} & set(p["tags"])],
                    "note": note}
        print(f"  {org:5s} {len(active)}: {', '.join(p['alias'] for p in active)}  {note}")
        time.sleep(0.6)
    with open(rosters_path(year), "w") as f:
        json.dump({"year": year, "scraped": datetime.now().strftime("%Y-%m-%d"), "teams": out},
                  f, ensure_ascii=False, indent=1)
    print(f"Saved {rosters_path(year)} ({len(out)} teams)")


# Rosters confirmed by hand before the VLR team page lists them. Applied only
# while the scraped page still shows fewer than five active players, so the
# scrape takes over again once VLR catches up.
ROSTER_OVERRIDES = {
    2027: {
        "MIBR": [   # confirmed 2026-12-29; VLR page listed no active players
            ("dgzin",   "https://www.vlr.gg/player/8873/dgzin"),
            ("mazino",  "https://www.vlr.gg/player/7603/mazino"),
            ("Kring",   "https://www.vlr.gg/player/32675/kring"),
            ("turkish", "https://www.vlr.gg/player/32801/turkish"),
            ("phc",     "https://www.vlr.gg/player/36433/phc"),
        ],
    },
}


def load_rosters(year):
    p = rosters_path(year)
    if not os.path.exists(p):
        return {}
    teams = json.load(open(p)).get("teams", {})
    for org, five in ROSTER_OVERRIDES.get(year, {}).items():
        info = teams.get(org)
        if info is None or len(info.get("players", [])) >= 5:
            continue
        urls = {u for _, u in five}
        info["players"] = [{"alias": a, "url": u} for a, u in five]
        info["benched"] = [u for u in info.get("benched", []) if u not in urls]
        info["note"] = ""
    return teams


# ── Challengers (T2) lines ────────────────────────────────────────────────────

def challengers_path(year): return os.path.join(DATA_DIR, "challengers", f"vcl_{year}.csv")


def _player_id(url):
    m = re.search(r"/player/(\d+)", str(url))
    return int(m.group(1)) if m else None


def load_challengers(year):
    """player id -> his Challengers line for `year` (scrapers/ScrapeChallengersStats.py).

    standout = rounds-weighted mean, over his events, of (his rating minus the
    rounds-weighted rating of his team in that event). A team's average is
    taken over its players with T2_TEAM_MIN_ROUNDS+ rounds there."""
    path = challengers_path(year)
    if not os.path.exists(path):
        return {}
    a = pd.read_csv(path, dtype=str)
    for c in ("rnd", "rating"):
        a[c] = pd.to_numeric(a[c], errors="coerce")
    a["pid"] = a["url"].map(_player_id)
    a = a.dropna(subset=["pid", "rnd", "rating"])
    a = a[a["rnd"] > 0].copy()
    a["pid"] = a["pid"].astype(int)
    core = a[a["rnd"] >= T2_TEAM_MIN_ROUNDS]
    tm = (core.assign(_w=core["rating"] * core["rnd"]).groupby(["eid", "team"])
              .agg(_w=("_w", "sum"), _r=("rnd", "sum")))
    tm["tm"] = tm["_w"] / tm["_r"]
    a = a.join(tm["tm"], on=["eid", "team"])
    out = {}
    for pid, d in a.groupby("pid"):
        ok = d["tm"].notna()
        rnd = float(d["rnd"].sum())
        z = (float(((d["rating"] - d["tm"])[ok] * d["rnd"][ok]).sum() / d["rnd"][ok].sum())
             if ok.any() else 0.0)
        top = d.sort_values("rnd").iloc[-1]
        out[pid] = {"rounds": int(rnd), "rating": round(float((d["rating"] * d["rnd"]).sum() / rnd), 3),
                    "standout": round(z, 4), "team": str(top["team"]), "event": str(top["slug"])}
    return out


# ── player values ─────────────────────────────────────────────────────────────

def _map_rows(event_ids):
    rows = []
    for eid in event_ids:
        p = os.path.join(DATA_DIR, "maps", f"{eid}.csv")
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p, dtype=str, usecols=lambda c: c in
                         ("Player", "Org", "ProfileURL", "MatchID", "MapNum", "R2.0", "ADR"))
        df["eid"] = eid
        rows.append(df)
    a = pd.concat(rows, ignore_index=True)
    a["MatchID"] = a["MatchID"].astype(int)
    a["r"] = pd.to_numeric(a["R2.0"], errors="coerce")
    a["adr"] = pd.to_numeric(a["ADR"], errors="coerce") if "ADR" in a.columns else np.nan
    return a


def build_priors(year):
    """Compute rosters' player-sum priors + offseason overlaps and write the
    preseason file (without ratings — those are filled in by finalize())."""
    import BuildRatingTimeline as BRT
    rosters = load_rosters(year)
    if not rosters:
        raise SystemExit(f"no {rosters_path(year)} — run with --scrape-rosters first")
    teams = MTF.season_teams(year)
    off_ids = OFFSEASON_EVENTS.get(year, [])
    pday = preseason_day(year)

    # last season's closing ratings: deployed solve, no preseason layer
    games = BRT.load_all_games(include_offseason=False)
    solver = BRT.V6Solver(games, preseason=None)
    solver.walk(pday)
    n_all = int(np.searchsorted(solver.g_dnum, int(np.datetime64(pday, "D").astype(int)), side="left"))
    # region-prior chain = the last scored day of last season (what the
    # timeline walk itself carries into the preseason day)
    _chain = solver.daily_before[max(d for d in solver.daily_before if d < pday)]
    r_prev = solver.solve(n_all, year - 1, _chain)
    reg_of = dict(BRT.ORG_REGIONS)
    regmean = {}
    for ri, reg in enumerate(BRT.REGS):
        m = solver.region_idx == ri
        # only teams that actually played last season
        live = [i for i in np.where(m)[0]
                if any(g["date_s"][:4] == str(year - 1) for g in
                       (solver.games[j] for j in solver.team_game_rows[solver.teams[i]][-1:]))]
        regmean[reg] = float(np.mean(r_prev[live])) if live else 0.0
    rating_prev = {t: float(r_prev[i]) for t, i in solver.tidx.items()}
    # REGION_CARRY: the three major regions start the season with only part of
    # last season's gap between them. reg_start is the level a region's teams
    # are built on; regmean stays last season's mean, which a player's old-team
    # share is still measured against (so in-region order does not move).
    _grp = [r for r in REGION_CARRY_GROUP if r in regmean]
    _gm = float(np.mean([regmean[r] for r in _grp])) if _grp else 0.0
    reg_shift = {reg: ((1.0 - REGION_CARRY) * (regmean[reg] - _gm) if reg in _grp else 0.0) for reg in regmean}
    reg_start = {reg: regmean[reg] - reg_shift[reg] for reg in regmean}
    # each region's absolute level: mean rating + the cross-region offset the
    # site model fits on international results (data/site_model.json)
    try:
        _xoff = json.load(open(os.path.join(DATA_DIR, "site_model.json"))).get("xregion_offsets", {})
    except Exception:
        _xoff = {}
    reg_level = {reg: reg_start[reg] + float(_xoff.get(reg, 0.0)) for reg in regmean}

    # player history: registered events + this offseason's events
    reg_ids = [e["id"] for e in MTF.ALL_EVENTS]
    a = _map_rows(reg_ids + off_ids)
    dates = json.load(open(os.path.join(DATA_DIR, "match_dates.json")))
    a["date"] = a["MatchID"].astype(str).map(dates)
    lo = (datetime.strptime(pday, "%Y-%m-%d") - timedelta(days=PLAYER_WINDOW_D)).strftime("%Y-%m-%d")
    h = a[(a["date"] >= lo) & (a["date"] < pday) & a["r"].notna()].copy()
    h["tm"] = h.groupby(["MatchID", "MapNum", "Org"])["r"].transform("mean")
    h["z"] = h["r"] - h["tm"]
    # the individual number (INDIVIDUAL_MEASURE): damage per round vs his own
    # five on the map, in rating-number units; falls back to the rating number
    # on the rare map with no ADR
    if INDIVIDUAL_MEASURE == "adr":
        h["zi"] = DAMAGE_SCALE * (h["adr"] - h.groupby(["MatchID", "MapNum", "Org"])["adr"].transform("mean"))
        h["zi"] = h["zi"].fillna(h["z"])
    else:
        h["zi"] = h["z"]
    # A player's value is "a fifth of his old team + how he ran against his
    # teammates", so only maps played for a team that HAS a rating count.
    # Someone whose whole record is with unrated T2 sides is "no history".
    h = h[h["Org"].isin(set(rating_prev))]
    pstat = h.groupby("ProfileURL").agg(z=("z", "mean"), zi=("zi", "mean"), n=("z", "size"), r=("r", "mean")).to_dict("index")
    porg = defaultdict(lambda: defaultdict(int))
    for (pu, org), nn in h.groupby(["ProfileURL", "Org"]).size().items():
        porg[pu][org] = int(nn)
    # maps for each org in last season's REGISTERED events only. A signing who
    # has so far only played offseason events for his new team (RBHG, a
    # qualifier) is a roster change, not a returning player; this only decides
    # the label and the breakdown, his value is computed the same way.
    porg_season = defaultdict(lambda: defaultdict(int))
    for (pu, org), nn in h[h["eid"].isin(reg_ids)].groupby(["ProfileURL", "Org"]).size().items():
        porg_season[pu][org] = int(nn)

    # roster of every (match, org) — for overlap weights
    mros = {(int(mid), org): set(g["ProfileURL"].dropna())
            for (mid, org), g in a.groupby(["MatchID", "Org"])}

    # Teams with fewer than five announced players: fill the open slots with
    # last season's players who are neither on another team's season roster
    # nor benched on this one ("presumed returning"). Flagged in the output.
    taken = {p["url"] for info in rosters.values() for p in info.get("players", [])}
    last_five = {}
    last_five_date = {}
    reg_rows = a[a["eid"].isin(reg_ids)].sort_values("MatchID")
    for org, g in reg_rows.groupby("Org"):
        last_mid = g["MatchID"].max()
        lg = g[g["MatchID"] == last_mid].drop_duplicates("ProfileURL")
        last_five[org] = list(zip(lg["Player"], lg["ProfileURL"]))
        last_five_date[org] = str(lg["date"].max())
    for org, info in rosters.items():
        five = list(info.get("players", []))
        if len(five) >= 5:
            continue
        benched = set(info.get("benched", []))
        for alias, url in last_five.get(org, []):
            if len(five) >= 5:
                break
            if url in taken or url in benched or not isinstance(url, str):
                continue
            five.append({"alias": alias, "url": url, "presumed": True})
        info["players"] = five

    # Challengers lines from the season before, for players with no VCT history
    t2_lines = load_challengers(year - 1)
    if not t2_lines:
        print(f"  note: no {challengers_path(year - 1)} — no-history players get the flat value "
              f"(run scrapers/ScrapeChallengersStats.py {year - 1})")

    out_teams = {}
    for org, info in rosters.items():
        reg = teams.get(org) or info.get("region") or ""
        partner = bool(info.get("partner"))
        five = info.get("players", [])
        rm = reg_start.get(reg, 0.0)
        rm_last = regmean.get(reg, 0.0)
        prior = rm
        plist = []
        for p in five:
            st = pstat.get(p["url"])
            if not st or st["n"] < MIN_PLAYER_MAPS:
                # value filled in by finalize(): ROOKIE on a partner team, a
                # fifth of the region's T2 offset on an open team
                entry = {"alias": p["alias"], "url": p["url"], "status": "no_history",
                         "value": None}
                line = t2_lines.get(_player_id(p["url"]))
                if line:
                    entry["t2"] = line
                plist.append(entry)
                continue
            orgs = porg[p["url"]]
            nn = sum(orgs.values())
            base = xr = 0.0
            for o, c in orgs.items():
                if o in rating_prev:
                    o_reg = reg_of.get(o) or MTF.season_teams(year).get(o) or reg
                    base += (rating_prev[o] - regmean.get(o_reg, rm_last)) * c
                    # Cross-region credit: a player carries his old team's
                    # ABSOLUTE level, so a move between regions also carries
                    # the gap between the two regions' levels (region mean +
                    # the site model's cross-region offset). Zero for a move
                    # within a region.
                    if o_reg in reg_level and reg in reg_level:
                        xr += CROSS_REGION_CREDIT * (reg_level[o_reg] - reg_level[reg]) * c
            base = (base + xr) / nn
            xr /= nn
            zs = st["zi"] * st["n"] / (st["n"] + Z_SHRINK_MAPS)
            v = A_TEAM * base / 5.0 + K_Z * zs
            main_org = max(orgs, key=orgs.get)
            plist.append({"alias": p["alias"], "url": p["url"], "presumed": bool(p.get("presumed")),
                          "status": ("returning" if orgs.get(org, 0) >= 0.5 * nn and porg_season[p["url"]].get(org, 0) > 0
                                     else "incoming"),
                          "from": main_org, "maps": int(st["n"]), "vlr_rating": round(st["r"], 3),
                          "z": round(st["z"], 3), "zi": round(st["zi"], 3), "team_share": round(A_TEAM * base / 5.0, 3),
                          "cross_region": round(A_TEAM * xr / 5.0, 3),
                          "individual": round(K_Z * zs, 3), "value": round(v, 3)})
            prior += v
        missing = 5 - len(five)
        # unannounced slots count as a region-average player (value 0)
        n_ret = sum(1 for p in plist if p["status"] == "returning")
        out_teams[org] = {
            "region": reg, "name": info.get("name", org), "partner": partner,
            "prior": None, "prior_base": round(prior, 4),
            "n_unknown": sum(1 for p in plist if p["status"] == "no_history"),
            "region_mean": round(rm, 4),
            "last_rating": (round(rating_prev[org], 4) if org in rating_prev else None),
            "continuity": round(n_ret / 5.0, 2), "unannounced_slots": missing,
            "players": plist, "roster_note": info.get("note", ""),
        }
        # who left since the end of last season (for display): the five from the
        # team's final match of last season who are not on the roster now
        if last_five_date.get(org, "") >= f"{year - 1}-01-01":
            now_urls = {p["url"] for p in five}
            out_teams[org]["departed"] = [{"alias": a_, "url": u_} for a_, u_ in last_five.get(org, [])
                                          if isinstance(u_, str) and u_ not in now_urls]
        # stars who walked out: last season's final five, no longer here. Always
        # recorded (the lab page shows what the charge would do); only charged
        # when STAR_LOSS_WEIGHT is set.
        if True:
            here = {p["url"] for p in five}
            gone = []
            for alias, url in last_five.get(org, []):
                st = pstat.get(url)
                if url in here or not st or st["n"] < MIN_PLAYER_MAPS:
                    continue
                zs_ = st["z"] * st["n"] / (st["n"] + Z_SHRINK_MAPS)
                if zs_ > STAR_LOSS_BAR:
                    gone.append({"alias": alias, "individual_value": round(zs_, 3)})
            if gone:
                excess = sum(g["individual_value"] - STAR_LOSS_BAR for g in gone)
                out_teams[org]["star_loss"] = {"players": gone, "excess": round(excess, 4),
                                               "value": round(-STAR_LOSS_WEIGHT * excess, 4)}

    # overlap of each offseason / past match roster with the season five
    cur = {org: {p["url"] for p in info.get("players", [])} for org, info in rosters.items()}
    # Sides outside the board that played offseason events (ex-partners now in
    # the open circuit, qualifier opponents): their "current five" is whoever
    # played their latest offseason match, so an ex-partner that lost its
    # roster no longer carries last season's rating into those games.
    off_rows = a[a["eid"].isin(off_ids)]
    aux = {}
    for org, g in off_rows.groupby("Org"):
        if org in cur:
            continue
        last_mid = g["MatchID"].max()
        cur[org] = set(g[g["MatchID"] == last_mid]["ProfileURL"].dropna())
        ev = g["eid"].mode().iat[0]
        aux[org] = {"region": reg_of.get(org) or OFFSEASON_EVENT_REGION.get(ev) or "",
                    "rated_before": org in rating_prev}
    overlap = {}
    for (mid, org), r in mros.items():
        if org in cur and cur[org]:
            ov = min(len(r & cur[org]) / 5.0, 1.0)
            if ov < 1.0:
                overlap[f"{mid}|{org}"] = round(ov, 2)   # 1.0 is the default; store only < 1

    # WHO LEFT. A carried result was earned by that match's five. If the
    # players still here were the ones carrying it, it understates the team
    # that remains; if the stars left, it overstates it. Each carried result
    # is therefore shifted by K_Z x (summed individual value of the players
    # from that match who are still on the roster), with individual value
    # measured WITH THIS ORG and centred on that match's five, so an intact
    # five gets exactly zero. Same K_Z as the prior's individual term — no
    # new constant. Evidence (2026-12-29): on all 334 sustained roster
    # changes of 2023-26, predicting the new five's first 8 matches (1,903
    # series) from the old five's rating plus this shift, with nothing fit:
    # log-loss 0.6520 -> 0.6495, 90% [-4.9, -0.1] millinats, one-sided
    # p 0.045; the freely fitted weight is 8.9, 90% [4.1, 13.3]. In the
    # preseason backtest itself the extra shift is worth nothing measurable
    # (-0.7 [-3, +2]) because the prior already charges departures through
    # the stayers' own values — this just stops the carried results arguing
    # the other way.
    zo = h.groupby(["ProfileURL", "Org"])["zi"].agg(["mean", "size"])
    zo = {k: v["mean"] * v["size"] / (v["size"] + Z_SHRINK_MAPS) for k, v in zo.to_dict("index").items()}
    carry_adj = {}
    for (mid, org), five in mros.items():
        now = cur.get(org)
        if org not in rosters or not now or not five:
            continue
        keep = five & now
        if not keep or len(keep) == len(five):
            continue
        shift = (sum(zo.get((u, org), 0.0) for u in keep)
                 - len(keep) / len(five) * sum(zo.get((u, org), 0.0) for u in five))
        if abs(shift) > 1e-9 and WHO_LEFT_WEIGHT:
            carry_adj[f"{mid}|{org}"] = round(WHO_LEFT_WEIGHT * K_Z * shift, 4)

    doc = {
        "year": year, "as_of": datetime.now().strftime("%Y-%m-%d"),
        "preseason_day": pday,
        "params": {"A_TEAM": A_TEAM, "K_Z": K_Z, "Z_SHRINK_MAPS": Z_SHRINK_MAPS,
                   "ROOKIE": ROOKIE, "CROSS_REGION_CREDIT": CROSS_REGION_CREDIT,
                   "T2_LEVEL_ESTABLISHED": T2_LEVEL_ESTABLISHED, "T2_LEVEL_NEW": T2_LEVEL_NEW,
                   "T2_SHRINK_ROUNDS": T2_SHRINK_ROUNDS, "WHO_LEFT_WEIGHT": WHO_LEFT_WEIGHT,
                   "STAR_LOSS_WEIGHT": STAR_LOSS_WEIGHT, "STAR_LOSS_BAR": STAR_LOSS_BAR,
                   "REGION_CARRY": REGION_CARRY,
                   "INDIVIDUAL_MEASURE": INDIVIDUAL_MEASURE, "DAMAGE_SCALE": DAMAGE_SCALE,
                   "PRIOR_K": PRIOR_K, "PRIOR_HALF_LIFE": PRIOR_HALF_LIFE,
                   "OFFSEASON_WEIGHT": OFFSEASON_WEIGHT},
        "offseason_events": off_ids,
        "offseason_event_labels": {e: OFFSEASON_EVENT_LABELS.get(e, e) for e in off_ids},
        "calibration": {
            "sample": "season openers 2024/2025/2026: 140 team-seasons, 284 Kickoff series",
            "regression_first_half_strength": {
                "last_rating_only_corr_oos": 0.41, "player_sum_corr_oos": 0.51,
                "A_TEAM": "0.74 +/- 0.14", "K_Z": "4.4 +/- 2.2", "ROOKIE": "-0.31 +/- 0.18",
                "returner_team_share": "0.85 +/- 0.12", "incomer_team_share": "0.94 +/- 0.41"},
            "kickoff_logloss_static_day0": {
                "deployed_solve": 0.6937, "coin_flip": 0.6931,
                "player_sum_prior_leave_one_year_out": 0.6658,
                "diff_90ci_millinats": [-49, -8]},
            "kickoff_logloss_static_full_solve": {
                "deployed_solve": 0.6937, "kz4.5_k12": 0.6672, "kz8_k24_live": 0.6625,
                "kz12_k24": 0.6612, "live_diff_90ci_millinats": [-47, -16]},
            "kickoff_logloss_walk_forward": {
                "deployed_solve": 0.6696, "kz4.5_k12_h12": 0.6570, "kz8_k24_h12_live": 0.6557,
                "live_diff_90ci_millinats": [-29, 1]},
            "star_weight_tests": {
                "production_share_term_coef": "0.23 +/- 0.13 of a full allocation; no LOYO gain",
                "production_weighted_overlap": "0.6677 vs 0.6672 count overlap",
                "lost_one_top2_producer_vs_none": "-1.1 +/- 0.6 vs the kz4.5 model (n=43 vs 25)",
                "lost_both_top2_producers": "n=2 in three seasons"},
            "offseason_weight": "x0 and x2+ worse than x0.5-x1",
            "t2_top_offset_evidence": "13 T2 play-in sides, 2026: mean -2.44, median -3.00 vs region mean",
        },
        # region_means = the level each region STARTS the season on (after
        # REGION_CARRY); region_means_last = last season's closing means;
        # region_shift = last minus start, read by the timeline solver
        "region_means": {k: round(v, 4) for k, v in reg_start.items()},
        "region_means_last": {k: round(v, 4) for k, v in regmean.items()},
        "region_shift": {k: round(v, 4) for k, v in reg_shift.items()},
        "region_levels": {k: round(v, 4) for k, v in reg_level.items()},
        "t2_top_offset": T2_TOP_OFFSET, "filler_offset": FILLER_SEED,
        "aux": aux, "aux_priors": {},
        "overlap_orgs": sorted(o for o, r in cur.items() if r),
        "teams": out_teams,
        "overlap_lt1": overlap,
        "carry_adj": carry_adj,
    }
    with open(preseason_path(year), "w") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    print(f"Saved priors for {len(out_teams)} teams -> {preseason_path(year)}")
    return doc


def finalize(year):
    """Run the timeline solve with the preseason layer and write the ratings +
    a what-moved-it breakdown back into the preseason file."""
    import importlib
    import BuildRatingTimeline as BRT
    importlib.reload(BRT)
    doc = json.load(open(preseason_path(year)))
    regmean = doc["region_means"]

    def set_priors(filler):
        unk_open = T2_TOP_OFFSET / 5.0
        for org, t in doc["teams"].items():
            # ROOKIE (-0.3) is what a no-history player was worth on an
            # ESTABLISHED team — one that scouted him into a rated roster. On
            # a team new to the board he is worth the T2 value instead: the 15
            # promoted/new orgs of 2024-26 (4.0 no-history players each) ran
            # 1.33 below the rookie-valued model, 90% [-2.45, -0.13], i.e.
            # about -0.63 a player — in line with T2_TOP_OFFSET / 5 = -0.5,
            # which was measured independently. Established teams with 3+
            # no-history players showed no such gap (+0.58 [-0.33, +1.48]).
            established = t["partner"] and t.get("last_rating") is not None
            unk = ROOKIE if established else unk_open
            level = T2_LEVEL_ESTABLISHED if established else T2_LEVEL_NEW
            tot = 0.0
            for p in t["players"]:
                if p["status"] != "no_history":
                    continue
                line = p.get("t2")
                if line:
                    # a Challengers line the year before: level + the same
                    # individual term a VCT player gets, off his T2 team
                    rel = line["rounds"] / (line["rounds"] + T2_SHRINK_ROUNDS)
                    p["individual"] = round(K_Z * line["standout"] * rel, 3)
                    p["value"] = round(level + K_Z * line["standout"] * rel, 3)
                else:
                    p["value"] = round(unk, 3)
                tot += p["value"]
            t["prior"] = round(t["prior_base"] + tot + (t.get("star_loss") or {}).get("value", 0.0), 4)
        doc["aux_priors"] = {
            org: round(regmean.get(a["region"], 0.0)
                       + (T2_TOP_OFFSET if a["rated_before"] else filler), 4)
            for org, a in doc["aux"].items() if a["region"] in regmean}
        doc["filler_offset"] = round(filler, 4)
        doc["t2_top_offset"] = T2_TOP_OFFSET
        with open(preseason_path(year), "w") as f:
            json.dump(doc, f, ensure_ascii=False, indent=1)

    filler = FILLER_SEED
    set_priors(filler)
    games = BRT.load_all_games(include_offseason=True)
    s = BRT.V6Solver(games, preseason=BRT.load_preseason(year))
    pday = doc["preseason_day"]
    dnum = int(np.datetime64(pday, "D").astype(int))
    n_before = s._n_hist(dnum, inclusive=False)
    n_incl = s._n_hist(dnum, inclusive=True)
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        s.walk(pday)
    chain = s.daily_before[max(d for d in s.daily_before if d < pday)]
    nmaps = defaultdict(float)
    for i in range(n_before, n_incl):
        for o in (s.games[i]["winner"], s.games[i]["loser"]):
            nmaps[o] += 1
    fresh = {org: a["region"] for org, a in doc["aux"].items()
             if not a["rated_before"] and a["region"] in regmean and org in s.tidx
             and nmaps[org] > 0}
    def mean_resid(f):
        """Unrated sides' mean solved rating minus their own prior at filler
        level f. UNWEIGHTED on purpose: weighting by maps played weights the
        sides that kept winning (they are the ones with more maps) and drags
        the level up."""
        set_priors(f)
        for org, v in doc["aux_priors"].items():
            if org in s.tidx:
                s.pre_prior[s.tidx[org]] = v
        r = s.solve(n_incl, year, chain)
        return float(np.mean([r[s.tidx[o]] - (regmean[rg] + f) for o, rg in fresh.items()]))

    # secant root-find for mean_resid(f) = 0 (the curve is nearly linear)
    lo_b, hi_b = -15.0, 0.0
    f0, f1 = FILLER_SEED, FILLER_SEED - 1.0
    r0, r1 = mean_resid(f0), mean_resid(f1)
    for it in range(T2_EB_ITERS):
        if abs(r1 - r0) < 1e-9:
            break
        f2 = min(hi_b, max(lo_b, f1 - r1 * (f1 - f0) / (r1 - r0)))
        f0, r0, f1 = f1, r1, f2
        r1 = mean_resid(f1)
        if abs(f1 - f0) < 0.01:
            break
    filler = f1
    mean_resid(filler)
    print(f"  filler level: region mean {filler:+.2f} (residual {r1:+.4f}; "
          f"{len(fresh)} unrated sides; top-T2 level pinned at {T2_TOP_OFFSET:+.1f})")
    full = s.solve(n_incl, year, chain)
    no_off = s.solve(n_before, year, chain)                    # carried games + prior
    no_prior = s.solve(n_incl, year, chain, use_prior=False)   # games only
    off_maps = defaultdict(float)
    for i in range(n_before, n_incl):
        g = s.games[i]
        for o in (g["winner"], g["loser"]):
            off_maps[o] += 1
    ranked = sorted(doc["teams"], key=lambda o: -float(full[s.tidx[o]]) if o in s.tidx else 99)
    for rank, org in enumerate(ranked, 1):
        t = doc["teams"][org]
        if org not in s.tidx:
            t.update({"rating": t["prior"], "rank": rank, "offseason_maps": 0})
            continue
        i = s.tidx[org]
        t.update({"rating": round(float(full[i]), 4), "rank": rank,
                  "rating_no_offseason": round(float(no_off[i]), 4),
                  "rating_games_only": round(float(no_prior[i]), 4),
                  "offseason_effect": round(float(full[i] - no_off[i]), 4),
                  "offseason_maps": int(off_maps.get(org, 0))})
    with open(preseason_path(year), "w") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    print(f"\n{'#':>2} {'team':5s} {'reg':8s} {'pre':>6s} {'last':>6s} {'prior':>6s} {'offΔ':>6s} cont offmaps")
    for org in ranked:
        t = doc["teams"][org]
        lr = f"{t['last_rating']:+.2f}" if t.get("last_rating") is not None else "   —"
        print(f"{t['rank']:2d} {org:5s} {t['region']:8s} {t['rating']:+6.2f} {lr:>6s} {t['prior']:+6.2f} "
              f"{t.get('offseason_effect', 0):+6.2f} {t['continuity']:.1f}  {t.get('offseason_maps', 0):3d}"
              f"{'' if t['partner'] else '  (open)'}")


if __name__ == "__main__":
    year = MTF.CURRENT_SEASON
    if "--scrape-rosters" in sys.argv:
        scrape_rosters(year)
    build_priors(year)
    finalize(year)
