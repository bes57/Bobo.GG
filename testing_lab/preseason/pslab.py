"""Preseason-rating lab: shared loaders. Read-only on the repo."""
import os, sys, json, math, re, pickle
import numpy as np, pandas as pd
from collections import defaultdict
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scrapers"))
import MoreTestingMaybeFiles as MTF
import BuildMapRatings as BMR
import BuildRatingTimeline as BRT
DATA = os.path.join(ROOT, "data")
REG = dict(BMR.TEAM_REGIONS)

EXTRA = [  # RBHG is on disk but deliberately unregistered; lab-only re-add
    {"id": "2023_rbhg", "year": 2023, "start": "2023-10-14", "end": "2023-11-05"},
    {"id": "2024_rbhg", "year": 2024, "start": "2024-09-29", "end": "2024-11-23"},
    {"id": "2025_rbhg", "year": 2025, "start": "2025-11-14", "end": "2025-11-16"},
]

def load_games(with_rbhg=True):
    if with_rbhg:
        have = {e["id"] for e in MTF.ALL_EVENTS}
        for e in EXTRA:
            if e["id"] not in have:
                MTF.ALL_EVENTS.append(dict(e, label=e["id"], regions={}))
            BRT.EVENT_DATES.setdefault(e["id"], (e["start"], e["end"]))
            BMR.EVENT_DATES.setdefault(e["id"], (e["start"], e["end"]))
    return BRT.load_all_games()

def match_rosters():
    """(match_id, org) -> frozenset(ProfileURL); also per-map player ratings."""
    ros = {}
    rows = []
    for f in sorted(os.listdir(os.path.join(DATA, "maps"))):
        eid = f[:-4]
        df = pd.read_csv(os.path.join(DATA, "maps", f), dtype=str)
        df["eid"] = eid
        rows.append(df[["Player", "Org", "ProfileURL", "MatchID", "MapNum", "R2.0", "ACS", "K", "D", "eid"]])
    allm = pd.concat(rows, ignore_index=True)
    allm["MatchID"] = allm["MatchID"].astype(int)
    allm["r"] = pd.to_numeric(allm["R2.0"], errors="coerce")
    allm["acs"] = pd.to_numeric(allm["ACS"], errors="coerce")
    for (mid, org), g in allm.groupby(["MatchID", "Org"]):
        ros[(mid, org)] = frozenset(g["ProfileURL"].dropna().unique())
    return ros, allm

KICK = {2024: ("2024-02-16", ["2024_kickoff", "2024_china_kickoff"]),
        2025: ("2025-01-11", ["2025_kickoff", "2025_china_kickoff"]),
        2026: ("2026-01-15", ["2026_kickoff", "2026_china_kickoff"])}
CHAMPS_END = {2024: "2023-08-26", 2025: "2024-08-25", 2026: "2025-10-05", 2027: "2026-10-18"}
# "first-half truth" window end (end of Stage 1 incl. Masters 1)
HALF_END = {2024: "2024-05-12", 2025: "2025-05-18", 2026: "2026-05-25"}
