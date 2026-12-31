"""Renders /testing/report/season_chain from the season-chain evaluation (testing_lab/chain/chainlib.py).

    python3 testing_lab/gen_season_chain_report.py

Everything on the page is recomputed here from the production code path (the chain is rebuilt in
memory with scrapers/BuildPreseasonRatings.build_chain; results are cached in testing_lab/chain/cache).
"""
import os, sys, html, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "chain"))
from chainlib import *                                    # noqa

OUT = os.path.join(HERE, "out", "reports", "season_chain.html")
ROOT = os.path.dirname(HERE)
TAG = "final_v6"
# past offseasons as they were before 30 December: Red Bull Home Ground only
RBHG_ONLY = dict(BP.OFFSEASON_EVENTS); RBHG_ONLY.update({2024: ["2023_rbhg"], 2025: ["2024_rbhg"], 2026: ["2025_rbhg"]})
OLD_RULES = dict(SEASON_RECORD_ONLY=False, OFFSEASON_DIRECT=False, STAR_LOSS_SEASON_ONLY=False)
NB = [("Anchor spread 1.5", dict(PRIOR_SPREAD=1.5)), ("Anchor spread 2.0", dict(PRIOR_SPREAD=2.0)), ("Individual weight 8", dict(K_Z=8.0)),
      ("Individual weight 12", dict(K_Z=12.0)), ("Anchor half-life 12 maps", dict(PRIOR_HALF_LIFE=12.0)), ("Anchor half-life 24 maps", dict(PRIOR_HALF_LIFE=24.0)),
      ("Anchor worth 16 maps", dict(PRIOR_K=16.0)), ("Anchor worth 36 maps", dict(PRIOR_K=36.0)), ("Player distances not centred by region", dict(PRIOR_CENTRE=False)),
      ("Region carry-over 1.0 (full)", dict(REGION_CARRY=1.0)), ("Region carry-over 0.0", dict(REGION_CARRY=0.0)),
      ("Star-loss charge off", dict(STAR_LOSS_WEIGHT=0.0)), ("Who-left correction off", dict(WHO_LEFT_WEIGHT=0.0)),
      ("VLR rating instead of damage for player values", dict(INDIVIDUAL_MEASURE="rating")),
      ("Offseason results at half weight", dict(OFFSEASON_WEIGHT=0.5)), ("Offseason results not counted (player numbers only)", dict(OFFSEASON_WEIGHT=0.0)),
      ("Unrated opponents' prior worth 3 maps", dict(AUX_PRIOR_K=3.0)), ("Unrated opponents kept out of their region's average", dict(AUX_OUT_OF_REGION=True)),
      ("Cross-region credit 0.5", dict(CROSS_REGION_CREDIT=0.5)), ("Short-record blend over 20 maps", dict(THIN_RECORD_MAPS=20.0)),
      ("Line-up change acted on after 3 matches", dict(LINEUP_CONFIRM=3)), ("Line-up swap stretched like the anchor (1.75)", dict(LINEUP_SPREAD=None))]
# the second round of 30 December (audit): adopted, each undone in turn
_man = json.load(open(os.path.join(ROOT, "data", "offseason_manifest.json")))
WITH_NEW = {y: list(v) + [it["id"] for it in _man.get(str(y), [])] for y, v in BP.OFFSEASON_EVENTS.items()}
UNDO2 = [("Maps without VLR numbers dropped from player records again (Chinese events, Masters Shanghai 2024)", dict(STATLESS_ROWS=False)),
         ("Short VCT record not blended with the Challengers line", dict(THIN_RECORD_MAPS=None)),
         ("Cross-region credit back to full", dict(CROSS_REGION_CREDIT=1.0)),
         ("No-record threshold back to 3 maps", dict(MIN_PLAYER_MAPS=3)),
         ("Line-up following off", dict(LINEUP_FOLLOW=False)),
         ("Zero not centred on the board", dict(LEVEL_CENTRE=None)),
         ("<b>All six undone</b>", dict(STATLESS_ROWS=False, THIN_RECORD_MAPS=None, CROSS_REGION_CREDIT=1.0, MIN_PLAYER_MAPS=3, LINEUP_FOLLOW=False, LEVEL_CENTRE=None, AUX_PRIOR_K=3.0))]
TRIED = [("The 293 newly found offseason matches counted as results", dict(OFFSEASON_EVENTS=WITH_NEW)),
         ("A five that changed name carries its old results (Giants to GIANTX, SLT to VARREL, ...)", dict(ALIAS_MIN_SHARED=4)),
         ("Opening five = the five in the Kickoff opener", dict(ROSTER_RULE="first_match")),
         ("Chinese second-tier lines valued from combat score", dict(T2_STATLESS=True)),
         ("Star-loss charge scaled by the share of the five that stayed", dict(STAR_LOSS_SCALE="continuity")),
         ("Individual weight 12", dict(K_Z=12.0)), ("Line-up change: anchor reset at full strength (first version)", dict(LINEUP_ANCHOR="reset", LINEUP_SPREAD=None, LINEUP_VALUE="legacy"))]
UNDO = [("Old roster rules: a signing inherits his new team's results; departures read from an offseason match", OLD_RULES),
        ("No direct comparison: a no-record signing is valued from his Challengers line alone", dict(OFFSEASON_DIRECT=False)),
        ("Departed stars measured on everything since, not on last season", dict(STAR_LOSS_SEASON_ONLY=False)),
        ("Past offseasons with Red Bull Home Ground only (22 events removed)", dict(OFFSEASON_EVENTS=RBHG_ONLY)),
        ("Unrated offseason opponents held as firmly as a board team (prior worth 24 maps)", dict(AUX_PRIOR_K=24.0)),
        ("<b>All of it undone (the chain as it stood on the morning of 30 December)</b>", dict(OFFSEASON_EVENTS=RBHG_ONLY, AUX_PRIOR_K=24.0, **OLD_RULES))]
X10 = dict(PRIOR_SPREAD=1.0, PRIOR_CENTRE=False, K_Z=8.0, PRIOR_HALF_LIFE=12.0)
if "--list" in sys.argv:                                  # names for warming the cache in parallel
    print(" ".join(str(i) for i in range(len(NB) + len(UNDO) + len(UNDO2) + len(TRIED) + 2))); sys.exit()   # LEADS (5 more) are built on the main run
if "--warm" in sys.argv:                                  # python3 gen_season_chain_report.py --warm <i>
    _all = [dict(), X10] + [kw for _, kw in NB] + [kw for _, kw in UNDO] + [kw for _, kw in UNDO2] + [kw for _, kw in TRIED]
    run(tag=TAG, **_all[int(sys.argv[sys.argv.index("--warm") + 1])]); sys.exit()
fin = run(tag=TAG)
v6 = fin.copy(); v6["wf"] = v6.wf_p; v6["fz"] = v6.fz_p
v6c = fin.copy(); v6c["c"] = v6c.p


def cmp(D, base, col="wf", mask=None):
    m = D[col].notna() & base[col].notna() & (D.year >= 2024)
    if mask is not None: m &= mask
    d = D[m]; df = (D[col][m].values - base[col][m].values) * 1000
    lo, hi, pn = team_boot(d, df, B=2000)
    return dict(n=int(m.sum()), a=float(D[col][m].mean()), b=float(base[col][m].mean()), d=float(df.mean()), lo=lo, hi=hi,
                per=[float(df[(d.year == y).values].mean()) if (d.year == y).any() else float("nan") for y in (2024, 2025, 2026)])


def f(x, nd=1, sign=True):
    if x is None or x != x: return "—"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def cls(c):
    return "good" if c["hi"] < 0 else ("bad" if c["lo"] > 0 else "dim")


def row(label, c, extra=""):
    return (f"<tr><td>{label}</td><td>{c['n']:,}</td><td class=mono>{c['b']:.4f}</td><td class=mono>{c['a']:.4f}</td>"
            f"<td class='mono {cls(c)}'><b>{f(c['d'])}</b> [{f(c['lo'])}, {f(c['hi'])}]</td>"
            f"<td class=mono>{f(c['per'][0])} / {f(c['per'][1])} / {f(c['per'][2])}</td>{extra}</tr>")


allc = cmp(fin, v6); allf = cmp(fin, v6, col="fz")
PH = [("1 Kickoff", "Kickoff"), ("2 first Masters", "First Masters"), ("3 Stage 1", "Stage 1"), ("4 second Masters", "Second Masters"),
      ("5 Stage 2", "Stage 2"), ("6 Champions", "Champions"), ("7 other", "Other events (EWC, qualifiers, China side events, offseason)")]
phase_rows = "".join(row(lab, cmp(fin, v6, mask=fin.phase == k)) for k, lab in PH)
split_rows = "".join(row(lab, cmp(fin, v6, mask=m)) for lab, m in (
    ("Same-region series", ~fin.cross), ("Cross-region series", fin.cross),
    ("Series with a China team", (fin.reg_w == "CN") | (fin.reg_l == "CN")), ("Playoffs and grand finals", fin.stage.isin(["playoffs", "grand_final"]))))

# calibration
Dm = add_maps_played(fin); Dv = add_maps_played(v6c)
CAL = [("All series", Dm.year > 0), ("Kickoff", Dm.phase == "1 Kickoff"), ("First Masters", Dm.phase == "2 first Masters"), ("Stage 1", Dm.phase == "3 Stage 1"),
       ("Stage 2", Dm.phase == "5 Stage 2"), ("Champions", Dm.phase == "6 Champions"), ("Both teams 0-3 maps into the season", Dm.mp <= 3),
       ("4-15 maps", (Dm.mp >= 4) & (Dm.mp <= 15)), ("16-60 maps", (Dm.mp >= 16) & (Dm.mp <= 60)), ("61+ maps", Dm.mp >= 61)]
x10 = run(tag=TAG, **X10); Dx = add_maps_played(x10)
cal_rows = []
for lab, m in CAL:
    b = bucket_scale(Dm, m, B=300); o = bucket_scale(Dx, m, B=1)
    if not b: continue
    c = "good" if b["lo"] <= 1 <= b["hi"] else "bad"
    cal_rows.append(f"<tr><td>{lab}</td><td>{b['n']:,}</td><td class=mono>{b['stated']*100:.1f}%</td><td class=mono>{b['won']*100:.1f}%</td>"
                    f"<td class='mono {c}'><b>{b['scale']:.2f}</b> [{b['lo']:.2f}, {b['hi']:.2f}]</td><td class=mono>{o['scale']:.2f}</td></tr>")
beta_fin = bucket_scale(Dm, Dm.year > 0, B=1)["beta"]

# neighbours
nb_rows = "".join(row(lab, cmp(run(tag=TAG, **kw), fin)) for lab, kw in NB)
x10c = cmp(fin, x10)
early = fin.phase.isin(["1 Kickoff", "2 first Masters"])
undo_rows = ""
for lab, kw in UNDO:
    U = run(tag=TAG, **kw); c = cmp(U, fin); e = cmp(U, fin, mask=early)
    undo_rows += (f"<tr><td>{lab}</td><td class='mono {cls(c)}'><b>{f(c['d'])}</b> [{f(c['lo'])}, {f(c['hi'])}]</td>"
                  f"<td class=mono>{f(c['per'][0])} / {f(c['per'][1])} / {f(c['per'][2])}</td>"
                  f"<td class='mono {cls(e)}'><b>{f(e['d'])}</b> [{f(e['lo'])}, {f(e['hi'])}]</td>"
                  f"<td class=mono>{f(e['per'][0])} / {f(e['per'][1])} / {f(e['per'][2])}</td></tr>")
_old = cmp(run(tag=TAG, **OLD_RULES), fin); _olde = cmp(run(tag=TAG, **OLD_RULES), fin, mask=early)
pre24 = fin.attrs["pre"].get(2024, {}); top24 = sorted(pre24.items(), key=lambda kv: -kv[1])[:12]
def _row2(lab, U, extra_mask=None):
    c = cmp(U, fin); e = cmp(U, fin, mask=early)
    tsd = truth_stats(U.attrs["truth"], fin.attrs["truth"])
    x = ""
    if extra_mask is not None:
        k = cmp(U, fin, mask=extra_mask)
        x = f"<td class='mono {cls(k)}'><b>{f(k['d'])}</b> [{f(k['lo'])}, {f(k['hi'])}]</td>"
    return (f"<tr><td>{lab}</td><td class='mono {cls(c)}'><b>{f(c['d'])}</b> [{f(c['lo'])}, {f(c['hi'])}]</td>"
            f"<td class=mono>{f(c['per'][0])} / {f(c['per'][1])} / {f(c['per'][2])}</td>{x}"
            f"<td class='mono {cls(e)}'><b>{f(e['d'])}</b> [{f(e['lo'])}, {f(e['hi'])}]</td>"
            f"<td class=mono>{f(tsd['d_mse'], 2)} [{f(tsd['d_lo'], 2)}, {f(tsd['d_hi'], 2)}]</td></tr>")
def _rows2(specs):
    return "".join(_row2(lab, run(tag=TAG, **kw)) for lab, kw in specs)
undo2_rows = _rows2(UNDO2); tried_rows = _rows2(TRIED)

# ── China Evolution Series ───────────────────────────────────────────────────
# The 2025 and 2026 acts left the event registry on 30 December (MoreTestingMaybeFiles.py). A registry change
# is not a setting, so the two comparisons below edit the registry in memory for one build each and put it back.
EVO_OUT = [
    {"id": "2025_china_evo_1", "label": "2025 China Evolution Series Act 1", "year": 2025, "start": "2025-02-08", "end": "2025-02-16",
     "ratings_only": True, "vct_only": True, "regions": {"CN": "https://www.vlr.gg/event/stats/2339/china-evolution-series-act-1"}},
    {"id": "2025_china_evo_2", "label": "2025 China Evolution Series Act 2", "year": 2025, "start": "2025-05-08", "end": "2025-05-12",
     "ratings_only": True, "vct_only": True, "regions": {"CN": "https://www.vlr.gg/event/stats/2450/china-evolution-series-act-2-x-asian-champions-league"}},
    {"id": "2025_china_evo_3", "label": "2025 China Evolution Series Act 3", "year": 2025, "start": "2025-08-28", "end": "2025-09-07",
     "ratings_only": True, "vct_only": True, "regions": {"CN": "https://www.vlr.gg/event/stats/2590/china-evolution-series-act-3"}},
    {"id": "2025_china_evo_epilogue", "label": "2025 China Evolution Series Epilogue", "year": 2025, "start": "2025-11-11", "end": "2025-11-16",
     "ratings_only": True, "vct_only": True, "regions": {"CN": "https://www.vlr.gg/event/stats/2720/china-evolution-series-epilogue"}},
    {"id": "2026_china_evo_1", "label": "2026 China Evolution Series Act 1", "year": 2026, "start": "2026-03-16", "end": "2026-03-22",
     "ratings_only": True, "vct_only": True, "regions": {"CN": "https://www.vlr.gg/event/stats/2894/china-evolution-series-2026-act-1"}},
    {"id": "2026_china_evo_2", "label": "2026 China Evolution Series Act 2", "year": 2026, "start": "2026-05-21", "end": "2026-05-31",
     "ratings_only": True, "vct_only": True, "regions": {"CN": "https://www.vlr.gg/event/stats/2988/china-evolution-series-2026-act-2"}}]
def _registry_run(tag, add=(), drop=None):
    import BuildMapRatings as BMR
    assert not any(e["id"] == a["id"] for e in MTF.ALL_EVENTS for a in add), "an act listed in EVO_OUT is back in the registry"
    saved, saved_off = list(MTF.ALL_EVENTS), BP.OFFSEASON_EVENTS
    try:
        for e in add:
            MTF.ALL_EVENTS.append(dict(e)); BRT.EVENT_DATES[e["id"]] = (e["start"], e["end"]); BMR.EVENT_DATES[e["id"]] = (e["start"], e["end"])
        if drop is not None:
            MTF.ALL_EVENTS[:] = [e for e in MTF.ALL_EVENTS if not drop(e["id"])]
            BP.OFFSEASON_EVENTS = {y: [x for x in v if not drop(x)] for y, v in BP.OFFSEASON_EVENTS.items()}
        return run(tag=tag)
    finally:
        MTF.ALL_EVENTS[:] = saved; BP.OFFSEASON_EVENTS = saved_off
        for e in add:
            BRT.EVENT_DATES.pop(e["id"], None); BMR.EVENT_DATES.pop(e["id"], None)
def _align(U):
    """U on the same rows as `fin`, in its order (a series U does not have is blank and drops out of cmp)."""
    A = U.set_index("match_id").reindex(fin.match_id.values).reset_index(); A.attrs.update(U.attrs); return A
evo_back_raw = _registry_run(TAG + "_evo_back", add=EVO_OUT)
no_evo23_raw = _registry_run(TAG + "_no_evo23", drop=lambda e: "china_evo" in e and e.startswith("2023"))
evo_back = _align(evo_back_raw); no_evo23 = _align(no_evo23_raw)
_is_evo = evo_back_raw.eid.str.contains("china_evo") & (evo_back_raw.year >= 2025)
n_evo = int(_is_evo.sum())
has_cn = (fin.reg_w == "CN") | (fin.reg_l == "CN")
evo_cn = cmp(evo_back, fin, mask=has_cn); evo_all = cmp(evo_back, fin)
evo_v6 = cmp(evo_back, fin, col="wf_p")
e23_all = cmp(no_evo23, fin); e23_cncn = cmp(no_evo23, fin, mask=(fin.reg_w == "CN") & (fin.reg_l == "CN"))
_p27a, _p27b = no_evo23_raw.attrs["pre"].get(2027, {}), fin.attrs["pre"].get(2027, {})
e23_2027 = max(abs(_p27a[o] - _p27b[o]) for o in _p27b if o in _p27a)
_p27c = evo_back_raw.attrs["pre"].get(2027, {})
evo_moves27 = sorted(((_p27b[o] - _p27c[o], o) for o in _p27b if o in _p27c), key=lambda t: -abs(t[0]))[:6]
evo_rows = (_row2(f"The 2025 and 2026 acts counted as results again ({n_evo} series)", evo_back, extra_mask=has_cn)
            + _row2("The 2023 acts taken out as well", no_evo23, extra_mask=has_cn))
_Eb = evo_back_raw.copy(); _Ev = evo_back_raw.copy(); _Ev["c"] = _Ev.p
evo_cal = bucket_scale(_Eb, _is_evo, B=300); evo_cal_v6 = bucket_scale(_Ev, _is_evo, B=1)

# ── two leads from the 2024 board: Evil Geniuses (kept one of five) and Sentinels (8-0 in offseason series) ──
STAYER = [("One-stayer discount off (a five that kept one player keeps 45% of its old results all season)", dict(OVERLAP_LOW_POWER=None)),
          ("Discount on but never relaxing", dict(OVERLAP_LOW_FADE=None)),
          ("Relaxing twice as fast (half-way back after 4 maps)", dict(OVERLAP_LOW_FADE=4.0)),
          ("Relaxing half as fast (16 maps)", dict(OVERLAP_LOW_FADE=16.0)),
          ("Stronger discount (exponent 4: about 4% of old results on day 0)", dict(OVERLAP_LOW_POWER=4.0))]
LEADS = [("Every changed five discounted in proportion to who left (now the square root)", dict(OVERLAP_POWER=2.0)),
         ("The same, steeper still (exponent 3)", dict(OVERLAP_POWER=3.0)),
         ("Offseason results at one and a half times the weight", dict(OFFSEASON_WEIGHT=1.5)),
         ("Offseason results at double weight", dict(OFFSEASON_WEIGHT=2.0))]
stayer_rows = _rows2(STAYER); lead_rows = _rows2(LEADS)
# the season before last in a player's individual number, fading (NRG 2027: zekken and eeiu)
OLDER = [("Last season only (the older season not counted)", dict(INDIV_OLDER_WEIGHT=0.0)),
         ("Older season counted but never fading", dict(INDIV_OLDER_FADE=None)),
         ("Older season at full weight (now half)", dict(INDIV_OLDER_WEIGHT=1.0)),
         ("Fading twice as fast (4 maps)", dict(INDIV_OLDER_FADE=4.0)), ("Fading half as fast (16 maps)", dict(INDIV_OLDER_FADE=16.0))]
older_rows = _rows2(OLDER)
_last = run(tag=TAG, INDIV_OLDER_WEIGHT=0.0); _onf = run(tag=TAG, INDIV_OLDER_FADE=None)
PH7 = PH[:6] + [("7 other", "Side events (EWC, its qualifiers, invitationals, offseason)")]
last_phase = "".join(row(lab, cmp(_last, fin, mask=fin.phase == k)) for k, lab in PH7)
onf_phase = "".join(row(lab, cmp(_onf, fin, mask=fin.phase == k)) for k, lab in PH7)
last_all = cmp(_last, fin); last_kick = cmp(_last, fin, mask=fin.phase == "1 Kickoff")
_last_ts = truth_stats(_last.attrs["truth"], fin.attrs["truth"])
_p27 = fin.attrs["pre"].get(2027, {}); _p27l = _last.attrs["pre"].get(2027, {})
_r27 = {o: i + 1 for i, o in enumerate(sorted(_p27, key=lambda k: -_p27[k]))}; _r27l = {o: i + 1 for i, o in enumerate(sorted(_p27l, key=lambda k: -_p27l[k]))}
older_moves = sorted(((_p27[o] - _p27l[o], o) for o in _p27 if o in _p27l), key=lambda t: -abs(t[0]))[:6]
_off = run(tag=TAG, OVERLAP_LOW_POWER=None); _nofade = run(tag=TAG, OVERLAP_LOW_FADE=None)
off_phase = "".join(row(lab, cmp(_off, fin, mask=fin.phase == k)) for k, lab in PH[:6])
nofade_phase = "".join(row(lab, cmp(_nofade, fin, mask=fin.phase == k)) for k, lab in PH[:6])
off_all = cmp(_off, fin); off_kick = cmp(_off, fin, mask=fin.phase == "1 Kickoff"); off_s1 = cmp(_off, fin, mask=fin.phase == "3 Stage 1")
nf_s1 = cmp(_nofade, fin, mask=fin.phase == "3 Stage 1")
_two = ((fin.year == 2024) & (fin.winner.isin(["EG", "GEN"]) | fin.loser.isin(["EG", "GEN"])))
off_early = cmp(_off, fin, mask=early); off_early_wo = cmp(_off, fin, mask=early & ~_two)
_p24 = json.load(open(os.path.join(ROOT, "data", "preseason_2024.json")))["teams"]
_t24 = fin.attrs["truth"]; _t24 = _t24[_t24.year == 2024].set_index("org")
_rank24 = {o: i + 1 for i, o in enumerate(sorted(_p24, key=lambda k: -_p24[k]["rating"]))}
def _lead_team(o):
    t = _p24[o]; r = _t24.loc[o]
    return dict(anchor=t["prior"], no_off=t["rating_no_offseason"], rating=t["rating"], off=t.get("offseason_effect") or 0.0,
                maps=t.get("offseason_maps") or 0, last=t.get("last_rating"), pre_c=float(r.pre_c), truth_c=float(r.truth_c), rank=_rank24[o])
L_EG, L_SEN, L_FUR = _lead_team("EG"), _lead_team("SEN"), _lead_team("FUR")
off_rank24 = sorted(_p24, key=lambda o: -(_p24[o].get("offseason_effect") or 0.0)).index("SEN") + 1
_ord = lambda n: f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"

# line-ups: how many of each side's five in a match are not in its opening five
import glob as _glob
_open5 = {y: {o: {p_["url"] for p_ in t["players"]} for o, t in json.load(open(os.path.join(ROOT, "data", f"rosters_{y}.json")))["teams"].items()
              if isinstance(t, dict) and "players" in t} for y in (2024, 2025, 2026)}
assert all(len(v) >= 40 for v in _open5.values()), "opening fives not read"
_mr = []
for _p in _glob.glob(os.path.join(ROOT, "data", "maps", "*.csv")):
    try: _d = pd.read_csv(_p, dtype=str, usecols=["MatchID", "MapNum", "Org", "ProfileURL"])
    except Exception: continue
    _mr.append(_d[_d.MapNum.str.lower() != "all"])
_cnt = pd.concat(_mr).dropna().groupby(["MatchID", "Org", "ProfileURL"]).size().reset_index(name="n")
_five = {(int(mid), org): set(g.sort_values(["n", "ProfileURL"], ascending=[False, True]).ProfileURL.head(5)) for (mid, org), g in _cnt.groupby(["MatchID", "Org"])}
def _chg(r, org):
    a = _five.get((int(r.match_id), org)); b = _open5.get(int(r.year), {}).get(org)
    return np.nan if (not a or not b) else len(a - b)
_c2 = np.array([[_chg(r, r.winner), _chg(r, r.loser)] if r.year >= 2024 else [np.nan, np.nan] for r in fin.itertuples()], float)
_scored = (fin.wf.notna() & fin.wf_p.notna() & (fin.year >= 2024)).values
chg_max = np.where(np.isnan(_c2).all(axis=1), np.nan, np.nanmax(np.where(np.isnan(_c2), -1, _c2), axis=1))
n_both = int(((chg_max == 0) & _scored).sum())
_gone = (chg_max >= 4) & _scored
n_gone = int(_gone.sum()); gone_c = float(fin.wf[_gone].mean()); gone_v = float(fin.wf_p[_gone].mean())
n_follow = sum(len(v) for v in fin.attrs.get("follow_log", {}).values())
# after an international: what the winner did next, and how each model priced it
_D = fin[fin.year >= 2024]; _w = []
for _eid in sorted(e for e in _D.eid.unique() if ("masters" in e and "shanghai_masters" not in e)):
    _ev = _D[_D.eid == _eid].sort_values("date"); _gf = _ev.iloc[-1]
    for _who, _org in (("winner", _gf.winner), ("runner-up", _gf.loser)):
        _n = _D[(_D.year == _gf.year) & (_D.date > _gf.date) & ((_D.winner == _org) | (_D.loser == _org))].sort_values("date").head(8)
        if len(_n) >= 4:
            _w.append((_eid, _who, _org, len(_n), int((_n.winner == _org).sum()), float(_n.wf.mean()), float(_n.wf_p.mean())))
def _agg(who):
    r = [x for x in _w if x[1] == who]; n = sum(x[3] for x in r); w = sum(x[4] for x in r)
    return w, n - w, sum(x[5] * x[3] for x in r) / n, sum(x[6] * x[3] for x in r) / n
win_w, win_l, win_c, win_v = _agg("winner"); ru_w, ru_l, ru_c, ru_v = _agg("runner-up")
champ_rows = "".join(f"<tr><td>{e[5:].replace('_', ' ').title()} {e[:4]}</td><td>{o}</td><td class=mono>{w}-{n - w}</td><td class=mono>{c:.3f}</td><td class=mono>{v:.3f}</td></tr>"
                     for e, who, o, n, w, c, v in _w if who == "winner")
board_mean = {y: float(np.mean(list(v.values()))) for y, v in fin.attrs["pre"].items()}

# low-information events
import re as _re
champ_end = fin[fin.eid.str.fullmatch(r"\d{4}_champions")].groupby("year").date.max().to_dict()
def evclass(r):
    if r.phase != "7 other": return "Main events (Kickoff, Stages, Masters, Champions)"
    if r.date > champ_end.get(r.year, "9999"): return "Offseason events after Champions"
    if "ewc_qual" in r.eid: return "EWC qualifiers"
    if r.eid.endswith("_ewc"): return "EWC main event"
    return "Other in-season side events"
Dm["cls"] = [evclass(r) for r in Dm.itertuples()]; Dv["cls"] = Dm["cls"].values
lo_rows = []
def _lo_row(c, b, o):
    k = "bad" if b["hi"] < 1 else "good"
    return (f"<tr><td>{c}</td><td>{b['n']:,}</td><td class=mono>{b['stated']*100:.1f}%</td><td class=mono>{b['won']*100:.1f}%</td>"
            f"<td class='mono {k}'><b>{b['scale']:.2f}</b> [{b['lo']:.2f}, {b['hi']:.2f}]</td><td class=mono>{o['scale']:.2f}</td></tr>")
for c in ("Main events (Kickoff, Stages, Masters, Champions)", "EWC main event", "EWC qualifiers", "Other in-season side events", "Offseason events after Champions"):
    b = bucket_scale(Dm, Dm.cls == c, B=300); o = bucket_scale(Dv, Dv.cls == c, B=1)
    if not b: continue
    lo_rows.append(_lo_row(c, b, o))
if evo_cal:
    lo_rows.append(_lo_row("<span class=dim>China Evolution Series 2025 and 2026, while it was still rated (now removed)</span>", evo_cal, evo_cal_v6))
# one scale for everything, against a scale fitted on normal events plus a multiplier fitted on earlier post-Champions series
def _wf_two_class(D, col="c", min_train=150, min_low=30):
    from scipy.optimize import minimize_scalar
    L = np.array([d > champ_end.get(y, "9999") for d, y in zip(D.date, D.year)]); out = np.full(len(D), np.nan)
    for m in sorted(D.date.str[:7].unique()):
        tr = (D.date.str[:7] < m).values & D[col].notna().values; te = (D.date.str[:7] == m).values & D[col].notna().values
        if (tr & ~L).sum() < min_train or not te.any(): continue
        beta, xo = fit_surface(D, col, tr & ~L); s_ = 1.0
        if (tr & L).sum() >= min_low:
            d = D[tr & L]; g = d[col].values + offs(d, xo)
            s_ = minimize_scalar(lambda x: ll(g, d.fmt.values, beta * x).mean(), bounds=(0.0, 2.0), method="bounded").x
        d = D[te]; out[te] = ll(d[col].values + offs(d, xo), d.fmt.values, np.where(L[te], beta * s_, beta))
    return out, L
_tc = fin.copy(); _tc["wf"], _L = _wf_two_class(fin)
tc_low = cmp(_tc, fin, mask=pd.Series(_L, index=fin.index)); tc_norm = cmp(_tc, fin, mask=pd.Series(~_L, index=fin.index))

T = fin.attrs["truth"]; ts = truth_stats(T)
pre27 = fin.attrs["pre"].get(2027, {})
top27 = sorted(pre27.items(), key=lambda kv: -kv[1])[:16]

TABS = [("/testing/", "Testing Lab"), ("/testing/report/state_of_benpom", "State of BenPom"), ("/testing/playbook", "Deployment Playbook"),
        ("/testing/report/favorites_lab", "Favorites Lab"), ("/testing/report/final_model", "Final Model"), ("/testing/report/v7_lab", "v7 Lab"), None,
        ("/testing/report/v8_lab", "v8 Lab"), ("/testing/report/roster_adaptation", "Roster"), ("/testing/report/v9_lab", "v9 Lab"),
        ("/testing/report/v10_lab", "v10 Lab"), ("/testing/report/edge_lab", "Edge vs Market"), ("/testing/report/playbook_bt", "Playbook (backtested)"),
        ("/testing/report/preseason_lab", "Preseason Lab"), ("/testing/report/season_chain", "Season Chain"), ("/testing/riot-api", "Riot API")]
tabs = "".join('<span class="brk"></span>' if t is None else
               f'<a href="{t[0]}"{" class=on" if t[0].endswith("season_chain") else ""}>{t[1]}</a>' for t in TABS)
HEAD = "<tr><th>Series</th><th>n</th><th>v6 now</th><th>Season chain</th><th>Difference, millinats [90% range]</th><th>2024 / 2025 / 2026</th></tr>"

HTML = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Season Chain — every season walked forward from its preseason anchor</title>
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=Plus+Jakarta+Sans:wght@700;800&family=JetBrains+Mono:wght@400;700&display=swap" rel="stylesheet">
<style>
 * {{ box-sizing:border-box; margin:0; }}
 :root {{ --ink:#16121d; --dim:#6b6478; --line:#eceef2; --acc:#7c4dd6; --accbg:#f3eefb;
         --good:#1e7a4f; --goodbg:#ecf8f1; --bad:#c0392b; --badbg:#fbeaea; --warn:#b3541e; --warnbg:#fdf3ec; }}
 body {{ font-family:'DM Sans',system-ui,sans-serif; background:#faf9fc; color:var(--ink); line-height:1.55; padding:30px 18px 90px; }}
 .wrap {{ max-width:1040px; margin:0 auto; }}
 h1 {{ font-family:'Plus Jakarta Sans',sans-serif; font-weight:800; font-size:1.55rem; text-align:center; margin:6px 0 2px; }}
 .tagline {{ text-align:center; color:var(--dim); font-size:.9rem; margin-bottom:18px; }}
 .labtabs {{ display:flex; justify-content:center; gap:6px; margin:0 0 18px; flex-wrap:wrap; }}
 .labtabs a {{ font-size:.8rem; font-weight:700; color:var(--dim); text-decoration:none; padding:7px 15px; border-radius:999px; border:1px solid var(--line); background:#fff; white-space:nowrap; }}
 .labtabs a:hover {{ color:var(--ink); background:var(--accbg); }}
 .labtabs a.on {{ color:#fff; background:var(--acc); border-color:var(--acc); }}
 .labtabs .brk {{ flex-basis:100%; height:0; margin:0; }}
 .banner {{ background:var(--warnbg); border:1px solid #f0d9c7; border-left:6px solid var(--warn); border-radius:14px; padding:14px 20px; margin:0 0 18px; font-size:.92rem; }}
 section {{ background:#fff; border:1px solid var(--line); border-radius:18px; padding:24px 28px; margin-bottom:16px; box-shadow:0 3px 14px #00000008; }}
 h2 {{ font-family:'Plus Jakarta Sans',sans-serif; font-weight:800; font-size:1.08rem; margin-bottom:10px; display:flex; align-items:center; gap:10px; flex-wrap:wrap; }}
 h2 .n {{ background:var(--acc); color:#fff; border-radius:8px; font-size:.72rem; min-width:24px; height:24px; padding:0 4px; display:inline-flex; align-items:center; justify-content:center; flex-shrink:0; }}
 p {{ font-size:.9rem; margin:7px 0; }} ul {{ font-size:.9rem; margin:6px 0 6px 20px; }} li {{ margin:3px 0; }}
 .dim {{ color:var(--dim); }} .good {{ color:var(--good); }} .bad {{ color:var(--bad); }}
 .mono {{ font-family:'JetBrains Mono',monospace; font-size:.82em; }}
 .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(215px,1fr)); gap:12px; margin:12px 0; }}
 .card {{ border:1px solid var(--line); border-radius:14px; padding:13px 15px; }}
 .card .lbl {{ font-size:.68rem; font-weight:700; letter-spacing:.8px; text-transform:uppercase; color:var(--dim); }}
 .card .big {{ font-family:'Plus Jakarta Sans',sans-serif; font-weight:800; font-size:1.3rem; margin:2px 0; }}
 .card .sub {{ font-size:.78rem; color:var(--dim); }}
 .scroll {{ overflow-x:auto; }}
 table {{ width:100%; border-collapse:collapse; font-size:.82rem; margin:8px 0; }}
 th {{ text-align:left; color:var(--dim); font-size:.68rem; text-transform:uppercase; letter-spacing:.4px; padding:6px 8px; border-bottom:2px solid var(--line); vertical-align:bottom; }}
 td {{ padding:6px 8px; border-bottom:1px solid var(--line); vertical-align:top; }}
 tr:last-child td {{ border-bottom:0; }}
 .note {{ font-size:.8rem; color:var(--dim); margin-top:6px; }}
 .verdict {{ background:var(--accbg); border-radius:12px; padding:12px 16px; margin:10px 0; font-size:.9rem; }}
</style></head><body><div class="wrap">
<h1>Season Chain</h1>
<div class="tagline">Every season from 2024 walked forward from its own preseason anchor, by the same code that runs the live season.
 Compared with v6 as it stands on {allc['n']:,} scored series (2024, 2025, 2026).</div>
<div class="labtabs">{tabs}</div>

<div class="banner"><b>How to read this page.</b> Log-loss: lower is better, and differences are in millinats (thousandths). Every probability
 is priced walk-forward: each month uses a scale and region offsets fitted only on earlier series, separately for each model. Brackets are 90%
 ranges from resampling team-seasons, which is wider and more honest than resampling series. The preseason model's settings were chosen on
 these same three seasons, so this is strong backtest evidence, not out-of-sample proof; the 2027 season is the real test.</div>

<section>
<h2><span class="n">1</span>The short answers</h2>
<div class="cards">
 <div class="card"><div class="lbl">Overall</div><div class="big {cls(allc)}">{f(allc['d'])} millinats</div>
  <div class="sub">v6 {allc['b']:.4f} to {allc['a']:.4f}; range [{f(allc['lo'])}, {f(allc['hi'])}]. Better in all three seasons
  ({f(allc['per'][0])} / {f(allc['per'][1])} / {f(allc['per'][2])}). On the frozen site scale: {f(allf['d'])}.</div></div>
 <div class="card"><div class="lbl">Where the gain is</div><div class="big">Early, then it tapers</div>
  <div class="sub">Kickoff {f(cmp(fin, v6, mask=fin.phase == '1 Kickoff')['d'])}, first Masters {f(cmp(fin, v6, mask=fin.phase == '2 first Masters')['d'])},
  Stage 1 {f(cmp(fin, v6, mask=fin.phase == '3 Stage 1')['d'])}, Stage 2 {f(cmp(fin, v6, mask=fin.phase == '5 Stage 2')['d'])}.
  Champions is not improved ({f(cmp(fin, v6, mask=fin.phase == '6 Champions')['d'])}).</div></div>
 <div class="card"><div class="lbl">Early-season probabilities</div><div class="big">Now calibrated</div>
  <div class="sub">At Kickoff favourites were stated at {bucket_scale(Dm, Dm.phase == '1 Kickoff', B=1)['stated']*100:.1f}% and won
  {bucket_scale(Dm, Dm.phase == '1 Kickoff', B=1)['won']*100:.1f}%. Before the scale fix the best-fitting scale there was
  {bucket_scale(Dx, Dx.phase == '1 Kickoff', B=1)['scale']:.2f} times the site's.</div></div>
 <div class="card"><div class="lbl">Probability scale</div><div class="big">{beta_fin:.4f}</div>
  <div class="sub">The single scale refitted on the chain's ratings (v6 alone: 0.1272). One scale still serves the whole season.</div></div>
</div>
</section>

<section>
<h2><span class="n">2</span>What changed</h2>
<ul>
 <li><b>Each season starts from its preseason rating.</b> 2024, 2025 and 2026 are now solved the way 2027 is: the preseason rating is the
  anchor on day 0 and fades as the season's maps are played (worth 24 maps, halving every 18 maps a team plays).</li>
 <li><b>Seasons are chained.</b> Each season's preseason file is built from the ratings the previous season closed on, as the chain itself
  rated them. 2023 has no earlier season on disk and is unchanged.</li>
 <li><b>Rosters.</b> A past season's opening five is the five with the most rounds in that season's Kickoff.</li>
 <li><b>Nothing after a season's preseason day feeds its preseason file.</b> Rebuilding each file with every data source cut off at that day
  reproduces it (differences are a constant of 0.06 to 0.08 points from v6's normalisation, with a spread of 0.007).</li>
</ul>
</section>

<section>
<h2><span class="n">3</span>Rosters, offseason events and unrated opponents (30 December)</h2>
<p>Three faults in how a season's opening rating was built, found from the 2024 board (Cloud9 5th after losing leaf and Zellsis; Sentinels
 15th after winning the AfreecaTV League over Paper Rex, DRX and Team Liquid), and fixed for every season including 2027.</p>
<ul>
 <li><b>A signing no longer inherits his new team's results.</b> A player who had only played an offseason event for his new team was counted
  as a returning member and given a fifth of what that team did last season, and the team's "last five" was read from that offseason match, so
  the players he replaced were never seen as having left. A player's record is now last season proper, up to its Champions final. What he
  played for the new team afterwards is read as a direct comparison with team-mates whose value is known (their average value plus ten times
  the gap in damage numbers on the same maps), trusted n / (n + 10) against his Challengers line or the flat no-record value.</li>
 <li><b>Every offseason event is in.</b> Past seasons carried Red Bull Home Ground and nothing else. Walking each team's match list found 22
  more events between a Champions final and the next 1 January (AfreecaTV and SOOP leagues, Sentinels Invitational, SEN City Classic, China
  Evolution Series Act 2, Project Blender, Superdome, Tixinha, the Red Bull qualifiers and others): 365 matches, showmatches left out.</li>
 <li><b>Unrated offseason opponents are held loosely.</b> Their prior (region level plus the estimated T2 gap) was worth 24 maps, the same
  as a five built from player values. It is now worth 3. Held firmly, the non-partner Chinese sides of late 2023, who were close to the
  partners-to-be, dragged the whole China board down.</li>
</ul>
<p>Each line below is the final settings with one of these undone, against the final settings. Positive means undoing it makes predictions worse.</p>
<div class="scroll"><table><tr><th>Undone</th><th>All series, millinats [90% range]</th><th>2024 / 2025 / 2026</th><th>Kickoff and first Masters</th><th>2024 / 2025 / 2026</th></tr>
{undo_rows}</table></div>
<div class="verdict"><b>Reading.</b> The roster rules are the real gain: with the full offseason data in, which is how 2027 runs, the old rules
 cost {f(_old['d'])} millinats overall [{f(_old['lo'])}, {f(_old['hi'])}] and {f(_olde['d'])} over Kickoff and the first Masters
 [{f(_olde['lo'])}, {f(_olde['hi'])}]. The 22 events added that morning are close to neutral on log-loss: a large gain in 2024, little in
 2025, a loss at the 2026 Kickoff that is almost entirely FURIA (0-3 at the Sentinels Invitational with a brand-new five, then four Kickoff
 wins). Measured directly on that morning's build they carry information at full weight: across 140 team-seasons the slope of what the
 first half showed, beyond the rating without offseason results, on the move those results cause was 0.91 [0.17, 1.58] (1.00 / 0.75 / 1.07
 by season). They stay in at full weight, the same as 2027's.</div>
<p class="note">2024 opening board now: {', '.join(f'{i+1}. {html.escape(o)} {v:+.2f}' for i, (o, v) in enumerate(top24))}. Paper Rex opened
 2024 with Monyet in place of Jinggg, who missed Kickoff and Madrid; that, not a model fault, is why they did not open as last season's five.</p>
</section>

<section>
<h2><span class="n">3b</span>The audit round (30 December, evening)</h2>
<p>Nine auditors went through every team of every season (2024 to 2027) against cached VLR match lists and player histories. What reproduced
 cleanly: every Kickoff, Stage, Masters, Champions and EWC match of all 69 orgs is on disk and matches VLR; no org code is shared by two teams;
 every player's status, old team and map count, every departed list, star-loss charge and roster-overlap weight recomputes exactly. What did not:</p>
<ul>
 <li><b>Chinese players' records were mostly invisible.</b> VLR publishes no rating or damage numbers for Chinese events (combat score and
  K/D/A only), and maps without a rating were dropped outright: 31 to 78% of every CN five's maps. 39 of the 60 CN players of 2025 read as
  having no record; a team that kept its five read continuity 0. Maps now count toward a record whatever numbers they carry, and where there
  is no damage figure the individual number is read off combat score above team-mates (correlation with the damage number 0.96 where both exist).</li>
 <li><b>The Challengers stats were cut off.</b> The scraper read only page 1 (110 rows, best rating first) of each event's stats table, so in
  61 of 263 events everyone below about a 1.0 rating was missing: some players had no line at all, the rest were compared with only their
  team's best. All four years were re-scraped (18,936 rows became 31,379).</li>
 <li><b>A late call-up became a full member.</b> A player with three VCT maps after a season in Challengers was valued on those three maps.
  A short VCT record is now blended with his Challengers line (n / (n + 10)), and five maps are needed to count as a record at all.</li>
 <li><b>Zero was not the average team.</b> Each season started from the level the last one closed on and the level drifted (the 2027 board
  averaged −2.5). Every season's board now averages 0 on its preseason day ({", ".join(f"{y}: {v:+.2f}" for y, v in sorted(board_mean.items()))}),
  by one constant per season; no gap between teams moves.</li>
 <li><b>Cross-region credit.</b> A player moving between regions carried the full gap between the two regions' levels. That was a stated
  assumption, to stand unless the data disagreed. It now does, a little and in every season, so the credit is 0.</li>
 <li><b>Mid-season roster changes are followed.</b> When a team has played two matches in a row with a new five, its anchor moves by the value
  of who came in minus who went out and its earlier results count by the share of that match's five still playing. {n_follow} changes of five in
  three seasons (only {n_both:,} of the {allc['n']:,} series have both sides on their opening five).</li>
 <li>Smaller: one player id under two URL spellings (three players) now reads as one player; a team's closing five is read off its last league
  match, not a side event played with a trial line-up; an open slot on a qualifier team is valued as a T2 player.</li>
</ul>
<p>Each line is the final settings with one of these undone, against the final settings (positive = undoing it is worse). The last column is
 the change in squared error against first-half strength.</p>
<div class="scroll"><table><tr><th>Undone</th><th>All series, millinats [90% range]</th><th>2024 / 2025 / 2026</th><th>Kickoff and first Masters</th><th>Squared error vs first half</th></tr>
{undo2_rows}</table></div>
<p><b>Found by the audit, tested, and not adopted.</b> Each line is the final settings with the thing switched ON (negative = it would help).</p>
<div class="scroll"><table><tr><th>Switched on</th><th>All series, millinats [90% range]</th><th>2024 / 2025 / 2026</th><th>Kickoff and first Masters</th><th>Squared error vs first half</th></tr>
{tried_rows}</table></div>
<div class="verdict"><b>Reading.</b> Counting the Chinese records is a correction, not a gain: it is neutral on log-loss. The measurable gains are
 small and come from the short-record blend, the cross-region credit and line-up following. The 293 offseason matches the audit found missing
 (Ascension runs, qualifier rounds against unrated sides, Red Bull play-ins) make predictions <i>worse</i> when counted as results, almost
 entirely through upset losses by strong new fives to unrated sides (Gen.G to True Rippers in December 2023, Heretics to UCAM), so they
 stay on disk and out of the solve. A five that changed name (Giants to GIANTX, SLT Seongnam to VARREL) does not carry its old results:
 both opened higher on them and then lost their first six and eight series. Reading the opening five off the Kickoff opener scores better,
 but only by knowing a stand-in in advance (Leviatan 2026: Neon had played their four November matches and missed two Kickoff matches;
 the live model would have listed him), so the regular five stays.</div>
<p><b>Is the rating too slow after a hot run?</b> No. Adding a term for how far each side has moved since preseason gives a weight of about zero
 on it (measured on the previous build: −0.03 [−0.14, +0.07] overall, −0.07 [−0.23, +0.07] where a side has risen three points or more).
 After the six Masters of 2024-26 the winners went {win_w}-{win_l} in their next eight series (runners-up {ru_w}-{ru_l}); the chain priced
 the winners' matches at {win_c:.3f} against v6's {win_v:.3f}.</p>
<div class="scroll"><table><tr><th>Masters</th><th>Winner</th><th>Next eight series</th><th>Log-loss, chain</th><th>v6</th></tr>{champ_rows}</table></div>
</section>

<section>
<h2><span class="n">3c</span>The China Evolution Series is out of the ratings (30 December, night)</h2>
<p>The six acts of 2025 and 2026 ({n_evo} series) no longer feed any rating: their entries left the event registry and the files stay on
 disk. Teams send trial and second line-ups to them. The audit found 13 series booked to a first team that had fielded its second five, the
 third act of 2026 was never in the data, and while the acts were rated the favourite was stated at {evo_cal['stated']*100:.0f}% and won
 {evo_cal['won']*100:.0f}% of the time. Both lines below are the final data with one change, against the final data; positive means the
 change makes predictions on every other series worse.</p>
<div class="scroll"><table><tr><th>Change</th><th>All series, millinats [90% range]</th><th>2024 / 2025 / 2026</th><th>Series with a China team</th><th>Kickoff and first Masters</th><th>Squared error vs first half</th></tr>
{evo_rows}</table></div>
<div class="verdict"><b>Reading.</b> Putting the 2025 and 2026 acts back costs {f(evo_all['d'])} millinats over all series
 [{f(evo_all['lo'])}, {f(evo_all['hi'])}] and {f(evo_cn['d'])} [{f(evo_cn['lo'])}, {f(evo_cn['hi'])}] on series with a Chinese team; plain v6
 loses {f(evo_v6['d'])} the same way. The 2023 acts are a different thing and stay: China had no league that year, the acts were its teams'
 main competition, and they are most of what the model knows about those teams going into 2024. Taking them out as well costs
 {f(e23_all['d'])} [{f(e23_all['lo'])}, {f(e23_all['hi'])}] overall and {f(e23_cncn['d'])} [{f(e23_cncn['lo'])}, {f(e23_cncn['hi'])}]
 between Chinese teams, and moves no 2027 rating by more than {e23_2027:.2f}. Largest 2027 moves from removing the 2025 and 2026 acts:
 {', '.join(f'{html.escape(o)} {d:+.2f}' for d, o in evo_moves27)}.</div>
</section>

<section>
<h2><span class="n">3d</span>Two leads from the 2024 board: Evil Geniuses and Sentinels (30 December)</h2>
<p><b>Evil Geniuses</b> opened 2024 9th at +3.19 having kept one player of the five that won Champions. The player-built anchor saw the
 rebuild ({L_EG['anchor']:+.2f}). What lifted them was last season's results: a carried result counts by the share of that match's five
 still playing on each side, and the solver takes the geometric mean of the two sides, so a team that kept one of five kept 45% of the
 weight of its old results, not 20%.</p>
<p><b>Adopted: the one-stayer discount, relaxing.</b> A five that kept at most one player now starts the season with a fifth of the weight
 on its old results, and the discount relaxes as the team plays: half-way back to the ordinary weight after 8 maps. Evil Geniuses 2024 now
 open {_ord(L_EG['rank'])} at {L_EG['rating']:+.2f}. A discount that never relaxed made Stage 1 worse in all three seasons; relaxing it was
 the owner's suggestion and removes that. Each line is the final settings with one thing changed (positive = the change is worse).</p>
<div class="scroll"><table><tr><th>Changed</th><th>All series, millinats [90% range]</th><th>2024 / 2025 / 2026</th><th>Kickoff and first Masters</th><th>Squared error vs first half</th></tr>
{stayer_rows}</table></div>
<p>The discount switched off, by part of the season (positive = worse without it):</p>
<div class="scroll"><table><tr><th>Series</th><th>n</th><th>Final</th><th>Discount off</th><th>Difference, millinats [90% range]</th><th>2024 / 2025 / 2026</th></tr>{off_phase}</table></div>
<p>The discount on but never relaxing, by part of the season (positive = worse than the relaxing version):</p>
<div class="scroll"><table><tr><th>Series</th><th>n</th><th>Final</th><th>Never relaxing</th><th>Difference, millinats [90% range]</th><th>2024 / 2025 / 2026</th></tr>{nofade_phase}</table></div>
<p><b>Sentinels</b> opened at {L_SEN['rating']:+.2f} ({_ord(L_SEN['rank'])}) after going 8-0 in series at the Sentinels Invitational and
 the AfreecaTV League (over Paper Rex twice, DRX and Team Liquid). Those {L_SEN['maps']:.0f} maps did count: {L_SEN['off']:+.2f}, from
 {L_SEN['no_off']:+.2f}, the {'largest' if off_rank24 == 1 else f'number {off_rank24}'} offseason move on that board. Within the Americas
 they opened {L_SEN['pre_c']:+.2f} and played the first half at {L_SEN['truth_c']:+.2f}. Nothing tested moves them up without making the
 model worse. Each line is the final settings with the fix switched on (negative = it would help).</p>
<div class="scroll"><table><tr><th>Switched on</th><th>All series, millinats [90% range]</th><th>2024 / 2025 / 2026</th><th>Kickoff and first Masters</th><th>Squared error vs first half</th></tr>
{lead_rows}</table></div>
<div class="verdict"><b>Reading.</b> The relaxing one-stayer discount is worth {f(off_all['d'])} millinats over all series
 [{f(off_all['lo'])}, {f(off_all['hi'])}] and {f(off_kick['d'])} at Kickoff [{f(off_kick['lo'])}, {f(off_kick['hi'])}], with Stage 1
 unchanged ({f(off_s1['d'])} [{f(off_s1['lo'])}, {f(off_s1['hi'])}]; never relaxing costs {f(nf_s1['d'])} there). It is a small gain and
 most of it is 2024: over Kickoff and the first Masters it is {f(off_early['d'])} [{f(off_early['lo'])}, {f(off_early['hi'])}] and
 {f(off_early_wo['d'])} [{f(off_early_wo['lo'])}, {f(off_early_wo['hi'])}] without Gen.G and Evil Geniuses 2024. Weighting offseason
 results more is worse in 2025 and 2026: for every Sentinels 2024 there is a FURIA 2024 ({L_FUR['maps']:.0f} offseason maps,
 {L_FUR['off']:+.2f}, then {L_FUR['truth_c']:+.2f} in the first half against an opening {L_FUR['pre_c']:+.2f}). Measured the same day on the
 build before the discount, and not adopted: each side of a carried game entered on its own against the opponent's closing rating (log-loss
 within 0.2, squared error against first-half strength worse by 0.26 to 0.29 [0.01, 0.57]); offseason results doubled only between two board
 teams (+0.64 [0.0, +1.3]); offseason maps fading the anchor like season maps (+0.34 [−0.1, +0.8]); a Champions map (counted double) or a
 playoff map (counted 1.6 times) losing that extra weight once it is last season's result (+0.1 to +0.2, and 2024 itself is worse without
 the Champions weight); offseason playoff and final maps given the playoff weight, which they do not have (+0.24 [−0.1, +0.5]).</div>
</section>

<section>
<h2><span class="n">3f</span>Two seasons behind a player's individual number (30 December)</h2>
<p>NRG closed 2026 at +5.42 and opened 2027 14th: keiko and brawk (VLR rating 1.11 and 1.09, 15th and 30th of 253 players) left for
 Sentinels, and zekken and eeiu arrived on ordinary 2026 numbers (1.03 each, 74th and 82nd). A player's individual number was read off
 last season alone. It now also counts the season before at half weight, and that older season's share of a team's anchor fades on its own
 clock, halving every 8 maps the team plays. NRG 2027 open {_ord(_r27.get('NRG', 0))} at {_p27.get('NRG', float('nan')):+.2f}
 (last season only: {_ord(_r27l.get('NRG', 0))}, {_p27l.get('NRG', float('nan')):+.2f}). Each line is the final settings with one thing
 changed (positive = the change is worse).</p>
<div class="scroll"><table><tr><th>Changed</th><th>All series, millinats [90% range]</th><th>2024 / 2025 / 2026</th><th>Kickoff and first Masters</th><th>Squared error vs first half</th></tr>
{older_rows}</table></div>
<p>Last season only, by part of the season (positive = worse without the older season):</p>
<div class="scroll"><table><tr><th>Series</th><th>n</th><th>Final</th><th>Last season only</th><th>Difference, millinats [90% range]</th><th>2024 / 2025 / 2026</th></tr>{last_phase}</table></div>
<p>Older season counted but never fading (positive = worse than the fading version):</p>
<div class="scroll"><table><tr><th>Series</th><th>n</th><th>Final</th><th>Never fading</th><th>Difference, millinats [90% range]</th><th>2024 / 2025 / 2026</th></tr>{onf_phase}</table></div>
<div class="verdict"><b>Reading.</b> On at the owner's call. It is worth {f(last_all['d'])} millinats over all series
 [{f(last_all['lo'])}, {f(last_all['hi'])}] and {f(last_kick['d'])} at Kickoff [{f(last_kick['lo'])}, {f(last_kick['hi'])}]. Without the fade
 it was a wash: the Kickoff gain was paid back in Stage 2 and in side events. Two caveats: 2024 cannot test it (there is no older season
 on disk), so the gain is essentially 2026; and with the older season in, opening ratings sit slightly further from first-half strength
 (squared error without it: {f(_last_ts['d_mse'], 2)} [{f(_last_ts['d_lo'], 2)}, {f(_last_ts['d_hi'], 2)}]). Largest 2027 moves:
 {', '.join(f'{html.escape(o)} {d:+.2f}' for d, o in older_moves)}.</div>
<p><b>How the individual number is averaged</b> (tested the same day on the build before this change was the default; millinats, 90% ranges).
 It is the plain average of damage per round above the player's own five over every map of the window.</p>
<ul>
 <li><b>Whole season or recent form?</b> Whole season. A map counting 0.5 to the power of its age over 60, 120 or 240 days: +1.22 [+0.5, +2.0],
  +0.47 [+0.1, +0.8], +0.20 [0.0, +0.4]. Only the player's last event: +1.79 [+0.4, +3.2] (first Masters +9.6); last two events: +0.72.</li>
 <li><b>International or domestic?</b> No real difference. Masters and Champions maps at double or four times the weight: −0.07 [−0.2, +0.1],
  −0.11 [−0.4, +0.2]; at half weight or left out: +0.06, +0.14.</li>
 <li><b>A player who has not played for a while.</b> With no record last season he is valued as a no-record player (his Challengers line if he
  has one, else the flat value). 23 of the 185 no-record players on the 2025 to 2027 boards had five or more rated maps from earlier seasons.
  Giving them the older individual number as well: −0.10 [−0.3, +0.1]. The right direction, not established; left as a switch, off.</li>
</ul>
</section>

<section>
<h2><span class="n">3e</span>Systematic search after BBL and Nongshim 2026 (30 December)</h2>
<p>BBL fielded a whole five promoted from one second-tier team, opened 2026 34th (−2.20), won Kickoff 4-0 (the largest climb of any team,
 +2.5) and still sat 8th in EMEA at +0.28; they then went 1-2 at Santiago and 2-4 in Stage 1. Nongshim opened 14th, won Santiago and were
 2nd (+5.70 to G2's +5.97); they then went 2-4 in Stage 1. The question was whether the model follows results too slowly, in general or for
 rosters it knows little about. Measured on all {allc['n']:,} series (millinats against the final settings, 90% ranges):</p>
<ul>
 <li><b>How wrong the opening rating is depends on the roster.</b> Against first-half strength it misses by 2.0 points (rmse) for fives with
  at most three no-record players and by 3.0 for fives with four or five; whole fives promoted together opened 2.2 too low on average (7 cases,
  from 3.5 too high to 6.4 too low).</li>
 <li><b>Holding those anchors more loosely does not help.</b> An anchor worth 12, 6 or 3 maps per no-record player instead of 24: +0.13,
  +0.56, +1.08 (Kickoff +0.9, +2.5, +4.6). The same per player new to the team: +0.11 to +0.79. A hot start from an unknown roster is as
  often noise as signal.</li>
 <li><b>Recent form is not under-weighted.</b> A term for the last five series carries a negative weight, −0.24 rating points per series of
  surprise [−0.43, −0.06]: the ratings are, if anything, slightly quick.</li>
 <li><b>Internationals.</b> Within a Masters or Champions a team that has beaten expectations keeps doing so (in-sample +1.55 [+0.34, +2.65]),
  but fitted only on earlier internationals the term is worth −5.8 [−16.2, +5.4] on 182 series and all of that is 2024 (−23 / +6 / −1).
  Weighting Masters maps 1.5 or 2 times: +0.29, +0.74, with Stage 1 worse by 1.7 and 3.3 because winners regress. Cross-region offsets
  refitted every match day: no change; weighted toward recent internationals: 3 to 17 worse.</li>
 <li><b>Best-of-fives that are not grand finals</b> (mostly lower finals): the favourite is stated at 65% and wins 56% (66 series, in-sample
  scale 0.54 [0.18, 0.84]). Fitted on earlier ones the correction is worth −2.7 [−21, +15]. Flagged, not built.</li>
 <li><b>The rating core, one step either way</b> (both decay half-lives, the margin power, both ridge terms, the Champions and playoff
  multipliers; 14 runs): nothing is better with the preseason layer in place. Shorter decay (+1.2), linear margins (+2.8) and no playoff
  multiplier (+1.1) are worse.</li>
 <li><b>Calibration by stated chance</b> is within 2 points in every bucket except 60-65% (stated 62.5%, won 59.0%) and 70-75% (72.5%, 76.2%).</li>
</ul>
<div class="verdict"><b>Reading.</b> No change came out of this round. The two cases are what an uncertain opening rating looks like from
 the inside: the model was low on both teams on the day, and closer than v6 on what they did next (BBL's next nine series: chain 0.568,
 v6 0.673; Nongshim's Stage 1: 0.776 against 0.811).</div>
</section>

<section>
<h2><span class="n">4</span>Season chain against v6, by part of the season</h2>
<div class="scroll"><table>{HEAD}{row('<b>All series 2024-2026</b>', allc)}{phase_rows}</table></div>
<div class="scroll"><table>{HEAD}{split_rows}</table></div>
<p class="note">Champions is the one part that does not improve. The 2024 figure is driven by EDward Gaming's title run: the chain had
 China's teams lower against the field at that point than v6 did. 2025 and 2026 show no consistent direction.</p>
</section>

<section>
<h2><span class="n">5</span>The scale mismatch between the anchor and in-season ratings</h2>
<p>The player values behind the preseason rating are fitted to what teams go on to do, so the anchor was on a true-strength scale: the slope
 of first-half strength on the day-0 rating was 1.02. In-season BenPom ratings are spread about one and a half times wider than what follows
 (slope of rest-of-season strength on the mid-season rating: 0.67 for the chain, 0.59 for v6), and the site's probability scale is fitted to
 that wider spread. Mixing the two made every early-season probability too timid.</p>
<p>The fix puts the anchor on the in-season scale: each team's player-built distance from its region's level is centred within the region and
 multiplied by 1.75. With it the day-0 slope is {ts['slope']:.2f}, the same as in season.</p>
<div class="scroll"><table><tr><th>Bucket</th><th>n</th><th>Favourite stated</th><th>Favourite won</th><th>Best-fitting scale [90% range]</th><th>Before the fix</th></tr>
{''.join(cal_rows)}</table></div>
<p class="note">Best-fitting scale is the multiplier on the model's single probability scale that fits the bucket best; 1.00 means the single
 scale is right there. Against the chain before the fix the final settings are worth {f(x10c['d'])} millinats [{f(x10c['lo'])}, {f(x10c['hi'])}]
 ({f(x10c['per'][0])} / {f(x10c['per'][1])} / {f(x10c['per'][2])}).</p>
</section>

<section>
<h2><span class="n">6</span>Each setting, moved one step either way</h2>
<p>Every line is the final settings with one thing changed, against the final settings. Positive means the change makes predictions worse.</p>
<div class="scroll"><table><tr><th>Change</th><th>n</th><th>Final</th><th>Changed</th><th>Difference, millinats [90% range]</th><th>2024 / 2025 / 2026</th></tr>{nb_rows}</table></div>
<p class="note">Choosing the settings on earlier seasons and scoring the next: fitted on 2024 the pick improved 2025 by 4.2 millinats against
 the chain before the fix; fitted on 2024-25 it improved 2026 by 5.0. Fading the anchor faster (half-life 6 maps) is worse in every season.</p>
</section>

<section>
<h2><span class="n">7</span>Events where the ratings carry almost no information</h2>
<p>This is true of v6 as well, and it is separate from the season chain. In some events the favourite's stated chance is close to
 meaningless, because the five on the server is not the team the rating describes. The China Evolution Series was the clearest case and is
 no longer rated (section 3c); its last line is kept here for the record.</p>
<div class="scroll"><table><tr><th>Event class</th><th>n</th><th>Favourite stated</th><th>Favourite won</th><th>Best-fitting scale, chain</th><th>v6</th></tr>
{''.join(lo_rows)}</table></div>
<div class="verdict"><b>Practical reading:</b> treat model prices for offseason events after Champions as near coin flips. Pricing them with
 their own walk-forward multiplier changes log-loss on those {tc_low['n']:,} series by {f(tc_low['d'])} millinats
 [{f(tc_low['lo'])}, {f(tc_low['hi'])}] and on normal events by {f(tc_norm['d'])} [{f(tc_norm['lo'])}, {f(tc_norm['hi'])}]. This is not
 built into the site's probabilities.</div>
</section>

<section>
<h2><span class="n">8</span>Known weak spots</h2>
<ul>
 <li><b>Teams rebuilt in mid-season.</b> In {n_gone} series one side fielded at most one of its opening five (KRÜ 2026, FURIA and Gentle
  Mates in 2025 Stage 2). The two models price them alike (chain {gone_c:.3f}, v6 {gone_v:.3f}, against {allc['a']:.3f} for the chain over all
  series). This bucket looked like a coin flip while it held the China Evolution Series matches played by academy line-ups; those are out of
  the data (section 3c).</li>
 <li><b>Internationals.</b> Cross-region series as a whole are neither better nor worse than v6
  ({f(cmp(fin, v6, mask=fin.cross)['d'])} [{f(cmp(fin, v6, mask=fin.cross)['lo'])}, {f(cmp(fin, v6, mask=fin.cross)['hi'])}]): the first Masters
  improves and Champions does not.</li>
 <li><b>In-sample.</b> The preseason model's constants were chosen on these seasons' openers. The size of the early-season gain is far larger
  than anything tuning can produce, but the smaller settings (spread, half-life, individual weight) are within a millinat of their neighbours.</li>
 <li><b>Not benchmarked against Kalshi.</b> The market data on disk covers May to August 2026, where the chain and v6 are close.</li>
</ul>
</section>

<section>
<h2><span class="n">9</span>Tested and not adopted</h2>
<ul>
 <li>Closing each season at its Champions final instead of 31 December: +0.6 [−0.3, +1.4].</li>
 <li>Stronger or weaker anchor (12 to 48 maps) and half-lives from 6 to 60 maps: flat between 18 and 36 maps of half-life; 6 is worse.</li>
 <li>Offseason results at half weight, or not counted at all: no measurable difference on log-loss (section 6); the direct test in
  section 3 supports full weight.</li>
 <li>Trusting the direct comparison more or less (5 to 40 maps instead of 10): flat.</li>
 <li>Keeping unrated offseason opponents out of their region's average: no gain.</li>
 <li>Line-up following in other forms (anchor reset at full strength, rescaled, blended; acting after one match; only on two or more new
  players): each within a millinat of zero or worse than the version kept in section 3b.</li>
 <li>Old-team share 0.6 to 1.0: flat.</li>
 <li>Region carry-over anywhere from 0 to 0.5: indistinguishable; full carry-over is worse.</li>
 <li>A separate probability scale for the early season: unnecessary once the anchor is on the in-season scale.</li>
</ul>
</section>

<section>
<h2><span class="n">10</span>The 2027 board under the chain</h2>
<p>{', '.join(f'{i+1}. {html.escape(o)} {v:+.2f}' for i, (o, v) in enumerate(top27))}</p>
<p class="note">Zero is the average of the 48 teams on the board on 1 January. Differences between teams are what the model prices.</p>
</section>
</div></body></html>"""

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as fh:
    fh.write(HTML)
print("wrote", OUT, len(HTML), "bytes")
