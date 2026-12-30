"""Would RGT (rating given team round win % — and role) do better than "rating above own teammates"
as the model's measure of a player's individual value?  -> testing_lab/out/preseason_rgt.json

Three measures, all built only from events finished before each season's Kickoff, trailing 400 days, shrunk:
  z        rating minus the average of his own team's five on the map            (what the model uses)
  rgt      rating minus the rating expected from his team's round win %         (RGT as the site computes it)
  rgt_role same, with the expected rating fitted separately for each role       (RGT as the article describes it)
"""
import os, sys, json
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE)
from run_lab import *            # harness + t2_extra, who_left, departures, day0, ci90, walk_all, region_table
import EventLeaderboards as EL

ROLE = dict(jett="Duelist", reyna="Duelist", raze="Duelist", neon="Duelist", yoru="Duelist", iso="Duelist", waylay="Duelist", phoenix="Duelist",
            sova="Initiator", breach="Initiator", fade="Initiator", kayo="Initiator", gekko="Initiator", tejo="Initiator", skye="Initiator",
            omen="Controller", brimstone="Controller", viper="Controller", astra="Controller", harbor="Controller", clove="Controller",
            killjoy="Sentinel", cypher="Sentinel", sage="Sentinel", chamber="Sentinel", deadlock="Sentinel", vyse="Sentinel")
R0 = 220.0

def role_of(agents_json):
    try: use = json.loads(agents_json)
    except Exception: return None
    sh = {}
    for a, pct in use.items():
        r = ROLE.get(a)
        if r: sh[r] = sh.get(r, 0.0) + float(pct or 0)
    tot = sum(sh.values())
    if tot <= 0: return None
    top = max(sh, key=sh.get)
    return top if sh[top] / tot >= 0.5 else "Flex"

# ---- player-event table ------------------------------------------------------
roles = pd.read_csv(os.path.join(os.path.dirname(_HERE), "out", "player_event_roles.csv"), dtype=str)
roles["role2"] = roles.agents.map(role_of)
ROLE_OF = {(e, u): r for e, u, r in zip(roles.eid, roles.url, roles.role2)}
rows = []
for e in MTF.ALL_EVENTS:
    eid = e["id"]; fp = os.path.join(DATA, f"{eid}.csv")
    if e.get("year", 0) > 2026 or not os.path.exists(fp) or eid not in BRT.EVENT_DATES: continue
    df = pd.read_csv(fp, dtype=str); ratios = EL._rgt_org_ratios(eid)
    if "R2.0" not in df.columns or not ratios: continue
    for _, r in df.iterrows():
        try: rnd = float(r["Rnd"]); rt = float(r["R2.0"])
        except Exception: continue
        sh = ratios.get(r["Org"])
        if sh is None or not (rnd > 0): continue
        rows.append(dict(eid=eid, end=BRT.EVENT_DATES[eid][1], pu=r["ProfileURL"], org=r["Org"], rnd=rnd, r=rt, share=sh, role=ROLE_OF.get((eid, r["ProfileURL"]))))
PE = pd.DataFrame(rows)
PE = PE[np.isfinite(PE.r) & np.isfinite(PE.share) & np.isfinite(PE.rnd) & (PE.r > 0)].reset_index(drop=True)
print(f"player-event rows: {len(PE)}; with a role: {PE.role.notna().sum()} ({PE.role.notna().mean():.0%}); events {PE.eid.nunique()}")

def fit_line(d):
    if len(d) < 30 or d.share.std() < 1e-6: return None
    b = np.polyfit(d.share, d.r, 1)
    assert np.isfinite(b).all(), "expected-rating fit failed"
    return float(b[1]), float(b[0])

def measures(c):
    """per-player values as of this season's Kickoff: dicts pu -> shrunk value, for rgt and rgt_role; plus the fits."""
    if hasattr(c, "_rgt"): return c._rgt
    lo = (datetime.strptime(c.T0, "%Y-%m-%d") - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
    tr = PE[(PE.end < c.T0) & (PE.rnd >= 75)]
    pooled = fit_line(tr); by_role = {r: (fit_line(tr[tr.role == r]) or pooled) for r in ("Duelist", "Initiator", "Controller", "Sentinel", "Flex")}
    w = PE[(PE.end < c.T0) & (PE.end >= lo)].copy()
    w["e_pool"] = pooled[0] + pooled[1] * w.share
    w["e_role"] = [(by_role.get(r) or pooled)[0] + (by_role.get(r) or pooled)[1] * sh for r, sh in zip(w.role, w.share)]
    w["d_pool"] = w.r - w.e_pool; w["d_role"] = w.r - w.e_role
    out = {}
    for pu, d in w.groupby("pu"):
        n = d.rnd.sum(); k = n / (n + R0)
        out[pu] = dict(rgt=float((d.d_pool * d.rnd).sum() / n * k), rgt_role=float((d.d_role * d.rnd).sum() / n * k), rnd=float(n),
                       role=(d.dropna(subset=["role"]).groupby("role").rnd.sum().idxmax() if d.role.notna().any() else None))
    c._rgt = (out, pooled, by_role); return c._rgt

def col(c, key):
    P = players(c); m = measures(c)[0]
    return np.array([m.get(pu, {}).get(key, 0.0) if h else 0.0 for pu, h in zip(P.pu, P.has)], float)

OUT = {}
# ---- 1. how the measures relate, and the role tilt in "above teammates" --------
allz = []; 
for Y in YEARS:
    c = CTX[Y]; P = players(c); m = measures(c)[0]
    for pu, h, zs in zip(P.pu, P.has, P.zs):
        if h and pu in m: allz.append(dict(Y=Y, zs=zs, rgt=m[pu]["rgt"], rgt_role=m[pu]["rgt_role"], role=m[pu]["role"]))
Z = pd.DataFrame(allz)
OUT["n_players"] = int(len(Z))
OUT["corr"] = dict(z_rgt=float(np.corrcoef(Z.zs, Z.rgt)[0, 1]), z_rgtrole=float(np.corrcoef(Z.zs, Z.rgt_role)[0, 1]), rgt_rgtrole=float(np.corrcoef(Z.rgt, Z.rgt_role)[0, 1]))
OUT["by_role"] = {r: dict(n=int(len(d)), z=float(d.zs.mean()), rgt=float(d.rgt.mean()), rgt_role=float(d.rgt_role.mean())) for r, d in Z.groupby("role")}
OUT["fits_2026"] = dict(pooled=measures(CTX[2026])[1], by_role=measures(CTX[2026])[2])
print("corr:", {k: round(v, 3) for k, v in OUT["corr"].items()})
print("mean value by role (z / rgt / rgt_role):", {r: (round(v["z"], 3), round(v["rgt"], 3), round(v["rgt_role"], 3), v["n"]) for r, v in OUT["by_role"].items()})

# ---- 2. as the model's individual term -----------------------------------------
def model(c, key=None, K=8.0, star=None):
    P = players(c); ex = t2_extra(c)
    if key is not None:
        ex = ex + np.where(P.has.values, K * col(c, key) - 8.0 * P.zs.values, 0.0)
    if star is not None: ex = ex + star(c)
    return rating(c, prior(c, extra=ex), rd_adj=who_left(c))
base = day0(lambda c: model(c)); none = day0(lambda c: model(c, "rgt", 0.0))
wf_base = walk_all(lambda c: prior(c, extra=t2_extra(c)), who_left)
def wf_for(key, K):
    def pr(c):
        P = players(c); return prior(c, extra=t2_extra(c) + np.where(P.has.values, K * col(c, key) - 8.0 * P.zs.values, 0.0))
    return walk_all(pr, who_left)
OUT["term"] = {"current": dict(ll=float(base["ll"].mean()), acc=base["acc"], corr=base["corr"]),
               "no_individual_term": dict(ll=float(none["ll"].mean()), acc=none["acc"], corr=none["corr"], d_ll=[x * 1000 for x in ci90(none["ll"] - base["ll"])], d_se=ci90(none["se"] - base["se"]))}
GRID = (2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0)
for key in ("rgt", "rgt_role"):
    res = {}
    for K in GRID:
        e = day0(lambda c, K=K: model(c, key, K)); res[K] = e
    best = min(GRID, key=lambda K: res[K]["ll"].mean() + 0 * res[K]["se"].mean())
    best_se = min(GRID, key=lambda K: res[K]["se"].mean())
    # weight chosen on the other two seasons (by squared error), scored on the third
    per = {K: {Y: None for Y in YEARS} for K in GRID}
    for K in GRID:
        for Y in YEARS:
            c = CTX[Y]; r = model(c, key, K); x, y, _ = truth_pairs(c, r); per[K][Y] = (series_ll(c, r), (x - y) ** 2)
    ll = []; se = []; pick = {}
    for Y in YEARS:
        tr = [yy for yy in YEARS if yy != Y]; kb = min(GRID, key=lambda K: np.mean(np.concatenate([per[K][yy][1] for yy in tr])))
        pick[int(Y)] = kb; ll += list(per[kb][Y][0]); se += list(per[kb][Y][1])
    wl_, kick = wf_for(key, best_se)
    OUT["term"][key] = dict(grid={str(K): dict(ll=float(res[K]["ll"].mean()), acc=res[K]["acc"], corr=res[K]["corr"],
                                               d_ll=[x * 1000 for x in ci90(res[K]["ll"] - base["ll"])], d_se=ci90(res[K]["se"] - base["se"])) for K in GRID},
                            best_ll=best, best_se=best_se, heldout=dict(pick=pick, d_ll=[x * 1000 for x in ci90(np.array(ll) - base["ll"])], d_se=ci90(np.array(se) - base["se"])),
                            wf=dict(K=best_se, d=[x * 1000 for x in ci90(wl_ - wf_base[0])], d_kick=[x * 1000 for x in ci90((wl_ - wf_base[0])[kick])], d_later=[x * 1000 for x in ci90((wl_ - wf_base[0])[~kick])]))
    print(key, "grid:", {K: (round(res[K]["ll"].mean(), 4), round(res[K]["se"].mean() - base["se"].mean(), 3)) for K in GRID}, "| held-out", pick, [round(x, 2) for x in OUT["term"][key]["heldout"]["d_ll"]], [round(x, 2) for x in OUT["term"][key]["heldout"]["d_se"]])

# ---- 3. head to head against what a model WITHOUT any individual term misses ----
rows = []
for Y in YEARS:
    c = CTX[Y]; P = players(c); r = model(c, "rgt", 0.0); x, y, ts = truth_pairs(c, r)
    zc, rc, rr = P.zs.values * P.has.values, col(c, "rgt"), col(c, "rgt_role")
    for (yy, t), xi, yi in zip(ts, x, y):
        m = (P.t == t).values; rows.append(dict(Y=Y, fe=f"{Y}{REG[t]}", miss=yi - xi, S_z=zc[m].sum(), S_rgt=rc[m].sum(), S_rgtrole=rr[m].sum()))
D = pd.DataFrame(rows)
def multi(cols):
    X = D[cols].astype(float).copy()
    for cn in cols: X[cn] = X[cn] - D.groupby("fe")[cn].transform("mean")
    y = (D.miss - D.groupby("fe").miss.transform("mean")).values; Xm = X.values; b = np.linalg.lstsq(Xm, y, rcond=None)[0]
    r = RNG(0); bs = np.array([np.linalg.lstsq(Xm[ix], y[ix], rcond=None)[0] for ix in (r.integers(0, len(y), len(y)) for _ in range(3000))])
    lo, hi = np.percentile(bs, [5, 95], axis=0); oos = np.zeros(len(y))
    for Y in YEARS:
        tr = (D.Y != Y).values; oos[~tr] = Xm[~tr] @ np.linalg.lstsq(Xm[tr], y[tr], rcond=None)[0]
    return dict(coef={c_: [float(v), float(a), float(bb)] for c_, v, a, bb in zip(cols, b, lo, hi)}, r2_oos=float(1 - ((y - oos) ** 2).sum() / (y ** 2).sum()))
OUT["race"] = {k: multi(v) for k, v in (("z", ["S_z"]), ("rgt", ["S_rgt"]), ("rgt_role", ["S_rgtrole"]), ("z+rgt_role", ["S_z", "S_rgtrole"]), ("z+rgt", ["S_z", "S_rgt"]))}
for k, v in OUT["race"].items(): print("race", k, {a: [round(x, 2) for x in b] for a, b in v["coef"].items()}, "held-out R2", round(v["r2_oos"], 3))

# ---- 4. as the definition of a star ----------------------------------------------
def star_values(c, key):
    """team -> list of departed players' values under `key` (z uses the model's shrunk z)."""
    d = departures(c); m = measures(c)[0]; out = {}
    for t in c.teams:
        out[t] = [(d[t]["zs"][p] if key == "z" else m.get(p, {}).get(key, 0.0)) for p in d[t]["dep"]]
    return out
bars = {}
for key in ("z", "rgt", "rgt_role"):
    vals = np.concatenate([[v for v in (players(CTX[Y]).zs[players(CTX[Y]).has].values if key == "z" else col(CTX[Y], key)[players(CTX[Y]).has.values])] for Y in YEARS])
    bars[key] = {q: float(np.quantile(vals, q)) for q in (0.75, 0.89)}
OUT["star"] = {}
cur = {Y: region_table(CTX[Y], model(CTX[Y])) for Y in YEARS}
for key in ("z", "rgt", "rgt_role"):
    OUT["star"][key] = {}
    for q in (0.75, 0.89):
        bar = bars[key][q]; rws = []
        for Y in YEARS:
            c = CTX[Y]; sv = star_values(c, key)
            for t, v in cur[Y].items(): rws.append(dict(Y=Y, fe=f"{Y}{REG[t]}", miss=v["act"] - v["pred"], s=sum(max(x - bar, 0.0) for x in sv[t])))
        S = pd.DataFrame(rws); x = (S.s - S.groupby("fe").s.transform("mean")).values; y = (S.miss - S.groupby("fe").miss.transform("mean")).values
        r = RNG(0); bs = []
        for _ in range(3000):
            i = r.integers(0, len(x), len(x))
            if x[i] @ x[i] > 1e-12: bs.append((x[i] @ y[i]) / (x[i] @ x[i]))
        b = float((x @ y) / (x @ x)); sd = float(S.s[S.s > 0].mean()) if (S.s > 0).any() else 0.0
        by = {}
        for Y in YEARS:
            m_ = (S.Y == Y).values
            by[int(Y)] = float((x[m_] @ y[m_]) / (x[m_] @ x[m_])) if x[m_] @ x[m_] > 1e-12 else None
        # in the solve, at the weight the residuals imply (scaled up for the prior's share of the rating)
        w = max(-b, 0.0) / 0.7
        def st(c, key=key, bar=bar, w=w):
            P = players(c); sv = star_values(c, key); return np.array([-w * sum(max(v - bar, 0.0) for v in sv[t]) / 5.0 for t in P.t])
        e = day0(lambda c: model(c, star=st))
        OUT["star"][key][str(q)] = dict(bar=bar, teams=int((S.s > 0).sum()), coef=[b, float(np.percentile(bs, 5)), float(np.percentile(bs, 95))], share_nonneg=float(np.mean(np.array(bs) >= 0)),
                                        typical_effect=b * sd, by_season=by, weight=w, d_ll=[v * 1000 for v in ci90(e["ll"] - base["ll"])], d_se=ci90(e["se"] - base["se"]))
        print("star", key, q, "bar", round(bar, 3), "teams", int((S.s > 0).sum()), "coef", [round(v, 1) for v in OUT["star"][key][str(q)]["coef"]], "typical", round(b * sd, 2), by, "| in solve dLL", [round(v, 1) for v in OUT["star"][key][str(q)]["d_ll"]], "dSE", [round(v, 2) for v in OUT["star"][key][str(q)]["d_se"]])
# ---- 5. the 2027 board: who left, and how each measure rates them -----------------
class _C: pass
c27 = _C(); c27.T0 = "2027-01-01"
m27, pooled27, role27 = measures(c27)
doc = json.load(open(os.path.join(DATA, "preseason_2027.json")))
lo27 = "2025-11-27"
a = ALLM[ALLM.MatchID.isin(mid_date) & ALLM.r.notna()].copy(); a["date"] = a.MatchID.map(mid_date)
a = a[(a.date >= lo27) & (a.date < c27.T0)]
a["tm"] = a.groupby(["MatchID", "MapNum", "Org"]).r.transform("mean"); a["z"] = a.r - a.tm
zg = a.groupby("ProfileURL").agg(z=("z", "mean"), n=("z", "size"), r=("r", "mean"), name=("Player", "last"))
last = {}
for g in s.games:
    if g["date_s"] > "2026-10-18" or g["date_s"] < "2026-01-01": continue
    for side in ("winner", "loser"):
        o = ROS.get((g["match_id"], g[side]))
        if o: last[g[side]] = o
BAR_Z, BAR_R = 0.05, OUT["star"]["rgt_role"]["0.89"]["bar"]
W_R = OUT["star"]["rgt_role"]["0.89"]["weight"]
board = {}
for org, t in doc["teams"].items():
    now = {p["url"] for p in t["players"]}; gone = []
    for pu in (last.get(org) or set()) - now:
        if pu not in zg.index or zg.loc[pu, "n"] < 3: continue
        zs_ = float(zg.loc[pu, "z"] * zg.loc[pu, "n"] / (zg.loc[pu, "n"] + 10.0)); mm = m27.get(pu, {})
        gone.append(dict(alias=str(zg.loc[pu, "name"]), role=mm.get("role"), vlr=float(zg.loc[pu, "r"]), z=zs_, rgt=mm.get("rgt"), rgt_role=mm.get("rgt_role")))
    if gone:
        board[org] = dict(name=t["name"], gone=sorted(gone, key=lambda x: -(x["rgt_role"] if x["rgt_role"] is not None else -9)),
                          charge_rgt_role=float(-W_R * sum(max((x["rgt_role"] or 0.0) - BAR_R, 0.0) for x in gone)))
OUT["board_2027"] = dict(bar_z=BAR_Z, bar_rgt_role=BAR_R, weight_rgt_role=W_R, teams=board, fits=dict(pooled=pooled27, by_role=role27))
for org in ("LOUD", "MIBR", "M8", "FS", "KRÜ", "NRG", "FNC"):
    if org in board: print(org, round(board[org]["charge_rgt_role"], 2), [(x["alias"], x["role"], round(x["vlr"], 2), round(x["z"], 3), None if x["rgt_role"] is None else round(x["rgt_role"], 3)) for x in board[org]["gone"]])
json.dump(OUT, open(os.path.join(os.path.dirname(_HERE), "out", "preseason_rgt.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("wrote preseason_rgt.json")
