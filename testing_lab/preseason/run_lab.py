"""Preseason-model lab: every number on /testing/report/preseason_lab.

    python3 testing_lab/preseason/run_lab.py      # writes testing_lab/out/preseason_lab.json
    python3 testing_lab/gen_preseason_report.py   # renders the page from that file

Sample: the three season openers the corpus allows (2024, 2025, 2026) — the
roster each team opened Kickoff with, everything known before Kickoff, scored
on Kickoff series and on first-half strength. Read-only on the repo's data.
"""
import os, sys, json
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from harness import *                      # S, CTX, ROS, ALLM, players, prior, rating, series_ll, truth_pairs, ...
import BuildPreseasonRatings as BP
from scipy.optimize import minimize_scalar

s = S
OUT = os.path.join(os.path.dirname(_HERE), "out", "preseason_lab.json")
mid_date = {g["match_id"]: g["date_s"] for g in s.games}
RNG = lambda seed=0: np.random.default_rng(seed)


def ci90(v, B=3000, seed=0):
    v = np.asarray(v, float); r = RNG(seed)
    bs = [v[r.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return [float(v.mean()), float(np.percentile(bs, 5)), float(np.percentile(bs, 95))]


# ── per-player Challengers lines, exactly as production reads them ────────────
def t2cols(c):
    if hasattr(c, "_t2"): return c._t2
    lines = BP.load_challengers(c.Y - 1); P = players(c)
    has = np.zeros(len(P), bool); zs = np.zeros(len(P)); rnd = np.zeros(len(P)); rr = np.full(len(P), np.nan)
    for i, pu in enumerate(P.pu):
        ln = lines.get(BP._player_id(pu))
        if ln:
            has[i] = True; rnd[i] = ln["rounds"]; rr[i] = ln["rating"]
            zs[i] = ln["standout"] * ln["rounds"] / (ln["rounds"] + BP.T2_SHRINK_ROUNDS)
    c._t2 = (has, zs, rnd, rr); return c._t2


def t2_extra(c):
    """Production's T2 value minus the flat value prior() already gave the player."""
    P = players(c); nh = ~P.has.values; est = P.est.values; has, zs, _, _ = t2cols(c)
    val = np.where(est, BP.T2_LEVEL_ESTABLISHED, BP.T2_LEVEL_NEW) + BP.K_Z * zs
    return np.where(nh & has, val - np.where(est, -0.3, -0.5), 0.0)


# ── who left: per-game shift on carried results (centred, org-specific) ───────
def who_left(c):
    if hasattr(c, "_wl"): return c._wl
    lo = (datetime.strptime(c.T0, "%Y-%m-%d") - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
    a = ALLM[ALLM.MatchID.isin(mid_date) & ALLM.r.notna()].copy(); a["date"] = a.MatchID.map(mid_date)
    a = a[(a.date < c.T0) & (a.date >= lo)]
    a["tm"] = a.groupby(["MatchID", "MapNum", "Org"]).r.transform("mean"); a["z"] = a.r - a.tm
    g = a.groupby(["ProfileURL", "Org"]).z.agg(["mean", "size"])
    zo = {k: v["mean"] * v["size"] / (v["size"] + 10.0) for k, v in g.to_dict("index").items()}
    dw = np.zeros(len(s.games)); dl = np.zeros(len(s.games))
    for i, gm in enumerate(s.games[:c.n0]):
        for side, arr in (("winner", dw), ("loser", dl)):
            org = gm[side]; cur = c.roster.get(org); G = ROS.get((gm["match_id"], org))
            if cur is None or not G: continue
            keep = G & cur
            if not keep or len(keep) == len(G): continue
            arr[i] = sum(zo.get((p, org), 0.0) for p in keep) - len(keep) / len(G) * sum(zo.get((p, org), 0.0) for p in G)
    c._wl = BP.K_Z * (dw - dl); return c._wl


# ── last season's final five, who left it, and how good they were ─────────────
def departures(c):
    if hasattr(c, "_dep"): return c._dep
    zs = {pu: st["z"] * st["n"] / (st["n"] + 10.0) for pu, st in c.pstats.items() if st["n"] >= 3}; last = {}
    for g in s.games[:c.n0]:
        if g["date_s"] > CHAMPS_END[c.Y]: continue
        for side in ("winner", "loser"):
            o = ROS.get((g["match_id"], g[side]))
            if o: last[g[side]] = o
    out = {}
    for t in c.teams:
        old = last.get(t) or set(); dep = old - c.roster[t]
        zo = sorted(((zs.get(p, 0.0), p) for p in old), reverse=True); top2 = {p for _, p in zo[:2]}
        out[t] = dict(old=old, dep=dep, zs={p: zs.get(p, 0.0) for p in old}, lost_top2=len(dep & top2),
                      lost_best=bool(zo) and zo[0][1] in dep,
                      stars=[(str(p).split("/")[-1], round(zs.get(p, 0.0), 3)) for p in dep if zs.get(p, 0.0) > 0.05])
    c._dep = out; return out


def star_extra(c, bar, w):
    """Team-level charge spread over the five roster rows so prior() can add it."""
    P = players(c); d = departures(c)
    return np.array([-w * sum(max(z - bar, 0.0) for p, z in d[t]["zs"].items() if p in d[t]["dep"]) / 5.0 for t in P.t])


# ── the model ladder ──────────────────────────────────────────────────────────
def m_v6(c):        return c.s.solve_x(c.n0, c.Y, c.chain)
def m_flat(c):      return rating(c, prior(c))
def m_t2(c):        return rating(c, prior(c, extra=t2_extra(c)))
def m_wl(c):        return rating(c, prior(c, extra=t2_extra(c)), rd_adj=who_left(c))
def m_star(c, bar=BP.STAR_LOSS_BAR, w=20.0):
    return rating(c, prior(c, extra=t2_extra(c) + star_extra(c, bar, w)), rd_adj=who_left(c))
LADDER = [("coin", "Coin flip", lambda c: np.zeros(c.s.n_t)),
          ("v6", "In-season model alone at season start (no preseason layer)", m_v6),
          ("flat", "Preseason layer, flat value for every no-history player (live until 29 Dec)", m_flat),
          ("t2", "+ T2 players valued from their Challengers stats", m_t2),
          ("wl", "+ last season's results corrected for who left", m_wl),
          ("star", "+ extra charge for departed stars (bar 0.05, weight 20)", m_star)]


def day0(fn):
    ll = []; se = []; hit = []; per = {}; xs = []; ys = []
    for Y in YEARS:
        c = CTX[Y]; r = fn(c); l = series_ll(c, r); ll += list(l); per[Y] = float(l.mean())
        hit += [bool(r[s.tidx[x["winner"]]] > r[s.tidx[x["loser"]]]) for x in c.kseries]
        x, y, _ = truth_pairs(c, r); se += list((x - y) ** 2); xs += list(x); ys += list(y)
    xs = np.array(xs); ys = np.array(ys)
    return dict(ll=np.array(ll), se=np.array(se), acc=float(np.mean(hit)), per=per,
                corr=float(np.corrcoef(xs, ys)[0, 1]) if xs.std() > 1e-9 else None, rmse=float(np.sqrt(np.mean(se))))


def walk(c, pr, adj):
    kset = {y["match_id"] for y in c.kseries}
    ser = sorted((mid_date[x["match_id"]], x["match_id"], x) for x in s.series
                 if x["match_id"] in mid_date and c.T0 <= mid_date[x["match_id"]] <= HALF_END[c.Y]
                 and x["winner"] in c.roster and x["loser"] in c.roster and x["winner"] in s.tidx and x["loser"] in s.tidx)
    out = []; cur = None; r = None
    for d, mid, x in ser:
        if d != cur:
            cur = d; nh = s._n_hist(int(np.datetime64(d, "D").astype(int)), inclusive=False)
            played = np.zeros(s.n_t); np.add.at(played, s.wi[c.n0:nh], 1); np.add.at(played, s.li[c.n0:nh], 1)
            r = s.solve_y(nh, c.Y, c.chain, c.cw, c.cl, np.ones(len(c.off)), pr, 24.0 * 0.5 ** (played / 12.0), rd_adj=adj)
        dd = r[s.tidx[x["winner"]]] - r[s.tidx[x["loser"]]]
        out.append((-math.log(max(p_series(1 / (1 + math.exp(-BETA * dd)), x["fmt"]), 1e-9)), mid in kset))
    return out


def walk_all(pr_fn, adj_fn):
    ll = []; kick = []
    for Y in YEARS:
        c = CTX[Y]; o = walk(c, pr_fn(c), adj_fn(c)); ll += [a for a, _ in o]; kick += [b for _, b in o]
    return np.array(ll), np.array(kick)


def region_table(c, r):
    """per team: model rating and first-half strength, both relative to the region's teams, and regional finish."""
    out = {}
    for reg in BRT.REGS:
        ts = [t for t in c.teams if REG[t] == reg and c.truth_n[s.tidx[t]] >= 6]
        if len(ts) < 4: continue
        x = np.array([r[s.tidx[t]] for t in ts]); y = np.array([c.truth[s.tidx[t]] for t in ts])
        order = list(np.argsort(-y))
        for i, t in enumerate(ts):
            out[t] = dict(pred=float(x[i] - x.mean()), act=float(y[i] - y.mean()), finish=order.index(i) + 1, of=len(ts))
    return out


def main():
    R = {"sample": {"seasons": list(YEARS), "kickoff_series": int(sum(len(CTX[Y].kseries) for Y in YEARS)),
                    "team_seasons": int(sum(len(truth_pairs(CTX[Y], m_flat(CTX[Y]))[0]) for Y in YEARS)), "beta": BETA}}

    # 1. ladder ---------------------------------------------------------------
    d0 = {k: day0(fn) for k, _, fn in LADDER}
    wf = {"flat": walk_all(lambda c: prior(c), lambda c: None),
          "t2": walk_all(lambda c: prior(c, extra=t2_extra(c)), lambda c: None),
          "wl": walk_all(lambda c: prior(c, extra=t2_extra(c)), who_left),
          "star": walk_all(lambda c: prior(c, extra=t2_extra(c) + star_extra(c, BP.STAR_LOSS_BAR, 20.0)), who_left)}
    R["sample"]["first_half_series"] = int(len(wf["flat"][0]))
    lad = []; prev = None
    for k, label, _ in LADDER:
        e = d0[k]; row = dict(key=k, label=label, ll=float(e["ll"].mean()), per=e["per"], acc=e["acc"], corr=e["corr"], rmse=e["rmse"])
        if prev is not None and k not in ("v6",):
            row["d_ll_prev"] = [x * 1000 for x in ci90(e["ll"] - d0[prev]["ll"])]
            row["d_se_prev"] = ci90(e["se"] - d0[prev]["se"])
        if k in ("t2", "wl", "star"):
            row["d_ll_flat"] = [x * 1000 for x in ci90(e["ll"] - d0["flat"]["ll"])]
        if k in wf:
            ll, kick = wf[k]; row["wf_all"] = float(ll.mean()); row["wf_kick"] = float(ll[kick].mean()); row["wf_later"] = float(ll[~kick].mean())
            if k != "flat":
                pk = {"t2": "flat", "wl": "t2", "star": "wl"}[k]; b = wf[pk][0]
                row["wf_d_prev"] = [x * 1000 for x in ci90(ll - b)]
                row["wf_d_prev_kick"] = [x * 1000 for x in ci90((ll - b)[kick])]
                row["wf_d_prev_later"] = [x * 1000 for x in ci90((ll - b)[~kick])]
        lad.append(row); prev = k
    R["ladder"] = lad

    # 2. team-season table (for every historical view below) -------------------
    rows = []
    for Y in YEARS:
        c = CTX[Y]; P = players(c); has, zs, _, _ = t2cols(c); dep = departures(c); rp = rprev(c); rm = regmeans(c, rp)
        T = {k: region_table(c, fn(c)) for k, fn in (("flat", m_flat), ("t2", m_t2), ("wl", m_wl), ("star", m_star))}
        for t in T["flat"]:
            m = (P.t == t).values; nh = m & ~P.has.values; est = t in seen_prev(c)
            rows.append(dict(Y=Y, t=t, reg=REG[t], est=bool(est), kept=int((m & P.ret.values).sum()), n_inc=int((m & P.has.values & ~P.ret.values).sum()),
                             n_t2=int((nh & has).sum()), n_nohist=int(nh.sum()), prev=float(rp[s.tidx[t]] - rm[REG[t]]) if est else None,
                             lost_top2=dep[t]["lost_top2"], lost_best=bool(dep[t]["lost_best"]), stars=dep[t]["stars"],
                             star05=float(sum(max(z - 0.05, 0) for p, z in dep[t]["zs"].items() if p in dep[t]["dep"])),
                             star08=float(sum(max(z - 0.08, 0) for p, z in dep[t]["zs"].items() if p in dep[t]["dep"])),
                             star00=float(sum(max(z, 0) for p, z in dep[t]["zs"].items() if p in dep[t]["dep"])),
                             star10=float(sum(max(z - 0.10, 0) for p, z in dep[t]["zs"].items() if p in dep[t]["dep"])),
                             rookies=[str(u).split("/")[-1] for u in P.pu[nh & has]],
                             act=T["flat"][t]["act"], finish=T["flat"][t]["finish"], of=T["flat"][t]["of"],
                             p_flat=T["flat"][t]["pred"], p_t2=T["t2"][t]["pred"], p_wl=T["wl"][t]["pred"], p_star=T["star"][t]["pred"]))
    D = pd.DataFrame(rows); D["fe"] = D.Y.astype(str) + D.reg

    def summ(d):
        if len(d) == 0: return None
        return dict(n=int(len(d)), act=ci90(d.act), above_avg=int((d.act > 0).sum()), top_third=int((d.finish <= np.ceil(d.of / 3)).sum()),
                    bottom_third=int((d.finish > d.of - np.floor(d.of / 3)).sum()),
                    p_flat=float(d.p_flat.mean()), p_wl=float(d.p_wl.mean()), p_star=float(d.p_star.mean()),
                    miss_flat=ci90(d.act - d.p_flat), miss_wl=ci90(d.act - d.p_wl), miss_star=ci90(d.act - d.p_star), sd=float(d.act.std()))
    E = D[D.est & (D.reg != "CN")]
    R["by_rookies"] = [dict(k=k, **summ(E[E.n_t2 == k])) for k in sorted(E.n_t2.unique()) if len(E[E.n_t2 == k])]
    groups = {
        "rook3": ("Established teams that opened with 3 or more T2 rookies", E[E.n_t2 >= 3]),
        "rook3_kept1": ("... and kept at most one player from last season", E[(E.n_t2 >= 3) & (E.kept <= 1)]),
        "rook2_lostbest": ("Lost their best producer AND opened with 2+ T2 rookies", E[(E.n_t2 >= 2) & E.lost_best]),
        "lostbest": ("Lost their best producer (any replacements)", E[E.lost_best]),
        "lost_both": ("Lost both of their top two producers", E[E.lost_top2 == 2]),
        "good_lost_star": ("Above-average team that lost a star (individual value above 0.05)", E[(E.prev > 0) & (E.star05 > 0)]),
        "kept45": ("Kept four or five players (for comparison)", E[E.kept >= 4]),
    }
    R["groups"] = {k: dict(label=lab, **(summ(d) or {"n": 0})) for k, (lab, d) in groups.items()}
    cols = ["Y", "t", "kept", "n_t2", "prev", "p_flat", "p_wl", "p_star", "act", "finish", "of", "rookies", "stars", "lost_best"]
    R["rook3_rows"] = E[E.n_t2 >= 3].sort_values("act")[cols].to_dict("records")
    R["star_rows"] = E[E.star05 > 0].sort_values("star05", ascending=False).head(16)[cols + ["star05"]].to_dict("records")

    # 3. star loss -------------------------------------------------------------
    def coef(d, xcol, ycol):
        x = (d[xcol] - d.groupby("fe")[xcol].transform("mean")).values; y = (d[ycol] - d.groupby("fe")[ycol].transform("mean")).values
        if x @ x < 1e-12: return None
        r = RNG(0); bs = []
        for _ in range(3000):
            i = r.integers(0, len(x), len(x))
            if x[i] @ x[i] > 1e-12: bs.append((x[i] @ y[i]) / (x[i] @ x[i]))
        return [float((x @ y) / (x @ x)), float(np.percentile(bs, 5)), float(np.percentile(bs, 95)), float(np.mean(np.array(bs) >= 0))]
    D["miss_wl"] = D.act - D.p_wl; D["miss_flat"] = D.act - D.p_flat
    st = []
    for bar, col in ((0.0, "star00"), (0.05, "star05"), (0.08, "star08"), (0.10, "star10")):
        c0 = coef(D, col, "miss_wl")
        st.append(dict(bar=bar, teams=int((D[col] > 0).sum()), coef=c0,
                       by_season={int(Y): (coef(D[D.Y == Y], col, "miss_wl") or [None])[0] for Y in YEARS}))
    R["star_reg"] = st
    base = d0["wl"]; grid = []
    for bar, w in ((0.05, 10.0), (0.05, 20.0), (0.05, 30.0), (0.08, 20.0), (0.08, 30.0)):
        e = day0(lambda c, bar=bar, w=w: m_star(c, bar, w))
        ll, kick = walk_all(lambda c, bar=bar, w=w: prior(c, extra=t2_extra(c) + star_extra(c, bar, w)), who_left)
        grid.append(dict(bar=bar, w=w, d_ll=[x * 1000 for x in ci90(e["ll"] - base["ll"])], d_se=ci90(e["se"] - base["se"]), acc=e["acc"], corr=e["corr"],
                         wf=[x * 1000 for x in ci90(ll - wf["wl"][0])], wf_kick=[x * 1000 for x in ci90((ll - wf["wl"][0])[kick])],
                         wf_later=[x * 1000 for x in ci90((ll - wf["wl"][0])[~kick])]))
    R["star_grid"] = grid
    # weight chosen on the other two seasons
    cache = {}
    for w in (0.0, 5.0, 10.0, 20.0, 30.0, 40.0):
        cache[w] = {}
        for Y in YEARS:
            c = CTX[Y]; r = m_star(c, 0.05, w); x, y, _ = truth_pairs(c, r); cache[w][Y] = (series_ll(c, r), (x - y) ** 2)
    ll = []; se = []; pick = {}
    for Y in YEARS:
        tr = [yy for yy in YEARS if yy != Y]; best = min(cache, key=lambda w: np.mean(np.concatenate([cache[w][yy][1] for yy in tr])))
        pick[int(Y)] = best; ll += list(cache[best][Y][0]); se += list(cache[best][Y][1])
    b0 = np.concatenate([cache[0.0][Y][0] for Y in YEARS]); s0 = np.concatenate([cache[0.0][Y][1] for Y in YEARS])
    R["star_heldout"] = dict(pick=pick, d_ll=[x * 1000 for x in ci90(np.array(ll) - b0)], d_se=ci90(np.array(se) - s0))

    # 4. T2 rookies ------------------------------------------------------------
    NH = []
    for Y in YEARS:
        c = CTX[Y]; P = players(c); has, zs, rnd, rr = t2cols(c)
        for i in np.where(~P.has.values)[0]:
            NH.append(dict(Y=Y, t=P.t.iloc[i], est=bool(P.est.iloc[i]), cn=P.reg.iloc[i] == "CN", t2=bool(has[i]), zs=float(zs[i])))
    NHd = pd.DataFrame(NH)
    cen = {True: float(NHd[NHd.t2 & NHd.est].zs.mean()), False: float(NHd[NHd.t2 & ~NHd.est].zs.mean())}
    agg = NHd[NHd.t2].assign(zc=lambda d: d.zs - d.est.map(cen)).groupby(["Y", "t"]).zc.sum()
    D["S_within"] = [float(agg.get((y, t), 0.0)) for y, t in zip(D.Y, D.t)]
    D["n_t2_est"] = np.where(D.est, D.n_t2, 0); D["n_t2_new"] = np.where(D.est, 0, D.n_t2)
    D["n_not2"] = D.n_nohist - D.n_t2

    def multi(cols, ycol="miss_flat"):
        X = D[cols].astype(float).copy()
        for cn in cols: X[cn] = X[cn] - D.groupby("fe")[cn].transform("mean")
        y = (D[ycol] - D.groupby("fe")[ycol].transform("mean")).values; Xm = X.values
        b = np.linalg.lstsq(Xm, y, rcond=None)[0]; r = RNG(0)
        bs = np.array([np.linalg.lstsq(Xm[ix], y[ix], rcond=None)[0] for ix in (r.integers(0, len(y), len(y)) for _ in range(3000))])
        lo, hi = np.percentile(bs, [5, 95], axis=0)
        return {c_: [float(v), float(a), float(bb)] for c_, v, a, bb in zip(cols, b, lo, hi)}
    R["t2"] = dict(no_history=int(len(NHd)), with_line=int(NHd.t2.sum()), cn_no_history=int(NHd.cn.sum()), cn_with_line=int((NHd.cn & NHd.t2).sum()),
                   centre_est=cen[True], centre_new=cen[False],
                   reg=multi(["S_within", "n_t2_est", "n_t2_new", "n_not2"]),
                   reg_controls=multi(["n_t2_est", "p_flat", "n_inc"]),
                   level_est=BP.T2_LEVEL_ESTABLISHED, level_new=BP.T2_LEVEL_NEW, kz=BP.K_Z)

    # 5. who left: preseason-only ----------------------------------------------
    mrows = []
    for Y in YEARS:
        c = CTX[Y]; r0 = m_t2(c); r1 = m_wl(c)
        for i, g in enumerate(s.games):
            d = g["date_s"]
            if not (c.T0 <= d <= HALF_END[Y]): continue
            a, b = g["winner"], g["loser"]
            if a not in c.roster or b not in c.roster or a not in s.tidx or b not in s.tidx or REG.get(a) != REG.get(b): continue
            mrows.append((g["match_id"], (s.rd_t[i] - (r0[s.tidx[a]] - r0[s.tidx[b]])) ** 2, (s.rd_t[i] - (r1[s.tidx[a]] - r1[s.tidx[b]])) ** 2))
    M = pd.DataFrame(mrows, columns=["mid", "e0", "e1"]); dd = (M.e1 - M.e0).values; mids = M.mid.values; um = np.unique(mids)
    idx = {m: np.where(mids == m)[0] for m in um}; r = RNG(0); bs = [dd[np.concatenate([idx[m] for m in r.choice(um, len(um))])].mean() for _ in range(2000)]
    mv = D.assign(move=D.p_wl - D.p_t2); big = mv[mv.move.abs() >= 0.2]
    R["who_left"] = dict(maps=int(len(M)), sq_before=float(M.e0.mean()), sq_after=float(M.e1.mean()),
                         d_sq=[float(dd.mean()), float(np.percentile(bs, 5)), float(np.percentile(bs, 95))], share_better=float(np.mean(np.array(bs) < 0)),
                         moved=int(len(big)), moved_right=int(((big.act - big.p_wl).abs() < (big.act - big.p_t2).abs()).sum()))

    # 6. who left: every sustained roster change 2023-26 (mechanism check) ------
    grid_d = sorted(s.daily_before); mg = defaultdict(list)
    for i, g in enumerate(s.games): mg[g["match_id"]].append(i)
    a = ALLM[ALLM.MatchID.isin(mid_date) & ALLM.r.notna()].copy(); a["date"] = a.MatchID.map(mid_date)
    a["tm"] = a.groupby(["MatchID", "MapNum", "Org"]).r.transform("mean"); a["z"] = a.r - a.tm
    PZ = {pu: (d.date.values.astype(str), np.concatenate([[0.0], np.cumsum(d.z.values)])) for pu, d in a.sort_values("date").groupby("ProfileURL")}

    def zs_at(pu, date):
        v = PZ.get(pu)
        if v is None: return 0.0
        lo = (datetime.strptime(date, "%Y-%m-%d") - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
        i0 = bisect.bisect_left(v[0], lo); i1 = bisect.bisect_left(v[0], date); n = i1 - i0
        return 0.0 if n < 3 else (v[1][i1] - v[1][i0]) / n * n / (n + 10.0)
    seq = defaultdict(list)
    for mid in sorted(mg, key=lambda m: (mid_date[m], m)):
        g = s.games[mg[mid][0]]
        for org in (g["winner"], g["loser"]):
            five = ROS.get((mid, org))
            if five is not None: seq[org].append((mid_date[mid], mid, five))
    ser_of = {x["match_id"]: x for x in s.series}; cache2 = {}; T = []

    def morning(date): return s.daily_before[grid_d[max(bisect.bisect_right(grid_d, date) - 1, 0)]]
    for org, L in seq.items():
        if org not in REG or org not in s.tidx: continue
        for j in range(2, len(L) - 1):
            old, new = L[j - 1][2], L[j][2]
            if old == new or len(old) != 5 or len(new) != 5 or L[j - 2][2] != old or L[j + 1][2] != new: continue
            d_old, d_new = L[j - 1][0], L[j][0]
            if d_old not in cache2:
                n_inc = s._n_hist(int(np.datetime64(d_old, "D").astype(int)), inclusive=True)
                cache2[d_old] = s.solve_x(n_inc, int(d_old[:4]), morning(d_old))
            r_pre = cache2[d_old][s.tidx[org]] + OFFS[REG[org]]; stay = sum(zs_at(p, d_new) for p in (old & new))
            for jj in range(j, min(j + 8, len(L))):
                if L[jj][2] != new: break
                x = ser_of.get(L[jj][1])
                if not x: continue
                opp = x["loser"] if x["winner"] == org else x["winner"]
                if opp not in REG or opp not in s.tidx: continue
                vec = morning(L[jj][0]); T.append((org, f"{org}|{d_new}", d_old[:4] != d_new[:4], r_pre - (vec[s.tidx[opp]] + OFFS[REG[opp]]), stay, x["winner"] == org, x["fmt"]))
    T = pd.DataFrame(T, columns=["org", "ev", "newyear", "d0", "stay", "won", "fmt"])

    def sll(d, won, fmt):
        p = p_series(1 / (1 + math.exp(-BETA * d)), fmt); return -math.log(max(p if won else 1 - p, 1e-9))
    T["a"] = [sll(d, w, f) for d, w, f in zip(T.d0, T.won, T.fmt)]; T["b"] = [sll(d + BP.K_Z * st_, w, f) for d, st_, w, f in zip(T.d0, T.stay, T.won, T.fmt)]

    def clus(Dx):
        d = (Dx.b - Dx.a).values; orgs = Dx.org.values; uo = np.unique(orgs); ix = {o: np.where(orgs == o)[0] for o in uo}; r = RNG(0)
        bs = np.array([d[np.concatenate([ix[o] for o in r.choice(uo, len(uo))])].mean() for _ in range(3000)])
        return dict(n=int(len(Dx)), changes=int(Dx.ev.nunique()), before=float(Dx.a.mean()), after=float(Dx.b.mean()),
                    d=[float(d.mean() * 1000), float(np.percentile(bs, 5) * 1000), float(np.percentile(bs, 95) * 1000)], p=float(np.mean(bs >= 0)))
    f = lambda k, Dx=T: float(np.mean([sll(d + k * st_, w, fm) for d, st_, w, fm in zip(Dx.d0, Dx.stay, Dx.won, Dx.fmt)]))
    kb = minimize_scalar(f, bounds=(-10, 40), method="bounded").x; r = RNG(1); orgs = T.org.values; uo = np.unique(orgs); ix = {o: np.where(orgs == o)[0] for o in uo}; ks = []
    for _ in range(300):
        Tb = T.iloc[np.concatenate([ix[o] for o in r.choice(uo, len(uo))])]
        ks.append(minimize_scalar(lambda k: f(k, Tb), bounds=(-10, 40), method="bounded").x)
    R["mechanism"] = dict(all=clus(T), mid_season=clus(T[~T.newyear]), new_year=clus(T[T.newyear]),
                          weight=[float(kb), float(np.percentile(ks, 5)), float(np.percentile(ks, 95))])

    with open(OUT, "w") as fh:
        json.dump(R, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("wrote", OUT)
    for row in R["ladder"]: print(f"  {row['key']:5s} LL {row['ll']:.4f} fav {row['acc']:.3f} corr {row['corr']}")
    g = R["groups"]["rook3"]; print("  3+ T2 rookies:", g["n"], "actual", [round(x, 2) for x in g["act"]], "above avg", g["above_avg"])


if __name__ == "__main__":
    main()
