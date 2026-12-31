"""Season-chain evaluation library (read-only on the repo's data; writes nothing).

    import sys; sys.path.insert(0, "/Users/benny_es1/PythonTest/testing_lab/chain")
    from chainlib import *

build(**overrides)      -> the season chain 2024..current built in memory with the production code
                           (scrapers/BuildPreseasonRatings.build_chain); overrides set module constants
                           of BuildPreseasonRatings for the duration of the build (e.g. PRIOR_K=36).
frame(chain)            -> one row per scored series: date, year, teams, regions, format, event, stage,
                           rating gap before the match under the chain ("c") and under plain v6 ("p").
ll(gap, fmt, beta)      -> per-series log-loss of the favourite-agnostic series probability.
Probability surface used everywhere: p_map = logistic(beta * (gap + offset[reg_w] - offset[reg_l])),
series by the best-of formula (the site's closed form; the grand-final upper-bracket nudge is left out,
identically for every arm).
"""
import os, sys, io, json, math, contextlib
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scrapers"))
import numpy as np, pandas as pd
import BuildRatingTimeline as BRT
import BuildPreseasonRatings as BP
import MoreTestingMaybeFiles as MTF

REGS = BRT.REGS
SITE_BETA = 0.127243
SITE_XOFF = {"Americas": 2.6611, "EMEA": 2.394, "Pacific": 2.6459, "CN": 0.0}
TODAY = "2026-12-30"


@contextlib.contextmanager
def overrides(**kw):
    old = {k: getattr(BP, k) for k in kw}
    for k, v in kw.items(): setattr(BP, k, v)
    try: yield
    finally:
        for k, v in old.items(): setattr(BP, k, v)


def build(years=None, **kw):
    with overrides(**kw), contextlib.redirect_stdout(io.StringIO()):
        return BP.build_chain(years=years, write=False, quiet=True, today_s=TODAY)


_EV = {e["id"]: e for e in MTF.ALL_EVENTS}
def frame(chain):
    ser = chain.plain.series
    cw, cl, fm = chain.series_arrays("chain"); pw, pl, _ = chain.series_arrays("plain")
    mid_eid = {g["match_id"]: g["event_id"] for g in chain.plain.games}
    D = pd.DataFrame(ser)
    D["year"] = D.date.str[:4].astype(int)
    D["eid"] = D.match_id.map(mid_eid)
    D["intl"] = D.eid.map(lambda e: "International" in ((_EV.get(e) or {}).get("regions") or {}))
    D["cross"] = D.reg_w != D.reg_l
    D["c"] = cw - cl; D["p"] = pw - pl
    return D


def p_series(pm, fm):
    return np.where(np.isin(fm, ("bo5", "bo5_gf")), pm ** 3 * (1 + 3 * (1 - pm) + 6 * (1 - pm) ** 2),
                    np.where(fm == "bo1", pm, pm ** 2 * (3 - 2 * pm)))


def offs(D, xoff):
    return D.reg_w.map(xoff).values - D.reg_l.map(xoff).values


def ll(gap, fmt, beta):
    p = p_series(1 / (1 + np.exp(-beta * np.asarray(gap, float))), np.asarray(fmt))
    return -np.log(np.clip(p, 1e-9, 1))


def fit_beta(gap, fmt):
    from scipy.optimize import minimize_scalar
    return float(minimize_scalar(lambda b: ll(gap, fmt, b).mean(), bounds=(0.03, 0.6), method="bounded").x)


def fit_surface(D, col, mask):
    """beta on all series in mask, then offsets on its cross-region series (the site's two-step fit)."""
    from scipy.optimize import minimize
    d = D[mask & D[col].notna()]
    beta = fit_beta(d[col].values, d.fmt.values)
    x = d[d.cross]
    if len(x) < 20: return beta, {r: 0.0 for r in REGS}
    rw = x.reg_w.map(REGS.index).values; rl = x.reg_l.map(REGS.index).values
    def nll(d3):
        d4 = np.append(d3, 0.0); return ll(x[col].values + d4[rw] - d4[rl], x.fmt.values, beta).mean()
    res = minimize(nll, np.zeros(3), method="Nelder-Mead")
    return beta, dict(zip(REGS, np.append(res.x, 0.0)))


def walk_forward_ll(D, col, min_train=150):
    """Each calendar month priced with beta + offsets fitted on every series before that month
    (the arm's own ratings). Months with fewer than min_train earlier series are left NaN."""
    out = np.full(len(D), np.nan); months = sorted(D.date.str[:7].unique())
    for m in months:
        tr = (D.date.str[:7] < m).values; te = (D.date.str[:7] == m).values & D[col].notna().values
        if tr.sum() < min_train or not te.any(): continue
        beta, xo = fit_surface(D, col, tr)
        d = D[te]; out[te] = ll(d[col].values + offs(d, xo), d.fmt.values, beta)
    return out


def team_boot(D, diff, B=3000, seed=1):
    """90% range for the mean of `diff` resampling TEAM-SEASONS (a series counts by the mean
    multiplicity of its two teams)."""
    rng = np.random.default_rng(seed); ok = ~np.isnan(diff)
    keys = sorted(set(zip(D.year[ok], D.winner[ok])) | set(zip(D.year[ok], D.loser[ok])))
    ix = {k: i for i, k in enumerate(keys)}
    w = np.array([ix[k] for k in zip(D.year[ok], D.winner[ok])]); l = np.array([ix[k] for k in zip(D.year[ok], D.loser[ok])])
    d = diff[ok]; out = []
    for _ in range(B):
        cnt = np.bincount(rng.integers(0, len(keys), len(keys)), minlength=len(keys)).astype(float)
        wt = (cnt[w] + cnt[l]) / 2; out.append((wt * d).sum() / wt.sum())
    return float(np.percentile(out, 5)), float(np.percentile(out, 95)), float(np.mean(np.array(out) < 0))


# ── experiment runner ─────────────────────────────────────────────────────────
import re, pickle, hashlib

def phase(e):
    if re.fullmatch(r"\d{4}_(china_)?kickoff", e): return "1 Kickoff"
    if re.fullmatch(r"\d{4}_masters_(madrid|bangkok|santiago)", e): return "2 first Masters"
    if re.fullmatch(r"\d{4}_(china_)?stage1", e): return "3 Stage 1"
    if re.fullmatch(r"\d{4}_masters_(shanghai|toronto|london)", e): return "4 second Masters"
    if re.fullmatch(r"\d{4}_(china_)?stage2", e): return "5 Stage 2"
    if re.fullmatch(r"\d{4}_champions", e): return "6 Champions"
    return "7 other"

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")

def run(tag=None, years=None, hook=None, **kw):
    """Build the chain under the overrides and return its scored frame (cached on disk by config).
    Columns added: phase, wf (walk-forward log-loss, the arm's own monthly-refit surface),
    fz (log-loss on the frozen site surface), plus the v6 reference columns wf_p / fz_p.
    `hook(chain_doc)` may edit each season's doc in memory before it is solved (solver-side options);
    pass `tag` to name such a variant for the cache."""
    key = json.dumps({"kw": {k: kw[k] for k in sorted(kw)}, "tag": tag, "years": years}, sort_keys=True, default=str)
    os.makedirs(CACHE_DIR, exist_ok=True)
    fn = os.path.join(CACHE_DIR, hashlib.md5(key.encode()).hexdigest()[:16] + ".v2.pkl")
    if os.path.exists(fn):
        o = pickle.load(open(fn, "rb")); o["D"].attrs.update(o["meta"]); return o["D"]
    if hook is None:
        ch = build(years=years, **kw)
    else:
        with overrides(**kw), contextlib.redirect_stdout(io.StringIO()):
            ch = BRT.SeasonChain(docs={}, today_s=TODAY)
            for y in (years or range(BP.FIRST_LAYER_SEASON, MTF.CURRENT_SEASON + 1)):
                doc = BP.build_priors(y, chain=ch, write=False, quiet=True)
                hook(doc)
                doc = BP.finalize(y, chain=ch, doc=doc, write=False, quiet=True)
                ch.add_season(doc)
    D = frame(ch)
    D["phase"] = D.eid.map(phase)
    ok = D.c.notna() & D.p.notna()
    D["wf"] = walk_forward_ll(D, "c"); D["wf_p"] = walk_forward_ll(D, "p")
    D["fz"] = np.where(ok, ll(D.c.fillna(0).values + offs(D, SITE_XOFF), D.fmt.values, SITE_BETA), np.nan)
    D["fz_p"] = np.where(ok, ll(D.p.fillna(0).values + offs(D, SITE_XOFF), D.fmt.values, SITE_BETA), np.nan)
    meta = {"beta": ch.refit_beta("chain")[0], "truth": truth_table(ch),
            "follow_log": {y: list(f.log) for y, f in getattr(ch, "followers", {}).items() if f is not None},
            "pre": {y: {o: t["rating"] for o, t in d["teams"].items()} for y, d in ch.docs.items()}}
    pickle.dump({"D": D, "meta": meta}, open(fn, "wb"))
    D.attrs.update(meta)
    return D


KICK_START = {2024: "2024-02-16", 2025: "2025-01-11", 2026: "2026-01-15"}
HALF_END = {2024: "2024-05-12", 2025: "2025-05-18", 2026: "2026-05-25"}

def truth_table(ch):
    """Per team-season: the chain's preseason rating and the team's first-half strength (a
    season-only Massey solve on the maps from Kickoff to the end of Stage 1 / first Masters),
    both relative to the region's Kickoff teams. Rows: year, org, region, pre_c, truth_c, n_maps."""
    s = ch.plain; rows = []
    for y in sorted(k for k in ch.docs if k in HALF_END):
        idx = [i for i, g in enumerate(s.games) if KICK_START[y] <= g["date_s"] <= HALF_END[y]]
        M = np.zeros((s.n_t, s.n_t)); p = np.zeros(s.n_t); cnt = np.zeros(s.n_t)
        for i in idx:
            a, b, rd = s.wi[i], s.li[i], s.rd_t[i]
            M[a, a] += 1; M[b, b] += 1; M[a, b] -= 1; M[b, a] -= 1; p[a] += rd; p[b] -= rd; cnt[a] += 1; cnt[b] += 1
        M[np.diag_indices(s.n_t)] += 0.5
        tr = np.linalg.solve(M, p); T = ch.docs[y]["teams"]
        for reg in REGS:
            ts = [o for o, t in T.items() if t["region"] == reg and o in s.tidx and cnt[s.tidx[o]] >= 6]
            if len(ts) < 4: continue
            a = np.array([T[o]["rating"] for o in ts]); b = np.array([tr[s.tidx[o]] for o in ts])
            for o, x, z in zip(ts, a - a.mean(), b - b.mean()):
                rows.append(dict(year=y, org=o, region=reg, pre_c=float(x), truth_c=float(z), n_maps=int(cnt[s.tidx[o]])))
    return pd.DataFrame(rows)


def truth_stats(T, base=None, B=3000):
    """slope of first-half strength on the preseason rating (1 = spread is right), correlation,
    mean squared error, and (if base given) the change in squared error with a 90% range."""
    x = T.pre_c.values; y = T.truth_c.values
    out = dict(slope=float((x * y).sum() / (x * x).sum()), corr=float(np.corrcoef(x, y)[0, 1]), mse=float(((x - y) ** 2).mean()), n=len(T))
    if base is not None:
        m = T.merge(base, on=["year", "org"], suffixes=("", "_b"))
        d = (m.pre_c - m.truth_c) ** 2 - (m.pre_c_b - m.truth_c_b) ** 2; rng = np.random.default_rng(0)
        bs = [d.values[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
        out.update(d_mse=float(d.mean()), d_lo=float(np.percentile(bs, 5)), d_hi=float(np.percentile(bs, 95)),
                   by_year=[float(d[m.year == yy].mean()) for yy in sorted(m.year.unique())])
    return out


def summ(D, col="wf", years=(2024, 2025, 2026), mask=None):
    m = D[col].notna() & D.year.isin(years)
    if mask is not None: m &= mask
    return float(D[col][m].mean()), int(m.sum())


def compare(name, D, base, col="wf", mask=None, B=1500):
    """One line: D minus base on `col`, all three seasons and each one, team-resampled range."""
    m = D[col].notna() & base[col].notna() & (D.year >= 2024)
    if mask is not None: m &= mask
    d = D[m]; df = (D[col][m].values - base[col][m].values) * 1000
    lo, hi, pn = team_boot(d, df, B=B)
    per = [df[(d.year == y).values].mean() for y in (2024, 2025, 2026)]
    print(f"{name:44s} {D[col][m].mean():.4f} {df.mean():+6.2f}m [{lo:+5.1f},{hi:+5.1f}] P<0 {pn:.2f} | 2024 {per[0]:+5.1f} 2025 {per[1]:+5.1f} 2026 {per[2]:+5.1f}", flush=True)
    return df.mean(), per


_MP = {}
def add_maps_played(D):
    """mp = maps the less-played of the two teams had played in the season before the match."""
    if not _MP:
        import collections
        g = BRT.V6Solver(list(BRT.load_all_games(include_offseason=False)), preseason=None) if False else None
        with contextlib.redirect_stdout(io.StringIO()):
            games = BRT.load_all_games(include_offseason=False)
        for gm in games: gm["date_s"] = gm["date"].strftime("%Y-%m-%d")
        by_day = collections.defaultdict(list)
        for gm in games: by_day[gm["date_s"]].append(gm)
        tot = collections.defaultdict(int)
        for d_ in sorted(by_day):
            y = d_[:4]
            for gm in by_day[d_]:
                _MP[(gm["match_id"], gm["winner"])] = tot[(y, gm["winner"])]; _MP[(gm["match_id"], gm["loser"])] = tot[(y, gm["loser"])]
            for gm in by_day[d_]:
                tot[(y, gm["winner"])] += 1; tot[(y, gm["loser"])] += 1
    D = D.copy()
    D["mp"] = np.minimum([_MP.get((m, w), 0) for m, w in zip(D.match_id, D.winner)], [_MP.get((m, l), 0) for m, l in zip(D.match_id, D.loser)])
    return D


def bucket_scale(D, mask, B=400):
    """Multiplier on the arm's own full-sample beta that fits the bucket best, with a team-resampled
    90% range, plus the favourite's average stated chance and how often it won."""
    from scipy.optimize import minimize_scalar
    beta, xo = fit_surface(D, "c", (D.year >= 2023).values)
    d = D[mask & (D.year >= 2024) & D.c.notna()]
    if len(d) < 25: return None
    g = d.c.values + offs(d, xo); f = d.fmt.values
    m0 = minimize_scalar(lambda m: ll(g, f, beta * m).mean(), bounds=(0.2, 3.0), method="bounded").x
    rng = np.random.default_rng(0); keys = sorted(set(zip(d.year, d.winner)) | set(zip(d.year, d.loser))); ix = {k: i for i, k in enumerate(keys)}
    w = np.array([ix[k] for k in zip(d.year, d.winner)]); l = np.array([ix[k] for k in zip(d.year, d.loser)]); bs = []
    for _ in range(B):
        c_ = np.bincount(rng.integers(0, len(keys), len(keys)), minlength=len(keys)).astype(float); wt = (c_[w] + c_[l]) / 2
        bs.append(minimize_scalar(lambda m: (wt * ll(g, f, beta * m)).sum() / wt.sum(), bounds=(0.2, 3.0), method="bounded").x)
    p = p_series(1 / (1 + np.exp(-beta * np.abs(g))), f)
    return dict(n=len(d), scale=float(m0), lo=float(np.percentile(bs, 5)), hi=float(np.percentile(bs, 95)), stated=float(p.mean()), won=float((g > 0).mean()), beta=beta)
