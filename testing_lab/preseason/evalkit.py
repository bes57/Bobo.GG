"""Shared scoring kit for preseason-model experiments. Read-only on the repo.

    import sys; sys.path.insert(0, "/Users/benny_es1/PythonTest/testing_lab/preseason")
    from evalkit import *

Everything from harness.py / run_lab.py is re-exported (S as `s`, CTX, YEARS, ROS, ALLM,
players, prior, rating, series_ll, truth_pairs, t2_extra, star_extra, who_left, departures,
walk, BP, BRT, MTF, REG, np, pd ...). On top of that:

    live_prior(c)            -> (prior vector, rd_adj) of the LIVE model for context c = CTX[Y]
    live(c)                  -> the live day-0 rating vector
    solve(c, pr, adj, ...)   -> day-0 rating for any prior vector / carried-result shift
    score(name, fn=..., prior_fn=..., wf=False)
                             -> standard scorecard vs live (prints one line, returns a dict)
    loyo(cands)              -> choose among candidates on two seasons, score on the third
    team_table(fn=live)      -> one row per team-season with model, truth and residual
    ci90(v)                  -> mean and 90% bootstrap range

Sample: the season openers of 2024, 2025, 2026 (140 team-seasons, 284 Kickoff series,
938 first-half series). Lower log-loss is better; differences are quoted in millinats
(thousandths) against the live model. Region levels do not matter for any metric here
(Kickoff is within-region and "truth" is region-centred).
"""
import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path: sys.path.insert(0, _HERE)
_src = open(os.path.join(_HERE, "run_lab.py")).read()
_g = {"__file__": os.path.join(_HERE, "run_lab.py"), "__name__": "lab"}
exec(compile(_src[:_src.index("def main():")], "run_lab_head", "exec"), _g)
globals().update({k: v for k, v in _g.items() if not k.startswith("__")})


def live_prior(c):
    return prior(c, extra=t2_extra(c) + star_extra(c, BP.STAR_LOSS_BAR, 20.0)), who_left(c)


def solve(c, pr, adj=None, k=24.0, off_w=1.0, cw=None, cl=None):
    return rating(c, pr, k=k, off_w=off_w, rd_adj=adj, cw=cw, cl=cl)


def live(c):
    pr, adj = live_prior(c)
    return solve(c, pr, adj)


def ci90(v, B=3000, seed=0):
    v = np.asarray(v, float); r = np.random.default_rng(seed)
    bs = [v[r.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return float(v.mean()), float(np.percentile(bs, 5)), float(np.percentile(bs, 95))


def _day0(fn):
    ll = {}; se = {}; hit = []; xs = []; ys = []
    for Y in YEARS:
        c = CTX[Y]; r = fn(c); ll[Y] = series_ll(c, r)
        hit += [bool(r[s.tidx[x["winner"]]] > r[s.tidx[x["loser"]]]) for x in c.kseries]
        x, y, _ = truth_pairs(c, r); se[Y] = (x - y) ** 2; xs += list(x); ys += list(y)
    return dict(ll=ll, se=se, acc=float(np.mean(hit)), corr=float(np.corrcoef(xs, ys)[0, 1]))


def _wf(prior_fn):
    out = {}
    for Y in YEARS:
        c = CTX[Y]; pr, adj = prior_fn(c); o = walk(c, pr, adj); out[Y] = np.array([a for a, _ in o])
    return out


_LIVE = {}
def _live_cache(wf=False):
    if "d0" not in _LIVE: _LIVE["d0"] = _day0(live)
    if wf and "wf" not in _LIVE: _LIVE["wf"] = _wf(live_prior)
    return _LIVE


def score(name, fn=None, prior_fn=None, wf=False, k=24.0, quiet=False):
    """Scorecard against the live model.

    fn(c) -> rating vector, OR prior_fn(c) -> (prior vector, rd_adj or None), in which case the
    rating is the live day-0 solve of that prior (prior strength k). wf=True also scores the 938
    first-half series walk-forward (needs prior_fn; prior fades with half-life 12 maps).
    Returned dict: kick (pooled Kickoff log-loss), d_kick = (mean, lo, hi) in millinats vs live,
    by_season (millinats, 2024/2025/2026), all3 (better in all three seasons), acc, corr,
    d_sq = (mean, lo, hi) change in squared error vs first-half strength, and d_wf / wf_by_season."""
    if fn is None:
        fn = lambda c: solve(c, *prior_fn(c), k=k)
    L = _live_cache(wf and prior_fn is not None); e = _day0(fn); b = L["d0"]
    d = np.concatenate([e["ll"][Y] - b["ll"][Y] for Y in YEARS]) * 1000
    d2 = np.concatenate([e["se"][Y] - b["se"][Y] for Y in YEARS])
    per = [float((e["ll"][Y] - b["ll"][Y]).mean() * 1000) for Y in YEARS]
    out = dict(name=name, kick=float(np.concatenate([e["ll"][Y] for Y in YEARS]).mean()), d_kick=ci90(d), by_season=per,
               all3=all(p < 0 for p in per), acc=e["acc"], corr=e["corr"], d_sq=ci90(d2),
               sq_by_season=[float((e["se"][Y] - b["se"][Y]).mean()) for Y in YEARS], _ll=e["ll"], _se=e["se"])
    line = (f"{name:46s} Kickoff {out['kick']:.4f} d {out['d_kick'][0]:+5.1f}m [{out['d_kick'][1]:+4.1f},{out['d_kick'][2]:+4.1f}]"
            f" seasons {per[0]:+5.1f} {per[1]:+5.1f} {per[2]:+5.1f} | fav {out['acc']:.3f} corr {out['corr']:.3f}"
            f" | sq.err {out['d_sq'][0]:+.2f} [{out['d_sq'][1]:+.2f},{out['d_sq'][2]:+.2f}]")
    if wf and prior_fn is not None:
        w = _wf(prior_fn); dw = np.concatenate([w[Y] - L["wf"][Y] for Y in YEARS]) * 1000
        out["d_wf"] = ci90(dw); out["wf_by_season"] = [float((w[Y] - L["wf"][Y]).mean() * 1000) for Y in YEARS]
        line += f" | first-half {out['d_wf'][0]:+5.1f}m [{out['d_wf'][1]:+4.1f},{out['d_wf'][2]:+4.1f}]"
    if not quiet: print(line, flush=True)
    return out


def loyo(cands, quiet=False):
    """cands: {label: fn(c) -> rating vector}. For each season, pick the label with the lowest
    Kickoff log-loss on the OTHER two seasons and score it on the held-out one against live.
    This is the honest estimate of what tuning buys: an in-sample best that does not survive
    here is noise. Returns picks and the pooled held-out difference (millinats) with 90% range."""
    L = _live_cache(); E = {k: _day0(fn) for k, fn in cands.items()}; tot = []; picks = {}
    for Y in YEARS:
        tr = {k: np.concatenate([e["ll"][y] for y in YEARS if y != Y]).mean() for k, e in E.items()}
        k = min(tr, key=tr.get); picks[Y] = k; tot.append((E[k]["ll"][Y] - L["d0"]["ll"][Y]) * 1000)
    d = ci90(np.concatenate(tot)); per = [float(t.mean()) for t in tot]
    if not quiet: print(f"held-out picks {picks} -> {d[0]:+.1f}m [{d[1]:+.1f},{d[2]:+.1f}] by season {[round(p, 1) for p in per]}", flush=True)
    return dict(picks=picks, d=d, by_season=per)


def team_table(fn=None):
    """One row per team-season (teams with >= 6 first-half maps in a region of >= 4 such teams):
    Y, t, reg, est (played a rated game the year before), kept (returning players), n_hist
    (players with a VCT record), n_t2 (no-record players with a Challengers line), zsum (sum of
    shrunk individual numbers), last_c / model_c / truth_c (last season's closing rating, the
    model, and first-half strength, each relative to the region's teams), resid = truth_c - model_c."""
    fn = fn or live; rows = []
    for Y in YEARS:
        c = CTX[Y]; r = fn(c); rp = rprev(c); P = players(c); has, _, _, _ = t2cols(c)
        kept = P.groupby("t").ret.sum(); nh = P.groupby("t").has.sum(); zs = P.groupby("t").zs.sum()
        nt2 = pd.Series(has & ~P.has.values).groupby(P.t.values).sum()
        for reg in BRT.REGS:
            ts = [t for t in c.teams if REG[t] == reg and c.truth_n[s.tidx[t]] >= 6]
            if len(ts) < 4: continue
            ii = [s.tidx[t] for t in ts]; ce = lambda v: v[ii] - v[ii].mean()
            L_, M_, T_ = ce(rp), ce(r), ce(c.truth)
            for j, t in enumerate(ts):
                rows.append(dict(Y=Y, t=t, reg=reg, est=t in seen_prev(c), kept=int(kept[t]), n_hist=int(nh[t]), n_t2=int(nt2.get(t, 0)),
                                 zsum=float(zs[t]), last_c=float(L_[j]), model_c=float(M_[j]), truth_c=float(T_[j]), resid=float(T_[j] - M_[j])))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    o = score("live model", fn=live, prior_fn=None)
    o = score("live model via prior_fn (walk-forward too)", prior_fn=live_prior, wf=True)
    print(team_table().describe().round(2).to_string())
