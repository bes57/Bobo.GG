"""Preseason lab v2: production-equivalent prior with pluggable per-player terms.
Read-only on the repo. Caches the solver + contexts in ps2_cache.pkl."""
import sys, os, pickle, io, contextlib, warnings, math, bisect
warnings.filterwarnings("ignore")
LAB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LAB)
from solver import *          # Lab, Ctx, build, p_series, BETA, KICK, CHAMPS_END, HALF_END, REG, BRT, MTF, DATA

OFFS = {"Americas": 2.6611, "EMEA": 2.394, "Pacific": 2.6459, "CN": 0.0}
YEARS = (2024, 2025, 2026)

class Lab2(Lab):
    def solve_y(self, n_hist, ref_year, chain, cw, cl, gmult, prior, prior_k, rd_adj=None):
        """Day-0 solve of the live design: overlap-weighted games, prior, no region ridge."""
        n_t = self.n_t
        w_w = np.ones(n_hist); w_l = np.ones(n_hist)
        for org, rows_arr in self.org_rows.items():
            m = int(np.searchsorted(rows_arr, n_hist, side="left"))
            if m == 0: continue
            ago = np.arange(m - 1, -1, -1, dtype=float)
            vals = np.exp(-(self.org_lam[org][:m] * ago))
            rows = rows_arr[:m]; iw = self.org_iswin[org][:m]
            w_w[rows[iw]] = vals[iw]; w_l[rows[~iw]] = vals[~iw]
        base = np.sqrt(w_w * w_l) * np.sqrt(cw[:n_hist] * cl[:n_hist])
        w = base * np.where(self.champ[:n_hist], BRT.CHAMP_MULT, 1.0) * self.po[:n_hist] * gmult[:n_hist]
        wi, li, rdv = self.wi[:n_hist], self.li[:n_hist], self.rd_t[:n_hist]
        if rd_adj is not None: rdv = rdv + rd_adj[:n_hist]
        M = np.zeros((n_t, n_t)); p = np.zeros(n_t)
        np.add.at(M, (wi, wi), w); np.add.at(M, (li, li), w)
        np.add.at(M, (wi, li), -w); np.add.at(M, (li, wi), -w)
        np.add.at(p, wi, w * rdv); np.add.at(p, li, -w * rdv)
        M[np.diag_indices(n_t)] += BRT.RIDGE
        ok = ~np.isnan(prior); k = np.where(ok, prior_k, 0.0)
        M[np.diag_indices(n_t)] += k; p += k * np.where(ok, prior, 0.0)
        M[-1, :] = 1.0; p[-1] = 0.0
        return np.linalg.solve(M, p)

def _build():
    ros, allm = match_rosters()
    with contextlib.redirect_stdout(io.StringIO()):
        g = load_games(True)
        s = Lab2(g); s.walk("2026-12-27")
    ctx = {Y: Ctx(s, Y, ros, allm) for Y in YEARS}
    return s, ctx, ros, allm

S, CTX, ROS, ALLM = _build()
INTL = {e["id"] for e in MTF.ALL_EVENTS if "International" in (e.get("regions") or {})}

def regmeans(c, rp):
    return {reg: float(rp[c.s.region_idx == ri].mean()) for ri, reg in enumerate(BRT.REGS)}

_RP = {}
def rprev(c):
    if c.Y not in _RP: _RP[c.Y] = c.r_prev()
    return _RP[c.Y]

def seen_prev(c):
    """orgs that played a rated game in the previous calendar year (established)."""
    if not hasattr(c, "_seen"):
        c._seen = {g[sd] for g in c.s.games[:c.n0] for sd in ("winner", "loser") if g["date_s"] >= f"{c.Y-1}-01-01"}
    return c._seen

def players(c):
    """One row per (team, roster player) with everything the prior can use."""
    if hasattr(c, "_players"): return c._players
    s = c.s; rp = rprev(c); rm = regmeans(c, rp); rows = []
    for t in c.teams:
        est = t in seen_prev(c)
        for pu in c.roster[t]:
            st = c.pstats.get(pu)
            d = dict(Y=c.Y, t=t, reg=REG[t], pu=pu, est=est, has=False, ret=False, base=0.0, xr=0.0, z=0.0, n=0, zs=0.0, rr=np.nan, frm=None)
            if st and st["n"] >= 3:
                orgs = c.porg[pu]; nn = sum(orgs.values()); b = x = 0.0
                for o, k in orgs.items():
                    if o in s.tidx and o in REG:
                        b += (rp[s.tidx[o]] - rm[REG[o]]) * k
                        x += (rm[REG[o]] + OFFS[REG[o]] - rm[REG[t]] - OFFS[REG[t]]) * k
                mo = max(orgs, key=orgs.get)
                d.update(has=True, ret=orgs.get(t, 0) >= 0.5 * nn, base=b / nn, xr=x / nn, z=st["z"], n=st["n"],
                         zs=st["z"] * st["n"] / (st["n"] + 10.0), rr=st["rr"], frm=mo)
            rows.append(d)
    c._players = pd.DataFrame(rows)
    return c._players

def prior(c, a_team=0.75, kz=8.0, rook=-0.3, rook_new=-0.5, xcred=1.0, extra=None):
    """Production prior. `extra`: Series indexed like players(c) with an added value per player."""
    s = c.s; P = players(c); rm = regmeans(c, rprev(c))
    v = np.where(P.has, a_team * (P.base + xcred * P.xr) / 5.0 + kz * P.zs, np.where(P.est, rook, rook_new))
    if extra is not None: v = v + np.asarray(extra)
    out = np.full(s.n_t, np.nan)
    tot = pd.Series(v).groupby(P.t.values).sum()
    for t in c.teams: out[s.tidx[t]] = rm[REG[t]] + tot[t]
    return out

def rating(c, pr, k=24.0, off_w=1.0, rd_adj=None, cw=None, cl=None):
    return c.s.solve_y(c.n0, c.Y, c.chain, c.cw if cw is None else cw, c.cl if cl is None else cl,
                       np.where(c.off, off_w, 1.0), pr, np.full(c.s.n_t, float(k)), rd_adj=rd_adj)

def series_ll(c, r, beta=BETA):
    s = c.s
    return np.array([-math.log(max(p_series(1/(1+math.exp(-beta*(r[s.tidx[x["winner"]]] - r[s.tidx[x["loser"]]]))), x["fmt"]), 1e-9)) for x in c.kseries])

def truth_pairs(c, r):
    s = c.s; xs = []; ys = []; ts_ = []
    for reg in BRT.REGS:
        ts = [t for t in c.teams if REG[t] == reg and c.truth_n[s.tidx[t]] >= 6]
        if len(ts) < 4: continue
        x = np.array([r[s.tidx[t]] for t in ts]); y = np.array([c.truth[s.tidx[t]] for t in ts])
        xs += list(x - x.mean()); ys += list(y - y.mean()); ts_ += [(c.Y, t) for t in ts]
    return np.array(xs), np.array(ys), ts_

BASE = {}
def report(name, fn, base=False, quiet=False):
    """fn(c) -> rating vector. Prints pooled Kickoff log-loss (site beta), accuracy, truth corr/RMSE and
    the paired difference vs the stored baseline with a 90% bootstrap interval over series."""
    ll = []; xs = []; ys = []; acc = []; per = []
    for Y in YEARS:
        c = CTX[Y]; r = fn(c); l = series_ll(c, r); ll += list(l); per.append(l.mean())
        acc += [r[c.s.tidx[x["winner"]]] > r[c.s.tidx[x["loser"]]] for x in c.kseries]
        x, y, _ = truth_pairs(c, r); xs += list(x); ys += list(y)
    ll = np.array(ll); xs = np.array(xs); ys = np.array(ys); se = (xs - ys) ** 2
    if base: BASE.update(ll=ll, se=se)
    out = dict(ll=ll.mean(), per=per, acc=float(np.mean(acc)), corr=float(np.corrcoef(xs, ys)[0, 1]), rmse=float(np.sqrt(se.mean())))
    if BASE:
        rng = np.random.default_rng(1); d = ll - BASE["ll"]; d2 = se - BASE["se"]
        b1 = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
        b2 = [d2[rng.integers(0, len(d2), len(d2))].mean() for _ in range(1000)]
        out.update(dll=d.mean(), dll_ci=tuple(np.percentile(b1, [5, 95])), dse=d2.mean(), dse_ci=tuple(np.percentile(b2, [5, 95])))
    if not quiet:
        extra = ""
        if "dll" in out:
            extra = (f" | dLL {out['dll']*1000:+5.1f}m [{out['dll_ci'][0]*1000:+4.0f},{out['dll_ci'][1]*1000:+4.0f}]"
                     f" | dSqErr {out['dse']:+.2f} [{out['dse_ci'][0]:+.2f},{out['dse_ci'][1]:+.2f}]")
        print(f"{name:52s} LL {out['ll']:.4f} [{per[0]:.3f} {per[1]:.3f} {per[2]:.3f}] acc {out['acc']:.3f} corr {out['corr']:.3f} rmse {out['rmse']:.2f}{extra}")
    return out

