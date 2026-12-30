"""Lab solver (a V6Solver with explicit per-game weights) and the season-opener context:
roster, roster overlap of every earlier game, first-half \"truth\", and each player's trailing value."""
import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path: sys.path.insert(0, _HERE)
from pslab import *
import io, contextlib

BETA = 0.127243
RR = BRT.REGION_PRIOR_RIDGE; RIDGE = BRT.RIDGE

class Lab(BRT.V6Solver):
    def solve_x(self, n_hist, ref_year, chain, cw=None, cl=None, gmult=None,
                prior=None, prior_k=None, region_ridge=RR, use_cont=True):
        n_t = self.n_t
        w_w = np.ones(n_hist); w_l = np.ones(n_hist)
        for org, rows_arr in self.org_rows.items():
            m = int(np.searchsorted(rows_arr, n_hist, side="left"))
            if m == 0: continue
            ago = np.arange(m - 1, -1, -1, dtype=float)
            vals = np.exp(-(self.org_lam[org][:m] * ago))
            rows = rows_arr[:m]; iw = self.org_iswin[org][:m]
            w_w[rows[iw]] = vals[iw]; w_l[rows[~iw]] = vals[~iw]
        base = np.sqrt(w_w * w_l)
        if cw is not None:
            base = base * np.sqrt(cw[:n_hist] * cl[:n_hist])
        elif use_cont and ref_year in self.cw_by_ref:
            base = base * np.sqrt(self.cw_by_ref[ref_year][:n_hist] * self.cl_by_ref[ref_year][:n_hist])
        mult = np.where(self.champ[:n_hist], BRT.CHAMP_MULT, 1.0) * self.po[:n_hist]
        w = base * mult
        if gmult is not None: w = w * gmult[:n_hist]
        wi, li, rdv = self.wi[:n_hist], self.li[:n_hist], self.rd_t[:n_hist]
        M = np.zeros((n_t, n_t)); p = np.zeros(n_t)
        np.add.at(M, (wi, wi), w); np.add.at(M, (li, li), w)
        np.add.at(M, (wi, li), -w); np.add.at(M, (li, wi), -w)
        np.add.at(p, wi, w * rdv); np.add.at(p, li, -w * rdv)
        M[np.diag_indices(n_t)] += RIDGE
        pr = np.zeros(n_t)
        if chain is not None:
            for ri_ in range(4):
                m_reg = self.region_idx == ri_
                if m_reg.sum() >= 4: pr[m_reg] = chain[m_reg].mean()
        M[np.diag_indices(n_t)] += region_ridge
        p += region_ridge * pr
        if prior is not None:
            ok = ~np.isnan(prior)
            k = np.where(ok, prior_k, 0.0)
            M[np.diag_indices(n_t)] += k
            p += k * np.where(ok, prior, 0.0)
        M[-1, :] = 1.0; p[-1] = 0.0
        return np.linalg.solve(M, p)

def build(with_rbhg):
    with contextlib.redirect_stdout(io.StringIO()):
        g = load_games(with_rbhg)
        s = Lab(g); s.walk("2026-12-27")
    return s

def p_series(pm, fmt):
    if fmt in ("bo5", "bo5_gf"): return pm**3*(1+3*(1-pm)+6*(1-pm)**2)
    if fmt == "bo1": return pm
    return pm**2*(3-2*pm)

class Ctx:
    """Everything needed at boundary Y for solver s."""
    def __init__(self, s, Y, ros, allm):
        self.s, self.Y = s, Y
        kick_start, kick_eids = KICK[Y]
        grid = sorted(s.daily_before)
        self.T0 = next(d for d in grid if d >= kick_start)
        prev = [d for d in grid if d < self.T0]
        self.chain = s.daily_before[prev[-1]]
        self.dnum0 = int(np.datetime64(self.T0, "D").astype(int))
        self.n0 = s._n_hist(self.dnum0, inclusive=False)
        mid_eid = {g["match_id"]: g["event_id"] for g in s.games}
        self.kseries = [r for r in s.series if mid_eid.get(r["match_id"]) in kick_eids]
        # season-start roster: top-5 by rounds in the kickoff event csv
        self.roster = {}
        for eid in kick_eids:
            df = pd.read_csv(os.path.join(DATA, f"{eid}.csv"))
            df["Rnd"] = pd.to_numeric(df["Rnd"], errors="coerce").fillna(0)
            for org, grp in df.groupby("Org"):
                self.roster[org] = frozenset(grp.sort_values("Rnd", ascending=False)["ProfileURL"].head(5))
        self.teams = sorted(t for t in self.roster if t in s.tidx and t in REG)
        # per-game overlap continuity vs season-start roster
        n = len(s.games)
        self.cw = np.ones(n); self.cl = np.ones(n); self.off = np.zeros(n, bool)
        ce = CHAMPS_END[Y]
        for i, g in enumerate(s.games[:self.n0]):
            for side, arr in (("winner", self.cw), ("loser", self.cl)):
                org = g[side]; cur = self.roster.get(org)
                if cur is None: arr[i] = s.cw_by_ref[Y][i] if side == "winner" else s.cl_by_ref[Y][i]; continue
                old = ros.get((g["match_id"], org))
                arr[i] = min(len(old & cur) / 5.0, 1.0) if old else 0.0
            self.off[i] = g["date_s"] > ce
        # truth: Y-only Massey, T0..HALF_END
        he = HALF_END[Y]
        idx = [i for i, g in enumerate(s.games) if self.T0 <= g["date_s"] <= he]
        M = np.zeros((s.n_t, s.n_t)); p = np.zeros(s.n_t)
        cnt = np.zeros(s.n_t)
        for i in idx:
            a, b, rd = s.wi[i], s.li[i], s.rd_t[i]
            M[a, a] += 1; M[b, b] += 1; M[a, b] -= 1; M[b, a] -= 1; p[a] += rd; p[b] -= rd
            cnt[a] += 1; cnt[b] += 1
        M[np.diag_indices(s.n_t)] += 0.5
        self.truth = np.linalg.solve(M, p); self.truth_n = cnt
        self._player_values(allm)

    def _player_values(self, allm):
        s = self.s
        mdate = {g["match_id"]: g["date_s"] for g in s.games}
        a = allm[allm.MatchID.isin(mdate)].copy()
        a["date"] = a.MatchID.map(mdate)
        lo = (datetime.strptime(self.T0, "%Y-%m-%d") - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
        a = a[(a.date < self.T0) & (a.date >= lo) & a.r.notna()]
        a["tm"] = a.groupby(["MatchID", "MapNum", "Org"])["r"].transform("mean")
        a["z"] = a.r - a.tm
        self.pstats = a.groupby("ProfileURL").agg(z=("z", "mean"), n=("z", "size"), rr=("r", "mean")).to_dict("index")
        # player's org mix in window
        self.porg = defaultdict(lambda: defaultdict(int))
        for (pu, org), nn in a.groupby(["ProfileURL", "Org"]).size().items():
            self.porg[pu][org] = nn
        # old-roster share weights per (match, org) for quality-weighted continuity
        self.season_z = self.pstats

    def r_prev(self):
        return self.s.solve_x(self.n0, self.Y - 1, self.chain)

    def mu(self, rprev, kappa, rookie_delta, n0=10.0):
        """player-sum prior per team. rookie = region mean/5 - rookie_delta/5."""
        s = self.s
        regmean = {}
        for ri, reg in enumerate(BRT.REGS):
            m = s.region_idx == ri
            regmean[reg] = float(self.chain[m].mean())
        out = np.full(s.n_t, np.nan); info = {}
        for t in self.teams:
            tot = 0.0; nrook = 0
            for pu in self.roster[t]:
                st = self.pstats.get(pu)
                if not st or st["n"] < 3:
                    tot += (regmean[REG[t]] - rookie_delta) / 5.0; nrook += 1; continue
                orgs = self.porg[pu]; nn = sum(orgs.values())
                base = sum(rprev[s.tidx[o]] * c for o, c in orgs.items() if o in s.tidx) / nn
                rel = st["n"] / (st["n"] + n0)
                tot += base / 5.0 + kappa * st["z"] * rel
            out[s.tidx[t]] = tot; info[t] = nrook
        return out, info

    def evaluate(self, r, beta=BETA):
        s = self.s
        ll = []; 
        d = np.array([r[s.tidx[x["winner"]]] - r[s.tidx[x["loser"]]] for x in self.kseries])
        fm = [x["fmt"] for x in self.kseries]
        def LL(b):
            return float(np.mean([-math.log(max(p_series(1/(1+math.exp(-b*dd)), f), 1e-9)) for dd, f in zip(d, fm)]))
        from scipy.optimize import minimize_scalar
        bb = minimize_scalar(LL, bounds=(0.01, 0.6), method="bounded")
        acc = float(np.mean(d > 0))
        # region-centered corr / rmse vs truth
        xs, ys = [], []
        for reg in BRT.REGS:
            ts = [t for t in self.teams if REG[t] == reg and self.truth_n[s.tidx[t]] >= 6]
            if len(ts) < 4: continue
            x = np.array([r[s.tidx[t]] for t in ts]); y = np.array([self.truth[s.tidx[t]] for t in ts])
            xs += list(x - x.mean()); ys += list(y - y.mean())
        xs, ys = np.array(xs), np.array(ys)
        flat = xs.std() < 1e-9
        return dict(ll=LL(beta), ll_best=float(bb.fun), b_best=float(bb.x), acc=acc, n=len(d),
                    corr=float('nan') if flat else float(np.corrcoef(xs, ys)[0, 1]), rmse=float(np.sqrt(np.mean((xs - ys)**2))),
                    xs=xs, ys=ys, d=d, fm=fm)

