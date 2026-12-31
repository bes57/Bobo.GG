"""Render /testing/report/preseason_lab from testing_lab/out/preseason_lab.json
(written by testing_lab/preseason/run_lab.py) plus the live 2027 preseason file.

    python3 testing_lab/preseason/run_lab.py && python3 testing_lab/gen_preseason_report.py
"""
import os, sys, json, io, contextlib
from html import escape as esc
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scrapers"))
OUT = os.path.join(HERE, "out", "reports", "preseason_lab.html")
R = json.load(open(os.path.join(HERE, "out", "preseason_lab.json")))


def f(x, nd=2, plus=True):
    if x is None: return "—"
    if abs(x) < 0.5 * 10 ** (-nd): x = 0.0
    s = f"{x:+.{nd}f}" if plus else f"{x:.{nd}f}"
    return s.replace("-", "&minus;")


def rng(v, nd=2, unit=""):
    return f"{f(v[0], nd)}{unit} <span class='dim'>[{f(v[1], nd)}, {f(v[2], nd)}]</span>"


def cls(v):
    """good / bad / neutral from a [mean, lo, hi] where negative = better."""
    return "good" if v[2] < 0 else ("bad" if v[1] > 0 else "dim")


STAR_W = 20.0     # the star-charge weight shown on this page (what was tried locally)

# ── the 2027 board under each switch (production solver, nothing written) ─────
def season_2027():
    import BuildRatingTimeline as BRT
    year = 2027
    doc = json.load(open(os.path.join(ROOT, "data", f"preseason_{year}.json"))); T = doc["teams"]
    with contextlib.redirect_stdout(io.StringIO()):
        s = BRT.V6Solver(BRT.load_all_games(include_offseason=True), preseason=BRT.load_preseason(year))
        pday = doc["preseason_day"]; s.walk(pday)
    n = s._n_hist(int(np.datetime64(pday, "D").astype(int)), inclusive=True)
    chain = s.daily_before[max(d for d in s.daily_before if d < pday)]
    keep = s.pre_prior.copy()
    for o, t in T.items():                       # take out whatever charge the file carries
        if t.get("star_loss") and o in s.tidx: s.pre_prior[s.tidx[o]] -= t["star_loss"]["value"]
    nostar = s.solve(n, year, chain)
    base = s.pre_prior.copy()
    for o, t in T.items():                       # the charge as tested: weight 20 at the file's bar
        if t.get("star_loss") and o in s.tidx: s.pre_prior[s.tidx[o]] -= STAR_W * t["star_loss"].get("excess", 0.0)
    full = s.solve(n, year, chain)
    s.pre_prior[:] = base
    adj = s.pre_adj.copy(); s.pre_adj[:] = 0.0
    t2only = s.solve(n, year, chain)
    s.pre_adj[:] = adj; s.pre_prior[:] = keep
    out = {}
    for key, r in (("t2", t2only), ("wl", nostar), ("star", full)):
        order = sorted(T, key=lambda o: -r[s.tidx[o]])
        for o in T:
            reg = [x for x in order if T[x]["region"] == T[o]["region"]]
            out.setdefault(o, {"region": T[o]["region"], "name": T[o]["name"], "partner": T[o]["partner"],
                               "star_loss": T[o].get("star_loss"), "players": T[o]["players"],
                               "continuity": T[o]["continuity"], "last_rating": T[o].get("last_rating")})
            out[o][key] = dict(rating=float(r[s.tidx[o]]), rank=order.index(o) + 1, reg_rank=reg.index(o) + 1, reg_n=len(reg),
                               vs_region=float(r[s.tidx[o]] - np.mean([r[s.tidx[x]] for x in reg])))
    return out, doc


S27, DOC = season_2027()
LAD = {r["key"]: r for r in R["ladder"]}
G = R["groups"]
P = DOC["params"]
star_on = bool(P.get("STAR_LOSS_WEIGHT"))
live_key = "star" if star_on else "wl"

# ── pieces ────────────────────────────────────────────────────────────────────
def ladder_rows():
    out = []
    for r in R["ladder"]:
        if r["key"] == "coin":
            out.append(f"<tr><td>{esc(r['label'])}</td><td class='mono'>{r['ll']:.4f}</td><td>50%</td><td>—</td><td>—</td><td>—</td></tr>"); continue
        d = (f"<span class='{cls(r['d_ll_prev'])}'>{rng(r['d_ll_prev'], 1)}</span>" if "d_ll_prev" in r and r["key"] != "flat" else
             (f"<span class='{cls(r['d_ll_prev'])}'>{rng(r['d_ll_prev'], 1)}</span> <span class='dim'>vs coin flip</span>" if r["key"] == "flat" else "—"))
        wf = (f"{r['wf_all']:.4f}" + (f" <span class='{cls(r['wf_d_prev'])}'>({rng(r['wf_d_prev'], 1)})</span>" if "wf_d_prev" in r else "")) if "wf_all" in r else "—"
        live = " <span class='badge'>ON LOCALLY</span>" if (r["key"] == live_key) else ""
        out.append(f"<tr><td>{esc(r['label'])}{live}</td><td class='mono'>{r['ll']:.4f}</td><td>{r['acc']:.1%}</td>"
                   f"<td>{r['corr']:.3f}</td><td>{d}</td><td>{wf}</td></tr>")
    return "\n".join(out)


def group_row(g, name=None):
    if not g or not g.get("n"): return ""
    return (f"<tr><td>{esc(name or g['label'])}</td><td>{g['n']}</td><td>{rng(g['act'])}</td>"
            f"<td>{g['above_avg']} of {g['n']}</td><td>{g['top_third']}</td><td>{g['bottom_third']}</td>"
            f"<td>{f(g['p_wl'])}</td><td><span class='{'bad' if g['miss_wl'][2] < 0 else ('good' if g['miss_wl'][1] > 0 else 'dim')}'>{rng(g['miss_wl'])}</span></td>"
            f"<td>{f(g['p_star'])}</td><td>{rng(g['miss_star'])}</td></tr>")


def rook_rows():
    out = []
    for r in R["rook3_rows"]:
        stars = ", ".join(a for a, _ in r["stars"]) or "—"
        out.append(f"<tr><td>{r['Y']} <b>{esc(r['t'])}</b></td><td>{r['kept']}</td><td>{r['n_t2']}</td><td>{f(r['prev'])}</td>"
                   f"<td>{f(r['p_flat'])}</td><td>{f(r['p_wl'])}</td><td><b>{f(r['act'])}</b></td><td>{r['finish']} of {r['of']}</td>"
                   f"<td>{'yes' if r['lost_best'] else 'no'}</td><td class='dim'>{esc(stars)}</td></tr>")
    return "\n".join(out)


def region_rows(region, hl):
    ts = sorted((o for o in S27 if S27[o]["region"] == region), key=lambda o: S27[o]["wl"]["reg_rank"])
    out = []
    for o in ts:
        t = S27[o]; nh = sum(1 for p in t["players"] if p["status"] == "no_history")
        ret = sum(1 for p in t["players"] if p["status"] == "returning")
        row = (f"<td>{'<b>' if o in hl else ''}{esc(t['name'])}{'</b>' if o in hl else ''}{'' if t['partner'] else ' <span class=dim>(open)</span>'}</td>"
               f"<td>{ret}</td><td>{nh}</td>"
               f"<td>{f(t['wl']['rating'])}</td><td>{t['wl']['reg_rank']}</td><td>{t['wl']['rank']}</td>"
               f"<td>{f(t['star']['rating'])}</td><td>{t['star']['reg_rank']}</td><td>{t['star']['rank']}</td>")
        out.append(f"<tr{' class=hl' if o in hl else ''}>{row}</tr>")
    return "\n".join(out)


def star27_rows():
    ts = sorted((o for o in S27 if S27[o]["star_loss"]), key=lambda o: S27[o]["star_loss"]["value"])
    out = []
    for o in ts:
        t = S27[o]; who = ", ".join(f"{p['alias']} ({f(p['individual_value'], 3)})" for p in t["star_loss"]["players"])
        out.append(f"<tr><td><b>{esc(t['name'])}</b></td><td>{esc(who)}</td><td>{sum(1 for p in t['players'] if p['status']=='returning')} of 5</td>"
                   f"<td>{f(t['wl']['rating'])} <span class='dim'>(#{t['wl']['rank']})</span></td>"
                   f"<td>{f(t['star']['rating'])} <span class='dim'>(#{t['star']['rank']})</span></td>"
                   f"<td>{f(t['star']['rating'] - t['wl']['rating'])}</td></tr>")
    return "\n".join(out)


def star_reg_rows():
    out = []
    for x in R["star_reg"]:
        c = x["coef"]; by = x["by_season"]
        out.append(f"<tr><td>{x['bar']:.2f}</td><td>{x['teams']}</td><td><span class='{'bad' if c[2] < 0 else 'dim'}'>{rng(c[:3], 1)}</span></td>"
                   f"<td>{c[3]:.0%}</td>" + "".join(f"<td>{f(by.get(str(y)), 1)}</td>" for y in R['sample']['seasons']) + "</tr>")
    return "\n".join(out)


def star_grid_rows():
    out = []
    for g in R["star_grid"]:
        on = " <span class='badge'>ON LOCALLY</span>" if (star_on and abs(g["bar"] - P["STAR_LOSS_BAR"]) < 1e-9 and abs(g["w"] - P["STAR_LOSS_WEIGHT"]) < 1e-9) else ""
        out.append(f"<tr><td>{g['bar']:.2f} / {g['w']:.0f}{on}</td><td><span class='{cls(g['d_ll'])}'>{rng(g['d_ll'], 1)}</span></td>"
                   f"<td><span class='{cls(g['d_se'])}'>{rng(g['d_se'])}</span></td>"
                   f"<td><span class='{cls(g['wf_kick'])}'>{rng(g['wf_kick'], 1)}</span></td>"
                   f"<td><span class='{cls(g['wf_later'])}'>{rng(g['wf_later'], 1)}</span></td></tr>")
    return "\n".join(out)


def by_rook_rows():
    out = []
    for r in R["by_rookies"]:
        out.append(f"<tr><td>{r['k']}</td><td>{r['n']}</td><td>{rng(r['act'])}</td><td>{r['above_avg']} of {r['n']}</td>"
                   f"<td>{f(r['p_flat'])}</td><td>{rng(r['miss_flat'])}</td><td>{f(r['p_wl'])}</td><td>{rng(r['miss_wl'])}</td></tr>")
    return "\n".join(out)


mibr = S27["MIBR"]; loud = S27["LOUD"]
_am = sorted((o for o in S27 if S27[o]["region"] == "Americas" and S27[o]["partner"]), key=lambda o: -S27[o]["wl"]["rating"])
AM_PARTNERS = len(_am); AM_PARTNER_RANK = _am.index("MIBR") + 1
g3, g31, glb, gls = G["rook3"], G["rook3_kept1"], G["lostbest"], G["good_lost_star"]
mibr_players = ", ".join(f"{p['alias']} ({f(p['value'])})" for p in mibr["players"])
t2 = R["t2"]; wl = R["who_left"]; me = R["mechanism"]; sh = R["star_heldout"]
flat, mt2, mwl, mstar = LAD["flat"], LAD["t2"], LAD["wl"], LAD["star"]
star05 = next(x for x in R["star_reg"] if abs(x["bar"] - 0.05) < 1e-9)

RG = json.load(open(os.path.join(HERE, "out", "preseason_rgt.json"))) if os.path.exists(os.path.join(HERE, "out", "preseason_rgt.json")) else None
NAMES = {"z": "Rating above own teammates (what the model uses)", "rgt": "RGT as the site computes it (rating vs team round win %)",
         "rgt_role": "RGT with role (expected rating fitted per role)"}


def rgt_section():
    if not RG: return ""
    cur = RG["term"]["current"]; rows_term = [f"<tr><td>{NAMES['z']}</td><td>8</td><td class='mono'>{cur['ll']:.4f}</td><td>{cur['acc']:.1%}</td><td>{cur['corr']:.3f}</td><td>—</td><td>—</td></tr>"]
    for k in ("rgt", "rgt_role"):
        t = RG["term"][k]; g = t["grid"][str(float(t["best_ll"]))]
        rows_term.append(f"<tr><td>{NAMES[k]}</td><td>{t['best_ll']:.0f}</td><td class='mono'>{g['ll']:.4f}</td><td>{g['acc']:.1%}</td><td>{g['corr']:.3f}</td>"
                         f"<td><span class='{cls(g['d_ll'])}'>{rng(g['d_ll'], 1)}</span></td><td><span class='{cls(t['heldout']['d_ll'])}'>{rng(t['heldout']['d_ll'], 1)}</span></td></tr>")
    ni = RG["term"]["no_individual_term"]
    rows_term.append(f"<tr><td class='dim'>No individual measure at all</td><td>0</td><td class='mono'>{ni['ll']:.4f}</td><td>{ni['acc']:.1%}</td><td>{ni['corr']:.3f}</td>"
                     f"<td><span class='{cls(ni['d_ll'])}'>{rng(ni['d_ll'], 1)}</span></td><td>—</td></tr>")
    role_rows = "".join(f"<tr><td>{r}</td><td>{v['n']}</td><td>{f(v['z'], 3)}</td><td>{f(v['rgt'], 3)}</td><td>{f(v['rgt_role'], 3)}</td></tr>"
                        for r, v in sorted(RG["by_role"].items(), key=lambda kv: -kv[1]["z"]))
    star_rows = []
    for k in ("z", "rgt", "rgt_role"):
        for q, lab in (("0.75", "top quarter"), ("0.89", "top ninth")):
            x = RG["star"][k][q]
            star_rows.append(f"<tr><td>{NAMES[k].split(' (')[0]}</td><td>{lab} (above {x['bar']:.3f})</td><td>{x['teams']}</td>"
                             f"<td><span class='{'bad' if x['coef'][2] < 0 else 'dim'}'>{rng(x['coef'], 1)}</span></td>"
                             + "".join(f"<td>{f(x['by_season'].get(str(y)), 1)}</td>" for y in R['sample']['seasons'])
                             + f"<td><span class='{cls(x['d_ll'])}'>{rng(x['d_ll'], 1)}</span></td><td><span class='{cls(x['d_se'])}'>{rng(x['d_se'])}</span></td></tr>")
    b = RG["board_2027"]; brows = []
    for org in ("LOUD", "MIBR", "M8", "FS", "KRÜ", "FNC", "NRG"):
        t = b["teams"].get(org)
        if not t: continue
        for i, x in enumerate(t["gone"]):
            sz = x["z"] > b["bar_z"]; sr = (x["rgt_role"] or -9) > b["bar_rgt_role"]
            brows.append(f"<tr><td>{'<b>' + esc(t['name']) + '</b>' if i == 0 else ''}</td><td>{esc(x['alias'])}</td><td>{x['role'] or '—'}</td><td>{x['vlr']:.2f}</td>"
                         f"<td>{f(x['z'], 3)}{' <span class=badge>STAR</span>' if sz else ''}</td>"
                         f"<td>{f(x['rgt_role'], 3)}{' <span class=badge>STAR</span>' if sr else ''}</td></tr>")
    c = RG["corr"]; sr = RG["star"]["rgt_role"]["0.89"]; sz = RG["star"]["z"]["0.89"]
    return f"""
<section>
<h2><span class="n">7</span>Would RGT do better than "rating above teammates"?</h2>
<p>RGT rates a player against the rating you would expect from his team's round win percentage; the role version fits that expectation separately for duelists,
 initiators, controllers, sentinels and flex players. Roles come from each player's agent picks per event. Everything is built only from events finished before each Kickoff.</p>
<div class="verdict"><b>Short answer: no better, because it is almost the same number.</b> Across {RG['n_players']} rostered players the two measures correlate {c['z_rgt']:.2f}
 ({c['z_rgtrole']:.2f} with the role version). A team's round win percentage and its players' average rating carry nearly the same information, so
 "above what your team's results predict" and "above your teammates" land in the same place.</div>
<h3>What role adjustment changes</h3>
<div class="scroll"><table><tr><th>Role</th><th>Players</th><th>Above teammates</th><th>RGT</th><th>RGT with role</th></tr>{role_rows}</table></div>
<p class="note">Average individual value by role. Duelists sit well above their teammates on the first two measures; the role version removes that tilt.</p>
<h3>As the model's measure of individual value</h3>
<div class="scroll"><table>
<tr><th>Measure</th><th>Best weight</th><th>Kickoff log-loss</th><th>Favourite won</th><th>Corr. with first-half strength</th><th>Change vs current (thousandths)</th><th>Weight chosen on other seasons, change</th></tr>
{''.join(rows_term)}</table></div>
<p>Neither version of RGT beats the current measure, and the role version is the weakest of the three, though none of the gaps is large enough to be certain.</p>
<h3>As the definition of a star (for the star charge)</h3>
<div class="scroll"><table>
<tr><th>Measure</th><th>Who counts</th><th>Teams that lost one</th><th>Effect on what the model misses</th>{''.join(f'<th>{y} alone</th>' for y in R['sample']['seasons'])}<th>Kickoff log-loss if charged</th><th>Squared error if charged</th></tr>
{''.join(star_rows)}</table></div>
<p>With a strict bar, the role version of RGT is the steadiest across seasons ({', '.join(f(sr['by_season'].get(str(y)), 0) for y in R['sample']['seasons'])}
 against {', '.join(f(sz['by_season'].get(str(y)), 0) for y in R['sample']['seasons'])} for rating above teammates). That is its one advantage. It still does not improve Kickoff predictions.</p>
<h3>2027: who left, under each definition</h3>
<div class="scroll"><table><tr><th>Team</th><th>Player who left</th><th>Role (2026)</th><th>VLR rating</th><th>Above teammates (star above {b['bar_z']:.2f})</th><th>RGT with role (star above {b['bar_rgt_role']:.3f})</th></tr>
{''.join(brows)}</table></div>
<p class="note">Values are shrunk for sample size. aspas (1.06 as a duelist) and zekken (1.03) are not stars under either definition on their 2026 numbers.</p>
</section>"""


TABS = [("/testing/", "Testing Lab"), ("/testing/report/state_of_benpom", "State of BenPom"), ("/testing/playbook", "Deployment Playbook"),
        ("/testing/report/favorites_lab", "Favorites Lab"), ("/testing/report/final_model", "Final Model"), ("/testing/report/v7_lab", "v7 Lab"), None,
        ("/testing/report/v8_lab", "v8 Lab"), ("/testing/report/roster_adaptation", "Roster"), ("/testing/report/v9_lab", "v9 Lab"),
        ("/testing/report/v10_lab", "v10 Lab"), ("/testing/report/edge_lab", "Edge vs Market"), ("/testing/report/playbook_bt", "Playbook (backtested)"),
        ("/testing/report/preseason_lab", "Preseason Lab"), ("/testing/report/season_chain", "Season Chain"), ("/testing/riot-api", "Riot API")]
tabs = "".join('<span class="brk"></span>' if t is None else
               f'<a href="{t[0]}"{" class=on" if t[0].endswith("preseason_lab") else ""}>{t[1]}</a>' for t in TABS)

HTML = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Preseason Lab — what the statistics say</title>
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=Plus+Jakarta+Sans:wght@700;800&family=JetBrains+Mono:wght@400;700&display=swap" rel="stylesheet">
<style>
 * {{ box-sizing:border-box; margin:0; }}
 :root {{ --ink:#16121d; --dim:#6b6478; --line:#eceef2; --acc:#7c4dd6; --accbg:#f3eefb;
         --good:#1e7a4f; --goodbg:#ecf8f1; --bad:#c0392b; --badbg:#fbeaea; --warn:#b3541e; --warnbg:#fdf3ec; }}
 body {{ font-family:'DM Sans',system-ui,sans-serif; background:#faf9fc; color:var(--ink); line-height:1.55; padding:30px 18px 90px; }}
 .wrap {{ max-width:1020px; margin:0 auto; }}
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
 h3 {{ font-size:.93rem; font-weight:700; margin:16px 0 6px; }}
 p {{ font-size:.9rem; margin:7px 0; }} ul {{ font-size:.9rem; margin:6px 0 6px 20px; }} li {{ margin:3px 0; }}
 .dim {{ color:var(--dim); }} .good {{ color:var(--good); }} .bad {{ color:var(--bad); }}
 .mono {{ font-family:'JetBrains Mono',monospace; font-size:.82em; }}
 .badge {{ font-weight:800; border-radius:999px; padding:2px 9px; font-size:.62rem; letter-spacing:.5px; background:var(--accbg); color:var(--acc); border:1px solid #dccff3; white-space:nowrap; }}
 .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(215px,1fr)); gap:12px; margin:12px 0; }}
 .card {{ border:1px solid var(--line); border-radius:14px; padding:13px 15px; }}
 .card .lbl {{ font-size:.68rem; font-weight:700; letter-spacing:.8px; text-transform:uppercase; color:var(--dim); }}
 .card .big {{ font-family:'Plus Jakarta Sans',sans-serif; font-weight:800; font-size:1.3rem; margin:2px 0; }}
 .card .sub {{ font-size:.78rem; color:var(--dim); }}
 .scroll {{ overflow-x:auto; }}
 table {{ width:100%; border-collapse:collapse; font-size:.82rem; margin:8px 0; }}
 th {{ text-align:left; color:var(--dim); font-size:.68rem; text-transform:uppercase; letter-spacing:.4px; padding:6px 8px; border-bottom:2px solid var(--line); vertical-align:bottom; }}
 td {{ padding:6px 8px; border-bottom:1px solid var(--line); vertical-align:top; }}
 tr:last-child td {{ border-bottom:0; }} tr.hl td {{ background:var(--accbg); }}
 .note {{ font-size:.8rem; color:var(--dim); margin-top:6px; }}
 .verdict {{ background:var(--accbg); border-radius:12px; padding:12px 16px; margin:10px 0; font-size:.9rem; }}
</style></head><body><div class="wrap">
<h1>Preseason Lab</h1>
<div class="tagline">What the statistics say about the preseason rating: every claim tested on the 2024, 2025 and 2026 season openers
 ({R['sample']['team_seasons']} team-seasons, {R['sample']['kickoff_series']} Kickoff series, {R['sample']['first_half_series']} first-half series).</div>
<div class="labtabs">{tabs}</div>

<div class="banner"><b>How to read this page.</b> Ratings in the historical tables are relative to the average of the team's own region, so
 0.00 is an average team in that region. "Actual" is how strong the team really was over the first half of that season (Kickoff through the first
 Masters), measured from results. Brackets are 90% ranges. Three seasons is a small sample, and most ranges here are wide; where a range
 includes zero the effect is not established.</div>

<section>
<h2><span class="n">1</span>The short answers</h2>
<div class="cards">
 <div class="card"><div class="lbl">Is MIBR over-rated?</div><div class="big">Not by the record</div>
  <div class="sub">Teams built like MIBR (kept at most one player, 3+ T2 rookies) finished at {f(g31['act'][0])} against their region's average
  ({g31['above_avg']} of {g31['n']} above it). The model has MIBR at {f(mibr['wl']['vs_region'])} against the Americas average: #{mibr['wl']['reg_rank']} of {mibr['wl']['reg_n']} in the region.</div></div>
 <div class="card"><div class="lbl">Why MIBR looks high overall</div><div class="big">Region, not roster</div>
  <div class="sub">Americas is rated the strongest region, so an average Americas team lands around #{mibr['wl']['rank']} of 48. Within Americas MIBR is #{mibr['wl']['reg_rank']} of {mibr['wl']['reg_n']}, and #{AM_PARTNER_RANK} of the {AM_PARTNERS} partner teams.</div></div>
 <div class="card"><div class="lbl">Do teams that lose a star fall further?</div><div class="big">Good teams did</div>
  <div class="sub">Above-average teams that lost a star finished {f(gls['miss_wl'][0])} below the model ({gls['n']} teams, range {f(gls['miss_wl'][1])} to {f(gls['miss_wl'][2])}).
  A general star charge fits 2024 and barely fits 2025&ndash;26.</div></div>
 <div class="card"><div class="lbl">Biggest proven gain</div><div class="big">T2 stats</div>
  <div class="sub">Kickoff log-loss {flat['ll']:.4f} &rarr; {mt2['ll']:.4f}; favourite won {flat['acc']:.1%} &rarr; {mt2['acc']:.1%}.</div></div>
</div>
</section>

<section>
<h2><span class="n">2</span>Model ladder: what each piece is worth</h2>
<p>Each row adds one piece to the row above. Log-loss is on Kickoff series using ratings frozen before Kickoff (lower is better; a coin flip is 0.6931).
 "Change" is the paired difference from the row above in thousandths. The last column re-scores every series through the first half of the season, with the preseason estimate fading as matches are played.</p>
<div class="scroll"><table>
<tr><th>Model</th><th>Kickoff log-loss</th><th>Favourite won</th><th>Match with first-half strength (corr.)</th><th>Change vs row above</th><th>Walk-forward, first half (change vs row above)</th></tr>
{ladder_rows()}
</table></div>
<p class="note">Green = the 90% range is entirely an improvement; red = entirely worse; grey = cannot tell.</p>
</section>

<section>
<h2><span class="n">3</span>Teams built like MIBR: what happened to them</h2>
<p>MIBR's 2027 roster as the model values it: {mibr_players}. They kept {int(round(mibr['continuity']*5))} of five and open with
 {sum(1 for p in mibr['players'] if p['status']=='no_history')} players who have no VCT record. The question is what history says about rosters like that.</p>
<h3>Established teams by how many T2 rookies they opened with</h3>
<div class="scroll"><table>
<tr><th>T2 rookies</th><th>Teams</th><th>Actual strength vs region average</th><th>Finished above region average</th>
<th>Old model said</th><th>Old model's miss (actual minus model)</th><th>Current model says</th><th>Current model's miss</th></tr>
{by_rook_rows()}
</table></div>
<p class="note">"Old model" is the flat value for every no-history player. A positive miss means the teams did better than the model said.</p>
<h3>The groups closest to MIBR, and to "lost their best players"</h3>
<div class="scroll"><table>
<tr><th>Kind of team</th><th>Teams</th><th>Actual strength vs region average</th><th>Above region average</th><th>Top third of region</th><th>Bottom third</th>
<th>Current model said</th><th>Its miss</th><th>With star charge</th><th>Its miss</th></tr>
{group_row(G['rook3'])}{group_row(G['rook3_kept1'])}{group_row(G['rook2_lostbest'])}{group_row(G['lostbest'])}{group_row(G['lost_both'])}{group_row(G['good_lost_star'])}{group_row(G['kept45'])}
</table></div>
<div class="verdict"><b>What this says about MIBR.</b> History backs half of the instinct. Teams that open with three or more T2 rookies are usually below their
 region's average ({f(g3['act'][0])}, {g3['above_avg']} of {g3['n']} above it, only {g3['top_third']} in the top third), so such a team should not be rated as a contender.
 But the model already rates them below average ({f(g3['p_wl'])}), and they did slightly <i>better</i> than it said ({rng(g3['miss_wl'])}).
 For the {g31['n']} teams that also kept at most one player, which is MIBR's exact profile, the model was too low by {f(g31['miss_wl'][0])}.
 The spread is the real story: these teams finished anywhere from first to last in their region.</div>
<h3>Every established team that opened with 3+ T2 rookies</h3>
<div class="scroll"><table>
<tr><th>Team</th><th>Kept</th><th>T2 rookies</th><th>Last season vs region</th><th>Old model</th><th>Current model</th><th>Actual</th><th>Finish in region</th><th>Lost best producer</th><th>Stars lost</th></tr>
{rook_rows()}
</table></div>
<h3>Where the model puts MIBR in 2027: the Americas board</h3>
<div class="scroll"><table>
<tr><th>Team</th><th>Kept</th><th>No VCT record</th><th>Rating, no star charge</th><th>Americas rank</th><th>Overall rank</th><th>Rating, with star charge</th><th>Americas rank</th><th>Overall rank</th></tr>
{region_rows('Americas', {'MIBR', 'LOUD'})}
</table></div>
<p class="note">MIBR is #{mibr['wl']['reg_rank']} of {mibr['wl']['reg_n']} in Americas without the star charge and #{mibr['star']['reg_rank']} with it. Its overall rank comes from the region:
 the model rates Americas {f(DOC.get('region_means_last', DOC['region_means'])['Americas'] - DOC.get('region_means_last', DOC['region_means'])['EMEA'])} above EMEA and {f(DOC.get('region_means_last', DOC['region_means'])['Americas'] - DOC.get('region_means_last', DOC['region_means'])['Pacific'])} above Pacific on last season's results.</p>
</section>

<section>
<h2><span class="n">4</span>Losing a star: is there an extra cost?</h2>
<p>The model already charges for departures: only the share of last season's results earned by players still on the roster is carried, and the staying players
 are valued on their own numbers. The question here is whether losing a <i>star</i> costs more than that. "Star value" is a departed player's rating above his own teammates
 (shrunk for sample size), counted only above a bar.</p>
<h3>Against what the current model misses</h3>
<div class="scroll"><table>
<tr><th>Bar</th><th>Teams that lost such a player</th><th>Effect per unit of star value lost</th><th>Resamples where the effect is not negative</th>
{''.join(f'<th>{y} alone</th>' for y in R['sample']['seasons'])}</tr>
{star_reg_rows()}
</table></div>
<p>Negative means teams that lost star value finished below the model. At a bar of 0.05 the effect is {f(star05['coef'][0], 1)} and its range excludes zero,
 but it is {f(star05['by_season'][str(R['sample']['seasons'][0])], 1)} in {R['sample']['seasons'][0]} and only {f(star05['by_season'][str(R['sample']['seasons'][-1])], 1)} in {R['sample']['seasons'][-1]}:
 one season carries most of it.</p>
<h3>Put into the model as a charge (bar / weight)</h3>
<div class="scroll"><table>
<tr><th>Bar / weight</th><th>Kickoff log-loss, change</th><th>Squared error vs first-half strength, change</th><th>Walk-forward: Kickoff</th><th>Walk-forward: rest of first half</th></tr>
{star_grid_rows()}
</table></div>
<p>Weight chosen on two seasons and tested on the third (bar 0.05): the weights picked were {', '.join(f"{v:.0f}" for v in sh['pick'].values())}
 &mdash; unstable &mdash; and the held-out result was {rng(sh['d_ll'], 1)} thousandths on Kickoff log-loss and {rng(sh['d_se'])} on squared error. No held-out gain.</p>
<div class="verdict"><b>Verdict.</b> There is a real pattern for strong teams: the {gls['n']} above-average teams that lost a star finished {f(gls['miss_wl'][0])} below the model
 (range {f(gls['miss_wl'][1])} to {f(gls['miss_wl'][2])}). A blanket charge captures it only partly: it does not help Kickoff predictions, helps slightly later in the first half,
 and its size cannot be pinned down from three seasons. It is a judgement call, not a proven improvement.</div>
<h3>What the charge does to the 2027 board {'<span class="badge">ON LOCALLY</span>' if star_on else '<span class="badge">OFF</span>'}</h3>
<div class="scroll"><table>
<tr><th>Team</th><th>Star(s) lost (value above teammates)</th><th>Roster kept</th><th>Without the charge</th><th>With it</th><th>Move</th></tr>
{star27_rows()}
</table></div>
<p class="note">The charge takes no account of how much of the roster stayed, so a fully rebuilt team is charged in full for a star who left.
 Stars are identified on last season's numbers only; a player whose reputation outran his last season is not counted.</p>
</section>

<section>
<h2><span class="n">5</span>T2 players valued from their Challengers stats</h2>
<p>{t2['with_line']} of the {t2['no_history']} no-history players on those three openers had a Challengers line the year before
 (the rest are mostly Chinese players: {t2['cn_no_history'] - t2['cn_with_line']} of {t2['cn_no_history']} have none). Two things came out of them, measured against what the old flat-value model missed:</p>
<ul>
 <li><b>Who stood out in T2:</b> {rng(t2['reg']['S_within'], 1)} per unit of rating above T2 teammates, on top of the levels below.</li>
 <li><b>T2 rookies signed by established teams were undervalued:</b> {rng(t2['reg']['n_t2_est'])} per rookie; still {rng(t2['reg_controls']['n_t2_est'])} after controlling for the team's rating and its number of signings.</li>
 <li><b>Rookies on new or promoted orgs:</b> {rng(t2['reg']['n_t2_new'])} &mdash; no change supported.</li>
 <li><b>No-history players without T2 stats:</b> {rng(t2['reg']['n_not2'])} &mdash; the flat value stays.</li>
</ul>
<p>In the model a T2-known rookie is worth a level ({f(t2['level_est'])} on an established team, {f(t2['level_new'])} on a new org) plus {t2['kz']:.0f} &times; his shrunk standout.
 Result: Kickoff log-loss {flat['ll']:.4f} &rarr; {mt2['ll']:.4f}, <span class="{cls(mt2['d_ll_prev'])}">{rng(mt2['d_ll_prev'], 1)}</span> thousandths; walk-forward
 <span class="{cls(mt2['wf_d_prev'])}">{rng(mt2['wf_d_prev'], 1)}</span>.</p>
</section>

<section>
<h2><span class="n">6</span>Last season's results corrected for who left</h2>
<p>Each carried result is shifted by {P.get('K_Z', 8):.0f} &times; the summed individual value of that match's players who are still on the roster (zero for an intact five).</p>
<h3>On the season openers alone</h3>
<ul>
 <li>Kickoff log-loss: <span class="{cls(mwl['d_ll_prev'])}">{rng(mwl['d_ll_prev'], 1)}</span> thousandths.</li>
 <li>Map-margin squared error over the first half ({wl['maps']:,} maps): {wl['sq_before']:.3f} &rarr; {wl['sq_after']:.3f}, <span class="{cls(wl['d_sq'])}">{rng(wl['d_sq'], 3)}</span>; better in {wl['share_better']:.0%} of resamples.</li>
 <li>Of the {wl['moved']} teams it moved by 0.2 or more, {wl['moved_right']} moved toward what happened.</li>
</ul>
<p>On preseason data alone this cannot be told from nothing.</p>
<h3>On every sustained roster change, 2023&ndash;26 (supporting evidence only)</h3>
<p>{me['all']['changes']} roster changes, {me['all']['n']:,} series played by the new five. Predicting them from the old five's rating: {me['all']['before']:.4f}; with the same correction and nothing fitted: {me['all']['after']:.4f},
 <span class="{cls(me['all']['d'])}">{rng(me['all']['d'], 1)}</span> thousandths. The weight that fits best is {me['weight'][0]:.1f} (range {me['weight'][1]:.1f} to {me['weight'][2]:.1f}); the model uses {P.get('K_Z', 8):.0f}.
 Changes across a new year only ({me['new_year']['changes']} of them): <span class="{cls(me['new_year']['d'])}">{rng(me['new_year']['d'], 1)}</span>.</p>
</section>

{rgt_section()}

<section>
<h2><span class="n">8</span>Also tested, not adopted</h2>
<ul>
 <li><b>International pedigree of signings</b> (won an international ever or recently, reached a final, top-rated at one): no measurable effect; seven recent winners changed teams in three seasons. "Top four in the last 400 days" was positive at team level but was one of fourteen tags tried and gave no log-loss gain.</li>
 <li><b>Standing out on a strong team counting for more</b> than on a weak one: no effect for returning players; negative for incoming ones (stars from strong teams underdelivered at their new team).</li>
 <li><b>A different team share or individual weight</b> for incoming vs returning players, a stronger prior, a different offseason weight: all flat around the current settings.</li>
 <li><b>Raw T2 rating, league-strength-adjusted T2 rating, T2 K/D, the T2 team's own strength:</b> nothing once the standout was in.</li>
</ul>
<p class="note">Generated by testing_lab/preseason/run_lab.py and testing_lab/gen_preseason_report.py. Model constants in force: {esc(json.dumps({k: P[k] for k in ('K_Z','PRIOR_K','PRIOR_HALF_LIFE','OFFSEASON_WEIGHT','T2_LEVEL_ESTABLISHED','T2_LEVEL_NEW','WHO_LEFT_WEIGHT','STAR_LOSS_WEIGHT','STAR_LOSS_BAR') if k in P}))}.</p>
</section>
</div></body></html>
"""
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as fh:
    fh.write(HTML)
print("wrote", OUT, len(HTML) // 1024, "KB")
print("MIBR 2027:", {k: {kk: round(vv, 2) if isinstance(vv, float) else vv for kk, vv in mibr[k].items()} for k in ("t2", "wl", "star")})
print("LOUD 2027:", {k: {kk: round(vv, 2) if isinstance(vv, float) else vv for kk, vv in loud[k].items()} for k in ("t2", "wl", "star")})
