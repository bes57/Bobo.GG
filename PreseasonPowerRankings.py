"""
VCT 2027 Preseason BenPom Rankings — the preseason BenPom ratings as a tier
list plus a ranked list with a three-part breakdown of every rating.

The prose is the author's, reproduced verbatim. This file adds the one visual
the draft asks for: every team's logo, bucketed into tiers by preseason BenPom
rating, with its rank number in the corner.

The tier list is FROZEN: it reads data/preseason_power_rankings_snapshot.json
(the preseason ratings as published on 2026-12-29), never the live hub, so the
article keeps showing the preseason picture once the season is under way.
"""

import os, json
from html import escape
from urllib.parse import quote
from flask import Blueprint

article_preseason_rankings_bp = Blueprint("article_preseason_rankings", __name__)

ROOT     = os.path.dirname(os.path.abspath(__file__))
SNAPSHOT = os.path.join(ROOT, "data", "preseason_power_rankings_snapshot.json")

# (letter, css class, lower bound inclusive, range label). A team lands in the
# first tier whose lower bound it clears.
TIERS = [
    ("S", "s",  6.0,          "8.0 to 6.0"),
    ("A", "a",  3.0,          "6.0 to 3.0"),
    ("B", "b",  1.0,          "3.0 to 1.0"),
    ("C", "c", -1.0,          "1.0 to &minus;1.0"),
    ("D", "d", -3.0,          "&minus;1.0 to &minus;3.0"),
    ("F", "f", float("-inf"), "below &minus;3.0"),
]

# The three scores under each team, in the author's words. They sum to the rating.
PARTS = [
    ("Previous year x roster retention", "prev_year"),
    ("Roster changes",                   "roster"),
    ("Offseason performances",           "offseason"),
]


def _fmt(v):
    v = round(v, 2)
    if v == 0:
        return "0.00"
    return ("+" if v > 0 else "&minus;") + f"{abs(v):.2f}"


def _cls(v):
    v = round(v, 2)
    return "pos" if v > 0 else ("neg" if v < 0 else "zero")


_tiers_cache = None

def _tiers_html():
    global _tiers_cache
    if _tiers_cache is not None:
        return _tiers_cache
    try:
        with open(SNAPSHOT, encoding="utf-8") as fh:
            teams = sorted(json.load(fh)["teams"], key=lambda t: t["rank"])
    except Exception:
        return ""
    buckets = {t[0]: [] for t in TIERS}
    for t in teams:
        for letter, _, lo, _ in TIERS:
            if t["rating"] >= lo:
                buckets[letter].append(t)
                break
    out = ['      <div class="tiers">']
    for letter, cls, _, rng in TIERS:
        out.append('        <div class="tier">')
        out.append(f'          <div class="tier-head {cls}"><div class="tier-letter">{letter}</div>'
                   f'<div class="tier-range">{rng}</div></div>')
        out.append('          <div class="tier-teams">')
        for t in buckets[letter]:
            org, name = t["org"], escape(t["name"], quote=True)
            sign = "+" if t["rating"] >= 0 else "&minus;"
            out.append(
                f'            <a class="chip" href="#rank-{t["rank"]}" '
                f'title="{name} &middot; {sign}{abs(t["rating"]):.2f}">'
                f'<span class="rk">#{t["rank"]}</span>'
                f'<img src="/static/logos/{quote(org)}.png" alt="{name}" loading="lazy"></a>')
        out.append('          </div>')
        out.append('        </div>')
    out.append('      </div>')

    # Ranked list: every team in order with its rating, and underneath it the
    # three scores that add up to that rating.
    tier_of = {t["org"]: cls for letter, cls, _, _ in TIERS for t in buckets[letter]}
    out.append('      <div class="rlist">')
    for t in teams:
        org, name = t["org"], escape(t["name"], quote=True)
        parts = "".join(
            f'<div class="part"><span class="part-l">{label}</span>'
            f'<span class="part-v {_cls(t[key])}">{_fmt(t[key])}</span></div>'
            for label, key in PARTS)
        out.append(
            f'        <div class="rrow" id="rank-{t["rank"]}">'
            f'<div class="rtop"><span class="rnum {tier_of[org]}">{t["rank"]}</span>'
            f'<img class="rlogo" src="/static/logos/{quote(org)}.png" alt="" loading="lazy">'
            f'<a class="rname" href="/team/{quote(org)}" target="_blank" rel="noopener">{name}</a>'
            f'<span class="rrating">{_fmt(t["rating"])}</span></div>'
            f'<div class="parts">{parts}</div></div>')
    out.append('      </div>')
    _tiers_cache = "\n".join(out)
    return _tiers_cache


PAGE_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=820">
<title>VCT 2027 Preseason BenPom Rankings &mdash; Bobo's VCT Database</title>
<meta property="og:type" content="article">
<meta property="og:site_name" content="Bobo gg">
<meta property="og:title" content="VCT 2027 Preseason BenPom Rankings">
<meta property="og:description" content="After building out the model and running tests over historical data, the preseason BenPom ratings for VCT 2027 are available now on Bobo-gg!">
<meta property="og:url" content="https://bobo-gg.net/articles/preseason-power-rankings/">
<meta property="og:image" content="https://bobo-gg.net/static/preseason/cover.jpg">
<meta property="og:image:secure_url" content="https://bobo-gg.net/static/preseason/cover.jpg">
<meta property="og:image:type" content="image/jpeg">
<meta property="og:image:width" content="2200">
<meta property="og:image:height" content="1466">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="VCT 2027 Preseason BenPom Rankings">
<meta name="twitter:description" content="After building out the model and running tests over historical data, the preseason BenPom ratings for VCT 2027 are available now on Bobo-gg!">
<meta name="twitter:image" content="https://bobo-gg.net/static/preseason/cover.jpg">
<link rel="icon" type="image/svg+xml" href="/favicon.svg">
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@700;800&family=DM+Sans:wght@300;400;500;700&display=swap" rel="stylesheet">
<link rel="stylesheet" href="/static/base.css">
<style>
  html { -webkit-text-size-adjust:100%; text-size-adjust:100%; }
  .page { position:relative; z-index:1; flex:1; display:flex; flex-direction:column; align-items:center; padding:60px 32px 80px; }
  .article { max-width:860px; width:100%; }
  h1 { font-family:'Plus Jakarta Sans',sans-serif; font-size:clamp(1.55rem,3.1vw,2.6rem); font-weight:800; letter-spacing:-1px; line-height:1.14; margin-bottom:24px; text-align:center; }
  .byline { font-size:.82rem; color:var(--soft); font-weight:300; margin-bottom:48px; padding-bottom:32px; border-bottom:1px solid #e8e0ec; text-align:center; }
  .cover { width:100%; border-radius:16px; overflow:hidden; margin-bottom:48px; }
  .cover img { width:100%; height:auto; display:block; }
  .content p { font-size:1rem; font-weight:300; line-height:1.8; color:var(--ink); margin-bottom:24px; }
  .content .xlink { color:#7c4dd6; font-weight:500; text-decoration:underline;
                    text-decoration-thickness:1px; text-underline-offset:2px; }
  .content .xlink:hover { color:#5b21b6; }
  .content ul.notes { margin:0 0 24px; padding-left:22px; }
  .content ul.notes li { font-size:1rem; font-weight:300; line-height:1.8; color:var(--ink); margin-bottom:12px; }

  /* Tier list: one flat row per tier, 13 logos across, wider than the text
     column so the whole list fits on one screen */
  .tiers { position:relative; left:50%; transform:translateX(-50%);
           width:min(1120px, calc(100vw - 64px));
           background:#fff; border:1px solid #e6deee; border-radius:12px; overflow:hidden;
           margin:36px 0 8px; box-shadow:0 4px 24px #0000000a; }
  .tier { display:grid; grid-template-columns:84px 1fr; border-bottom:1px solid #e6deee; }
  .tier:last-child { border-bottom:none; }
  .tier-head { display:flex; flex-direction:column; align-items:center; justify-content:center;
               gap:4px; padding:6px 4px; color:#fff; }
  .tier-head.s { background:#e74c3c; }
  .tier-head.a { background:#e67e22; }
  .tier-head.b { background:#d4a017; }
  .tier-head.c { background:#27ae60; }
  .tier-head.d { background:#4a7fbf; }
  .tier-head.f { background:#7d6b94; }
  .tier-letter { font-family:'Plus Jakarta Sans',sans-serif; font-size:1.9rem; font-weight:800; line-height:1; }
  .tier-range { font-family:'Plus Jakarta Sans',sans-serif; font-size:.62rem; font-weight:700;
                white-space:nowrap; opacity:.95; }
  .tier-teams { display:grid; grid-template-columns:repeat(13,1fr); gap:6px; padding:8px 10px; align-content:center; }
  .chip { position:relative; display:flex; align-items:center; justify-content:center;
          aspect-ratio:1; padding:26% 14% 10%; border:1px solid #ebe5f1; border-radius:7px;
          background:#fff; text-decoration:none; transition:border-color .15s; }
  .chip:hover { border-color:#b9a4d6; }
  .chip img { width:100%; height:100%; object-fit:contain; display:block; }
  .chip .rk { position:absolute; top:5px; left:6px; font-family:'Plus Jakarta Sans',sans-serif;
              font-size:.62rem; font-weight:800; color:#6f6283; line-height:1; }

  /* Ranked list under the tier list: one row per team, three score bubbles below it */
  html { scroll-behavior:smooth; }
  .rlist { background:#fff; border:1px solid #e6deee; border-radius:12px; overflow:hidden;
           margin:28px 0 8px; box-shadow:0 4px 24px #0000000a; }
  .rrow { padding:14px 18px 16px; border-bottom:1px solid #efe9f4; scroll-margin-top:92px; }
  .rrow:last-child { border-bottom:none; }
  .rrow:target { background:#f6f0fd; }
  .rtop { display:flex; align-items:center; gap:12px; margin-bottom:10px; }
  .rnum { flex:0 0 34px; height:26px; border-radius:6px; display:flex; align-items:center; justify-content:center;
          font-family:'Plus Jakarta Sans',sans-serif; font-size:.82rem; font-weight:800; color:#fff; }
  .rnum.s { background:#e74c3c; } .rnum.a { background:#e67e22; } .rnum.b { background:#d4a017; }
  .rnum.c { background:#27ae60; } .rnum.d { background:#4a7fbf; } .rnum.f { background:#7d6b94; }
  .rlogo { width:30px; height:30px; object-fit:contain; flex:0 0 auto; }
  .rname { font-family:'Plus Jakarta Sans',sans-serif; font-size:1.02rem; font-weight:800; letter-spacing:-.2px;
           color:var(--ink); text-decoration:none; }
  .rname:hover { color:#7c4dd6; }
  .rrating { margin-left:auto; font-family:'Plus Jakarta Sans',sans-serif; font-size:1.12rem; font-weight:800;
             color:var(--ink); font-variant-numeric:tabular-nums; }
  .parts { display:grid; grid-template-columns:repeat(3,1fr); gap:8px; }
  .part { display:flex; align-items:center; justify-content:space-between; gap:10px; padding:7px 14px;
          border:1px solid #ebe5f1; border-radius:999px; background:#faf8fc; }
  .part-l { font-size:.74rem; font-weight:500; color:#6f6283; line-height:1.2; }
  .part-v { font-family:'Plus Jakarta Sans',sans-serif; font-size:.86rem; font-weight:800;
            font-variant-numeric:tabular-nums; white-space:nowrap; }
  .part-v.pos { color:#1e8e4e; } .part-v.neg { color:#c0392b; } .part-v.zero { color:#8a7d9c; }
</style>
</head>
<body>
<div class="page">
  <div class="article">
    <h1>VCT 2027 Preseason BenPom Rankings</h1>
    <div class="byline">Bobo &mdash; December 29, 2026</div>
    <div class="cover" id="intro">
      <img src="/static/preseason/cover.jpg" alt="LOUD at Champions Shanghai" width="2200" height="1466">
    </div>
    <div class="content">

      <p>The wait is almost over! We are, believe it or not, 2 weeks from VCT 2027 starting (Pacific Kickoff starts on Jan 11th). In preparation, Bobo-gg has been updated to handle this new season of data - new event leaderboards, new recordbook entries, new event schedules, and so forth. Most importantly, this means I also had to prepare for a new season of BenPom ratings!</p>

      <p>For those not familiar, BenPom is the VCT rating algorithm for this website, and it automatically computes power levels for teams based on match results. You can check out more about how it works <a class="xlink" href="/mapelo/how-it-works/" target="_blank" rel="noopener">here</a> and see historical data on BenPom’s rankings <a class="xlink" href="/mapelo/rankings/" target="_blank" rel="noopener">here</a>.</p>

      <p>After building out the model and running tests over historical data, the preseason BenPom ratings for VCT 2027 are available now on Bobo-gg! With no matches played so far this season the model is primarily built off of three things:</p>

      <ul class="notes">
        <li>Performance in the prior season weighted by the proportion of returning players: If a team performed very well last season and maintained the same roster that rating from the end of the prior season carries over strongly (e.g. 100T). If a team performed very well last season but only maintained a few players, then the rating from the end of the prior season has a lesser influence on this year’s preseason rating  (e.g. LOUD).</li>
        <li>Player quality: Using some simple metrics of incoming players (e.g. VLR rating, international proven players, T2 statistics/trends, etc.), teams are given higher or lower ratings based on the player quality of their new roster additions.</li>
        <li>Offseason events: In the same way that teams are given BenPom ratings based on their recent performances throughout the VCT season, a Massey Rating solve is run over offseason results to calibrate how teams have performed against each other.</li>
      </ul>

      <p>This is alongside some other minor features.</p>

      <p>In any case, most of you probably skipped over that. Without further ado, here are the results:</p>

      <p>(Reminder: This is the output of the BenPom model. These are not necessarily my own opinions. This is based on the results/data that we have available, trained on historical trends. Feel free to agree/disagree with the model, not me.)</p>

__TIERS__

    </div>
  </div>
</div>
</body>
</html>
"""


def freeze_snapshot(year=2027):
    """Rewrite the frozen snapshot from data/preseason_<year>.json. Run by hand
    (python3 PreseasonPowerRankings.py) when the preseason ratings are rebuilt
    and the article should follow; the page never reads the live file.

    Each rating is split into three scores that add up to it:
      prev_year  the returning players' share of the roster prior, plus the
                 pull of last season's results on it
      roster     the share of every slot not filled by a returning player
      offseason  how far the rating moved once offseason results were added
    A slot's share is a fifth of the region mean plus that player's value."""
    doc = json.load(open(os.path.join(ROOT, "data", f"preseason_{year}.json"), encoding="utf-8"))
    rows = []
    for org, t in doc["teams"].items():
        share = t["region_mean"] / 5.0
        ret = [p for p in t["players"] if p["status"] == "returning"]
        oth = [p for p in t["players"] if p["status"] != "returning"]
        prev = sum(share + p["value"] for p in ret)
        rost = sum(share + p["value"] for p in oth) + (5 - len(t["players"])) * share
        off = t.get("offseason_effect", 0.0)
        resid = t.get("rating_no_offseason", t["rating"]) - t["prior"]
        if ret:
            prev += resid
        else:
            rost += resid
        r, c1, c3 = round(t["rating"], 2), round(prev, 2), round(off, 2)
        c2 = round(r - c1 - c3, 2)
        if len(ret) == 5:           # nobody new: rounding leftovers stay with the carried score
            c1, c2 = round(r - c3, 2), 0.0
        assert abs(c2 - rost) < 0.03, (org, c2, rost)
        rows.append({"org": org, "name": t["name"], "region": t["region"], "rating": t["rating"],
                     "rank": t["rank"], "returning": len(ret), "prev_year": c1, "roster": c2,
                     "offseason": c3, "offseason_maps": t.get("offseason_maps", 0)})
    rows.sort(key=lambda x: x["rank"])
    from datetime import date
    with open(SNAPSHOT, "w", encoding="utf-8") as fh:
        json.dump({"as_of": date.today().isoformat(), "source": f"data/preseason_{year}.json",
                   "teams": rows}, fh, ensure_ascii=False, indent=1)
    return rows


@article_preseason_rankings_bp.route("/")
def article_preseason_rankings():
    return PAGE_HTML.replace("__TIERS__", _tiers_html())


if __name__ == "__main__":
    for r in freeze_snapshot():
        print(f"{r['rank']:2d} {r['org']:5s} {r['rating']:+6.2f} = {r['prev_year']:+6.2f} "
              f"{r['roster']:+6.2f} {r['offseason']:+6.2f}  ({r['returning']} returning)")
