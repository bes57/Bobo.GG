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
    ("Offseason performance",           "offseason"),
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


def _five_html(t):
    """The starting five: headshot with the name underneath."""
    five = t.get("five") or []
    if not five:
        return ""
    cells = []
    for p in five:
        alias = escape(p["alias"], quote=True)
        initial = escape(p["alias"][:1].upper(), quote=True)
        # a photo that fails to load turns into the same letter tile a player
        # without a photo gets, never a broken-image icon
        pic = (f'<img class="hs" src="{escape(p["img"], quote=True)}" alt="" loading="lazy" data-i="{initial}" '
               f'onerror="var s=document.createElement(\'span\');s.className=\'hs hs-none\';s.textContent=this.dataset.i;this.replaceWith(s)">'
               if p.get("img") else f'<span class="hs hs-none">{initial}</span>')
        cells.append(f'<div class="pl">{pic}<span class="pn">{alias}</span></div>')
    return f'<div class="five">{"".join(cells)}</div>'


def _moves_html(t):
    """Who came in and who left; sits under the Roster changes bubble."""
    def names(items, key):
        return ", ".join(escape(x["alias"]) + (f' <span class="mvo">({escape(x[key])})</span>' if x.get(key) else "")
                         for x in items)
    moves = ""
    if t.get("in"):
        moves += f'<div class="mv"><span class="mvl">In</span><span class="mvt">{names(t["in"], "from")}</span></div>'
    if t.get("out"):
        moves += f'<div class="mv"><span class="mvl">Out</span><span class="mvt">{names(t["out"], "to")}</span></div>'
    return f'<div class="moves">{moves}</div>' if moves else ""


def _note_html(by_org):
    """The note above the ranked list. Its example numbers are read from the
    same frozen snapshot as the list, so the two cannot drift apart."""
    v = lambda org, key: _fmt(by_org[org][key]) if org in by_org else ""
    return f"""      <p>Below is the complete BenPom ranking of every team competing in Kickoff 2027, with a breakdown of how those scores came to be. A quick note on the breakdowns:</p>

      <ul class="notes">
        <li>A rating of 0.00 is an average team. The three numbers under each team add up to its rating, so each one is the part of the rating that comes from that source.</li>
        <li>Previous year x roster retention: the part carried over from last season by the players who stayed. It is naturally lower for teams that kept fewer players, since fewer players are carrying anything over. 100T kept all five and get {v("100T", "prev_year")}; SEN kept one (JohnQT) and get {v("SEN", "prev_year")}. Who stayed matters as much as how many. Gen.G only kept two players (Karon and t3xture), but the model rates t3xture very highly, so Gen.G get {v("GEN", "prev_year")}, more than BBL ({v("BBL", "prev_year")}), who kept three.</li>
        <li>Roster changes: the part of the rating that comes from the new players. It is not a comparison against the players they replaced. LOUD get {v("LOUD", "roster")} from the three of their five who are new. That says nothing about what they lost in Lukxo and Erde (a lot).</li>
        <li>Offseason performance: how much the rating moved once offseason results were added. Teams that didn&rsquo;t play an offseason event can still move a little, because teams in a region are tied together by last season&rsquo;s results: when the teams you played move, you move slightly with them. PRX didn&rsquo;t play one and still moved by {v("PRX", "offseason")}.</li>
      </ul>
"""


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
    # in-region rank, for the region filter
    seen = {}
    for t in teams:
        seen[t["region"]] = seen.get(t["region"], 0) + 1
        t["rrank"] = seen[t["region"]]
    # the same control sits above the tier list and above the ranked list; the two stay in step
    rfilter = ('      <div class="rfilter">'
               + '<button type="button" class="rf on" data-r="all">All</button>'
               + "".join(f'<button type="button" class="rf" data-r="{r}">{lab}</button>'
                         for r, lab in (("Americas", "Americas"), ("EMEA", "EMEA"), ("Pacific", "Pacific"), ("CN", "China")))
               + '</div>')
    out = ['      <hr class="secbreak">', rfilter, '      <div class="tiers">']
    for letter, cls, _, rng in TIERS:
        out.append('        <div class="tier">')
        out.append(f'          <div class="tier-head {cls}"><div class="tier-letter">{letter}</div>'
                   f'<div class="tier-range">{rng}</div></div>')
        out.append('          <div class="tier-teams">')
        for t in buckets[letter]:
            org, name = t["org"], escape(t["name"], quote=True)
            sign = "+" if t["rating"] >= 0 else "&minus;"
            out.append(
                f'            <a class="chip" href="#rank-{t["rank"]}" data-region="{t["region"]}" '
                f'data-rank="{t["rank"]}" data-rrank="{t["rrank"]}" '
                f'title="{name} &middot; {sign}{abs(t["rating"]):.2f}">'
                f'<span class="rk">#{t["rank"]}</span>'
                f'<img src="/static/logos/{quote(org)}.png" alt="{name}" loading="lazy"></a>')
        out.append('          </div>')
        out.append('        </div>')
    out.append('      </div>')
    out.append('      <hr class="secbreak">')
    out.append(_note_html({t["org"]: t for t in teams}))
    out.append(rfilter)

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
            f'        <div class="rrow" id="rank-{t["rank"]}" data-region="{t["region"]}" '
            f'data-rank="{t["rank"]}" data-rrank="{t["rrank"]}">'
            f'<div class="rtop"><span class="rnum {tier_of[org]}">{t["rank"]}</span>'
            f'<img class="rlogo" src="/static/logos/{quote(org)}.png" alt="" loading="lazy">'
            f'<a class="rname" href="/team/{quote(org)}" target="_blank" rel="noopener">{name}</a>'
            f'<span class="rrating">{_fmt(t["rating"])}</span></div>'
            f'<div class="parts">{parts}{_moves_html(t)}</div>{_five_html(t)}</div>')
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
  .cover { width:100%; border-radius:16px; overflow:hidden; margin-bottom:14px; }
  .cover-caption { font-size:min(.72rem, 1.24vw); color:var(--soft); font-weight:300; font-style:italic; margin-bottom:48px; text-align:center; white-space:nowrap; }
  .cover img { width:100%; height:auto; display:block; }
  .content p { font-size:1rem; font-weight:300; line-height:1.8; color:var(--ink); margin-bottom:24px; }
  .content .xlink { color:#7c4dd6; font-weight:500; text-decoration:underline;
                    text-decoration-thickness:1px; text-underline-offset:2px; }
  .content .xlink:hover { color:#5b21b6; }
  .content ul.notes { margin:0 0 24px; padding-left:22px; }
  .content p.outro { margin:34px 0 0; }
  .content ul.notes li { font-size:1rem; font-weight:300; line-height:1.8; color:var(--ink); margin-bottom:12px; }

  .content .secbreak { border:0; border-top:1px solid var(--ink); margin:44px 0 40px; }
  /* Region filter: All, or one region with its own 1..N ranking */
  .rfilter { display:flex; justify-content:center; flex-wrap:wrap; gap:8px; margin:0 0 22px; }
  .rf { font-family:'Plus Jakarta Sans',sans-serif; font-size:.84rem; font-weight:800; color:#6f6283; background:#fff;
        border:1px solid #e6deee; border-radius:999px; padding:8px 18px; cursor:pointer; transition:background .15s, color .15s, border-color .15s; }
  .rf:hover { color:var(--ink); border-color:#cfc2e2; }
  .rf.on { background:var(--ink); color:#fff; border-color:var(--ink); }
  .rf.on[data-r="Americas"] { background:rgba(234,88,12,.13); color:#c2410c; border-color:#ea580c; }
  .rf.on[data-r="EMEA"]     { background:rgba(22,163,74,.13); color:#15803d; border-color:#16a34a; }
  .rf.on[data-r="Pacific"]  { background:rgba(37,99,235,.13); color:#1d4ed8; border-color:#2563eb; }
  .rf.on[data-r="CN"]       { background:rgba(219,39,119,.13); color:#be185d; border-color:#db2777; }
  .chip[hidden], .rrow[hidden] { display:none !important; }
  /* Tier list: one flat row per tier, 13 logos across, wider than the text
     column so the whole list fits on one screen */
  .tiers { position:relative; left:50%; transform:translateX(-50%);
           width:min(1120px, calc(100vw - 64px));
           background:#fff; border:1px solid #e6deee; border-radius:12px; overflow:hidden;
           margin:0; box-shadow:0 4px 24px #0000000a; }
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
  .tier-teams { display:grid; grid-template-columns:repeat(13,1fr); gap:6px; padding:8px 10px; align-content:start; }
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
           margin:0 0 8px; box-shadow:0 4px 24px #0000000a; }
  .rrow { padding:20px 22px 20px; border-bottom:1px solid #efe9f4; scroll-margin-top:92px; }
  .rrow:last-child { border-bottom:none; }
  .rrow.flash { animation:rowflash 1.8s ease-out; }
  @keyframes rowflash { 0% { background:#e6d8fb; } 60% { background:#f3ecfd; } 100% { background:transparent; } }
  .rtop { display:flex; align-items:center; gap:12px; margin-bottom:12px; }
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
  .moves { grid-column:1 / -1; padding:4px 0 0; display:flex; flex-direction:column; align-items:center; gap:4px; white-space:nowrap; }
  .mv { display:flex; align-items:baseline; gap:8px; font-size:.8rem; line-height:1.4; }
  .mvl { flex:0 0 auto; font-family:'Plus Jakarta Sans',sans-serif; font-size:.66rem; font-weight:800; letter-spacing:.06em;
         text-transform:uppercase; color:#8a7d9c; }
  .mvt { color:var(--ink); font-weight:400; }
  .mvo { color:#8a7d9c; }
  .five { display:flex; justify-content:center; gap:14px; margin-top:16px; }
  .pl { display:flex; flex-direction:column; align-items:center; gap:6px; width:96px; }
  .hs { width:76px; height:76px; border-radius:12px; object-fit:cover; object-position:top; background:#f3eefb; display:block; }
  .hs-none { display:flex; align-items:center; justify-content:center; font-family:'Plus Jakarta Sans',sans-serif;
             font-weight:800; font-size:1.5rem; color:#a79cb8; }
  .pn { font-family:'Plus Jakarta Sans',sans-serif; font-size:.8rem; font-weight:700; color:var(--ink); line-height:1.1;
        max-width:96px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; text-align:center; }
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
    <p class="cover-caption">The LOUD 2026 roster pictured following their Champions win; they would go on to fragment, participating in this broad shuffling of the VCT landscape for 2027</p>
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

      <p class="outro">You can explore BenPom more at its live hub within Bobo-gg. Navigate to it <a class="xlink" href="/mapelo/modern/">here</a>, or use the tab at the top of the page.</p>

    </div>
  </div>
</div>
<script>
// Tier-list logos jump to the team's row and flash it once. The jump is done
// here rather than by the #rank-N link itself so the address bar keeps no
// hash: nothing stays highlighted, and a reload does not jump back down.
(function() {
  document.querySelectorAll('.tiers a.chip').forEach(function(a) {
    a.addEventListener('click', function(ev) {
      var row = document.getElementById(a.getAttribute('href').slice(1));
      if (!row) return;
      ev.preventDefault();
      row.scrollIntoView({ behavior: 'smooth', block: 'start' });
      row.classList.remove('flash');
      void row.offsetWidth;                 // restart the animation on a repeat click
      row.classList.add('flash');
    });
  });
  document.querySelectorAll('.rrow').forEach(function(r) {
    r.addEventListener('animationend', function() { r.classList.remove('flash'); });
  });
  if (location.hash.indexOf('#rank-') === 0 && history.replaceState) {
    history.replaceState(null, '', location.pathname + location.search);
  }
})();

// Region filter. "All" shows the overall ranking; a region shows only its
// teams, renumbered 1..N. Teams that stay slide from where they were to where
// they land (first/last/invert/play); teams that come in fade up.
(function() {
  var btns  = Array.prototype.slice.call(document.querySelectorAll('.rfilter .rf'));
  var items = Array.prototype.slice.call(document.querySelectorAll('.tiers a.chip, .rlist .rrow'));
  if (!btns.length || !items.length) return;
  var calm = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var current = 'all', timer = null;

  function setRank(el, region) {
    var n = region === 'all' ? el.getAttribute('data-rank') : el.getAttribute('data-rrank');
    var k = el.querySelector('.rk'), r = el.querySelector('.rnum');
    if (k) k.textContent = '#' + n;
    if (r) r.textContent = n;
  }

  function apply(region, anchor) {
    var vh = window.innerHeight, first = new Map();
    var a0 = anchor ? anchor.getBoundingClientRect().top : 0;
    items.forEach(function(el) {
      el.style.transition = 'none'; el.style.transform = ''; el.style.opacity = '';
      if (!el.hidden) first.set(el, el.getBoundingClientRect());
    });
    items.forEach(function(el) {
      var show = region === 'all' || el.getAttribute('data-region') === region;
      el.hidden = !show;
      if (show) setRank(el, region);
    });
    // the tier list above changes height: keep the button that was clicked under the cursor
    if (anchor) {
      var shift = anchor.getBoundingClientRect().top - a0;
      if (shift) window.scrollBy({ top: shift, left: 0, behavior: 'instant' });
    }
    if (calm) { items.forEach(function(el) { el.style.transition = ''; }); return; }
    var moving = [];
    items.forEach(function(el) {
      if (el.hidden) return;
      var last = el.getBoundingClientRect();
      if (last.bottom < -80 || last.top > vh + 80) return;            // lands off screen: nothing to show
      var f = first.get(el);
      var wasNear = f && f.bottom > -vh && f.top < 2 * vh;
      if (wasNear) {
        var dx = f.left - last.left, dy = f.top - last.top;
        if (!dx && !dy) return;
        el.style.transform = 'translate(' + dx + 'px,' + dy + 'px)';
      } else {
        el.style.opacity = '0'; el.style.transform = 'translateY(12px)';
      }
      moving.push(el);
    });
    void document.body.offsetWidth;                                     // commit the starting positions
    moving.forEach(function(el) {
      el.style.transition = 'transform .3s cubic-bezier(.2,.7,.2,1), opacity .24s ease';
      el.style.transform = ''; el.style.opacity = '';
    });
    clearTimeout(timer);
    timer = setTimeout(function() {
      items.forEach(function(el) { el.style.transition = ''; el.style.transform = ''; el.style.opacity = ''; });
    }, 380);
  }

  // The tier list is a fixed stencil: every tier keeps the height it has with
  // all 48 teams in it, however few (or none) are showing. Worked out from the
  // grid itself, so it holds at any width and in any filter state.
  function lockStencil() {
    document.querySelectorAll('.tiers .tier').forEach(function(tier) {
      var tt = tier.querySelector('.tier-teams');
      if (!tt) return;
      var cs = getComputedStyle(tt), cols = cs.gridTemplateColumns.split(' ').filter(Boolean);
      var w = parseFloat(cols[0]) || 0, gap = parseFloat(cs.rowGap) || 0;
      var rows = Math.max(1, Math.ceil(tt.querySelectorAll('.chip').length / Math.max(cols.length, 1)));
      var edge = getComputedStyle(tier);
      tier.style.minHeight = (rows * w + (rows - 1) * gap + parseFloat(cs.paddingTop) + parseFloat(cs.paddingBottom)
                              + parseFloat(edge.borderTopWidth) + parseFloat(edge.borderBottomWidth)) + 'px';
    });
  }
  lockStencil();
  window.addEventListener('resize', lockStencil);
  window.addEventListener('load', lockStencil);

  btns.forEach(function(b) {
    b.addEventListener('click', function() {
      var r = b.getAttribute('data-r');
      if (r === current) return;
      current = r;
      btns.forEach(function(x) { x.classList.toggle('on', x.getAttribute('data-r') === r); });
      apply(r, b);
    });
  });
})();
</script>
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
    try:
        shots = json.load(open(os.path.join(ROOT, "data", "headshots.json"), encoding="utf-8"))
    except Exception:
        shots = {}
    now_at = {p["url"]: o for o, tt in doc["teams"].items() for p in tt["players"]}
    same = lambda tag, o: str(tag or "").replace(".", "").upper() == o.replace(".", "").upper()

    def lineup(org, t):
        """Starting five with headshots, who came in (and from where), who left (and to where)."""
        five, ins = [], []
        for p in t["players"]:
            new = p["status"] != "returning"
            five.append({"alias": p["alias"], "img": shots.get(p["url"]) or shots.get(p["alias"]) or "", "new": new})
            if not new:
                continue
            origin = p.get("from") if p["status"] == "incoming" else (p.get("t2") or {}).get("team")
            if origin and same(origin, org):
                origin = None                      # no earlier team on file (e.g. only offseason events for this one)
                if p["status"] == "no_history":
                    continue                       # came up with this same team from Challengers: not a signing
            if p["status"] == "no_history" and not origin and "departed" not in t:
                continue                           # open team with nothing on file for him: cannot call it a move
            ins.append({"alias": p["alias"], "from": origin or ""})
        outs = [{"alias": d["alias"], "to": now_at.get(d["url"], "")} for d in t.get("departed", [])]
        return five, ins, outs

    rows = []
    # the model spreads each team's player-built distance from its region level by this
    # factor before the solve (BuildPreseasonRatings.PRIOR_SPREAD); the breakdown uses the
    # same spread values so the three parts still add up to the rating
    spread = float((doc.get("params") or {}).get("PRIOR_SPREAD", 1.0))
    centre = doc.get("prior_centre") or {}
    for org, t in doc["teams"].items():
        # a slot's baseline: a fifth of the region's starting level, less a fifth of the
        # region-wide average of the player-built distances (the model centres those)
        share = (t["region_mean"] - spread * centre.get(t["region"], 0.0)) / 5.0
        ret = [p for p in t["players"] if p["status"] == "returning"]
        oth = [p for p in t["players"] if p["status"] != "returning"]
        prev = sum(share + spread * p["value"] for p in ret)
        rost = sum(share + spread * p["value"] for p in oth) + (5 - len(t["players"])) * share
        # an open slot on a team that is not an established partner is valued as a T2 player
        if len(t["players"]) < 5 and not (t.get("partner") and t.get("last_rating") is not None):
            rost += spread * (5 - len(t["players"])) * float(doc.get("t2_top_offset", -2.5)) / 5.0
        off = t.get("offseason_effect", 0.0)
        resid = t.get("rating_no_offseason", t["rating"]) - t["prior"]
        # the charge for stars who walked out belongs with what last year's roster carries over
        prev += spread * (t.get("star_loss") or {}).get("value", 0.0)
        if ret:
            prev += resid
        else:
            rost += resid
        r, c1, c3 = round(t["rating"], 2), round(prev, 2), round(off, 2)
        c2 = round(r - c1 - c3, 2)
        if len(ret) == 5:           # nobody new: rounding leftovers stay with the carried score
            c1, c2 = round(r - c3, 2), 0.0
        assert abs(c2 - rost) < 0.03, (org, c2, rost)
        five, ins, outs = lineup(org, t)
        rows.append({"org": org, "name": t["name"], "region": t["region"], "rating": t["rating"],
                     "rank": t["rank"], "returning": len(ret), "prev_year": c1, "roster": c2,
                     "offseason": c3, "offseason_maps": t.get("offseason_maps", 0),
                     "five": five, "in": ins, "out": outs})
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
