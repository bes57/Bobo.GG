"""
BuildPreseasonRatings.py — preseason BenPom priors for the new season.

Run once per offseason (and again whenever rosters / offseason results move):

    python3 scrapers/BuildPreseasonRatings.py --scrape-rosters   # refresh rosters from VLR
    python3 scrapers/BuildPreseasonRatings.py                    # rebuild priors + ratings

What it produces
  data/rosters_<year>.json    season-opening five per team (from VLR team pages)
  data/preseason_<year>.json  per-team player-sum prior, roster overlap of every
                              offseason match, model constants, and (after the
                              timeline solve) the preseason rating + breakdown.

The model (KenPom-shaped: baseline + personnel, calibrated on past seasons)
---------------------------------------------------------------------------
The preseason rating is ONE Massey solve, done by BuildRatingTimeline's
V6Solver as the season's day-0 solve. Four things feed it:

 1. Last season's games, each weighted by ROSTER OVERLAP: the share of the
    five who played that match who are still on the team, and each shifted
    for WHO LEFT (the stayers' individual value at K_Z; see build_priors). (v6's old
    year-boundary continuity compared against the last *registered* event's
    roster, which for ~10 teams a year was an offseason event already played
    by the new roster — continuity read 1.0 for a rebuilt team.)

 2. Offseason games (RBHG, SEN City, Project Blender, Radiant, the Kickoff
    qualifiers, ...) at OFFSEASON_WEIGHT, again scaled by how much of the
    season roster actually played them. They enter the solve as games dated
    on the preseason day, so they never touch last season's ratings.

 3. A per-team PLAYER-SUM PRIOR worth PRIOR_K maps, fading by half every
    PRIOR_HALF_LIFE maps the team plays in the new season:

        prior = region_mean
              + sum over the five of
                  A_TEAM * (old team's rating - its region mean) / 5
                + K_Z    * (player's individual number vs his teammates, shrunk;
                            damage per round since 2026-12-30, see INDIVIDUAL_MEASURE)
              (a player with no rated history who played Challengers the
               year before is valued from that line — a level plus the same
               individual term, read off his T2 team; see T2 PLAYERS by the
               constants. With no Challengers line either he counts ROOKIE on
               a partner team and one fifth of T2_TOP_OFFSET on an open team.)

    A player's RECORD is last season proper, up to its Champions final
    (SEASON_RECORD_ONLY, 2026-12-30). What he has played since for the team
    he just joined does not make him a returning member and gives him no
    share of what that team did before he arrived; it is read as a direct
    comparison with team-mates whose value is known (OFFSEASON_DIRECT). The
    same cut defines the five a team finished last season with, so who left
    (and the star-loss charge, read on last season's numbers) is counted
    against the roster that actually played the season.

 4. A T2 BASELINE for sides the solve has never rated. Its default prior for
    an unknown side is 0 — an average partner team — so a qualifier run
    through thirty unknowns would read as beating thirty mid-table
    franchises. Instead:
      * an open-qualifier team's unknown players, and ex-partner sides now in
        the open circuit, sit at region_mean + T2_TOP_OFFSET. That number is
        measured: the 13 T2 sides in the 2026 Stage 2 play-ins closed the
        year at a mean of -2.44 against their region's mean.
      * the unrated open-bracket field sits at region_mean + filler_offset,
        ONE number for all regions that finalize() fits so those sides'
        solved ratings average their own prior (unweighted — weighting by
        maps played weights the sides that kept winning and drags it up).
    Only the filler level floats; everything it is measured against is
    pinned. Letting the open teams' or ex-partners' priors move with it, or
    fitting it per region, leaves the T2 pool free to drift as a block
    (tried: it ran away to +10 in Pacific, whose qualifiers barely touch a
    rated side).
    An unrated side's prior is worth AUX_PRIOR_K maps (3), not PRIOR_K: it is
    a statement about "some side from that region", not about five players.

Calibration (season openers 2024/2025/2026, 140 team-seasons, 284 Kickoff
series; see the write-up in data/preseason_<year>.json["calibration"]):
  - regression of first-half strength on returning/incoming/rookie parts gave
    A_TEAM 0.74, K_Z 4.4, ROOKIE -0.31; an incoming veteran's old-team share
    was worth as much as a returner's (0.94 +/- 0.41 vs 0.85 +/- 0.12), i.e.
    no measurable "transfer discount".
  - leave-one-year-out, the player-sum prior alone cut Kickoff log-loss
    0.6937 -> 0.6658 vs the deployed solve at season start (90% CI of the
    difference -49..-8 millinats) and lifted correlation with first-half
    strength 0.47 -> 0.51.
  - offseason weight: x0 and x2+ were both worse than x0.5-x1.
  - prior strength/half-life: flat between 6-24 maps / 6-24 maps; 12/12.
The constants below are deliberately round — three seasons cannot tell 0.74
from 0.75.
"""

import glob, os, sys, json, re, time, math
from collections import defaultdict
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scrapers"))
import MoreTestingMaybeFiles as MTF

DATA_DIR = os.path.join(ROOT, "data")

# ── model constants ───────────────────────────────────────────────────────────
A_TEAM           = 0.75   # share of (old team rating - region mean) a player carries, /5
K_Z              = 10.0   # rating points per 1.00 of the individual number above teammates.
                          # 10 since 2026-12-30 (8 before), measured on the season chain walked
                          # forward over 2024-26 (1,835 series, each arm's own monthly-refit
                          # probability scale, ranges resample team-seasons): 10 vs 8 is -0.5
                          # millinats [-0.8, -0.2] alone and -0.55 [-1.0, -0.1] inside the final
                          # settings, better in all three seasons; and on the damage number an
                          # independent sample of 335 roster changes puts the weight at 11.3
                          # [5.5, 16.5]. 12+ keeps helping log-loss a little but spreads the
                          # preseason ratings wider than first-half strength supports.
                          # History of the constant (VLR-rating number, Kickoff only):
                          # Regression says 4.4 +/- 2.2; 8 is the top of that range and
                          # scored marginally better on Kickoff series (0.6655 vs 0.6672).
                          # Raised from 4.5 on 2026-12-27: teams that lost one of their
                          # top-2 producers ran 1.1 +/- 0.6 below the 4.5 model.
Z_SHRINK_MAPS    = 10.0   # z reliability = n / (n + this)
MIN_PLAYER_MAPS  = 5      # fewer season maps than this = "no record" (3 until 2026-12-30: one series
                          # after a late call-up made a player a member of his new team; 5 is
                          # -0.2 millinats [-0.4, -0.1]). With THIN_RECORD_MAPS the step is soft.
CROSS_REGION_CREDIT = 0.0 # 0 since 2026-12-30 (was 1.0, the owner's call on 2026-12-27 "unless the data
                          # disagrees"). On the season chain the data does disagree, a little and in
                          # every season: 0 vs 1 is -0.40 millinats [-0.6, -0.2] (-0.3 / -0.2 / -0.7),
                          # 0.5 sits halfway, and squared error vs first-half strength agrees
                          # (-0.06 [-0.13, -0.01]). What follows is the 2026-12-27 note.
                          # share of the gap between two regions' levels that a
                          # cross-region signing carries (0 = standing relative to
                          # his old region only). Set to 1 on 2026-12-27 as a stated
                          # assumption, not a finding: three seasons hold 14 such
                          # signings and cannot tell 0 from 1 (free estimate
                          # -1.08 +/- 1.49; full credit scored 0.512 vs 0.516 overall
                          # and +0.34 [-0.24, +1.03] squared error on those 14 teams).
ROOKIE           = -0.3   # no-history player on a partner team, when there are no
                          # Challengers stats for him either (see T2 PLAYERS)
T2_TOP_OFFSET    = -2.5   # a qualifier-winning T2 side vs its region's partner mean.
                          # Measured, not guessed: the 13 T2 sides that reached the
                          # 2026 Stage 2 play-ins closed that year at a mean of
                          # -2.44 (median -3.00) against their region's mean.
FILLER_SEED      = -6.0   # seed for the open-bracket filler level; finalize()
                          # re-estimates it from results (see T2 BASELINE)
T2_EB_ITERS      = 40
FILLER_MIN_SIDES = 8      # fewer unrated offseason sides than this: keep FILLER_SEED, don't estimate
# ── T2 PLAYERS: a no-history player who played Challengers the year before ───
# is valued from his own line there instead of the flat number:
#       level + K_Z * (his T2 rating above his T2 teammates, shrunk by rounds)
# Same individual term as a VCT player's, read off his T2 team. Backtest
# (2026-12-29; 146 such players on the 2024-26 season openers, 263 scraped
# Challengers events):
#   - who stood out: team-level coefficient 9.8, 90% [3.7, 16.8], on top of
#     the levels; significant on established teams (8.9) and new orgs (7.7)
#     separately; shuffling the standouts among the same players beat the real
#     thing on squared error in 3% of 300 shuffles.
#   - level: T2 rookies signed by ESTABLISHED teams ran +0.60 [0.25, 0.96] a
#     head above the flat -0.3, robust to the team's rating and last season
#     (the old -0.3 was fit on a pool that was 38% CN players with no
#     history on file, who sit at -0.4). Best fit is a level near +0.2;
#     T2_LEVEL_ESTABLISHED is set lower on purpose — teams with 3+ such
#     rookies missed by anything from -4.6 to +6.5.
#   - new orgs / open teams: no level change supported (-0.02 [-0.35, 0.31]).
#   - raw T2 rating, league-strength-adjusted rating, K/D and the T2 team's
#     own strength added nothing once the standout was in.
# Whole model, Kickoff series at day 0: log-loss 0.6589 -> 0.6486, 90%
# [-18, -3] millinats; favourite won 58.5% -> 64.4%; squared error vs
# first-half strength -0.56 [-0.95, -0.17]. Walk-forward through the first
# half (938 series): -3.5 [-6, -1], better in all three seasons.
T2_LEVEL_ESTABLISHED = -0.08  # level for a T2-known rookie on an established partner team
T2_LEVEL_NEW         = -0.54  # ... on an open team or an org new to the board (= T2_TOP_OFFSET/5,
                              # less the 0.04 an average such player's standout adds back)
T2_SHRINK_ROUNDS     = 220.0  # standout reliability = rounds / (rounds + this); ~10 maps, as Z_SHRINK_MAPS
STAR_LOSS_WEIGHT     = 20.0   # EXTRA charge when a star walks out, on top of the straight-line
STAR_LOSS_BAR        = 0.05   # one: prior -= WEIGHT x sum over last season's final five who left of
                              # (shrunk individual value above BAR). 0 = off.
                              # ON at the owner's call (2026-12-29): he judges the board without it
                              # wrong (LOUD, MIBR too high, PRX too low). It is NOT a backtest win —
                              # the evidence is weak and mixed; keep that distinction when asked.
                              # Effect: LOUD 4th -> 5th, MIBR 10th -> 13th, PRX 11th -> 8th, M8 7th -> 17th.
                              # Against what the model misses the
                              # term is -17.3, 90% [-31.6, -2.3] (25 teams), but by season -41 / -8 /
                              # -2; Kickoff log-loss +1.1 millinats [-2, +4] (no better), rest of the
                              # first half -1.2 [-2, -0]; weights chosen on held-out seasons are
                              # unstable (0 / 30 / 20) and show no held-out gain. The three elite
                              # cases behind it: LOUD 2024 and LEV 2025 after aspas left (-2.3 each),
                              # EG 2024 after Demon1 left (-2.9).
INDIVIDUAL_MEASURE   = "adr"  # what a player's individual number is built from: "adr" = damage per round
                              # minus his own five's on the map; "rating" = VLR rating (the model before
                              # 2026-12-30). VLR rating mixes firepower with staying alive, and only the
                              # firepower travels with the player. Evidence, nothing tuned (same weight
                              # K_Z, spread matched by DAMAGE_SCALE): season openers 2024-26, Kickoff
                              # log-loss -3.7 millinats, team-resampled 90% [-6.4, -1.0]; squared error vs
                              # first-half strength -0.22 [-0.38, -0.07]; the 654 first-half series AFTER
                              # Kickoff -1.3 [-2.0, -0.6], all three seasons. ACS and kills per round do
                              # the same; KAST +6.2, fewer deaths +10.7, assists +9.7 (all worse).
                              # Independent sample, 335 roster changes 2023-26: with both numbers in one
                              # regression of the new five's results, damage +22.3 [14.9, 30.5] and
                              # rating -12.9 [-21.0, -6.5]; same on the 202 mid-season changes that do
                              # not overlap the openers (+17.2 [5.2, 28.3] vs -11.8 [-21.5, -1.7]);
                              # damage ahead of rating in all four years, for the departing player too.
                              # Used in the prior AND the who-left shift. The star-loss charge is left on
                              # the VLR-rating number exactly as the owner set it (moving it to damage
                              # lost the gain on later matches: +0.1 [-1.0, +1.1]).
STATLESS_ROWS        = True   # a map counts toward a player's record (which team he played for, how
                              # many maps) whether or not VLR published numbers for it, and where there
                              # is no damage or rating his individual number is read off combat score.
                              # VLR has NO rating or damage for Chinese events (league, Kickoff, EVO,
                              # Ascension: combat score and K/D/A only) and none for Masters Shanghai
                              # 2024; until 2026-12-30 those rows were dropped outright, so 31-78% of
                              # every CN five's maps were invisible: 39 of the 60 CN players of 2025
                              # read "no record", a team that kept its five read continuity 0.
T2_STATLESS          = False  # the same fallback for Challengers lines that VLR has no rating for
                              # (China's Ascension and national tournaments); False = no line for them
                              # Tested 2026-12-30 and left off: +0.5 millinats [-0.1, +1.1] (Global
                              # Esports 2025 signed two stars of China's second tier and opened 2.8
                              # points too high). A standout there is not worth one elsewhere.
THIN_RECORD_MAPS     = 10.0   # a player with a Challengers line AND a short VCT record (a late call-up,
                              # a play-in exit) is valued n / (n + this) on the record and the rest on
                              # his Challengers line. None = the record alone once it has
                              # MIN_PLAYER_MAPS maps.
STAR_LOSS_SCALE      = None   # "continuity": the star-loss charge is scaled by the share of the five
                              # that stayed (the charge corrects what the stayers' team shares still
                              # carry of the star; a team that kept nobody carries nothing of him).
ALIAS_MIN_SHARED     = 0      # 4 = a side outside the board whose last five shares four players with a
                              # board team's opening five IS that team under another name (Giants ->
                              # GIANTX 2024, Sin Prisa Gaming -> Nongshim 2025, SLT Seongnam -> VARREL
                              # 2026, Rare Atom's five -> JD Gaming 2024) and its results are carried
                              # as the board team's. 0 = off. Built and tested 2026-12-30, left OFF:
                              # +0.7 to +0.9 millinats worse. GIANTX 2024 and VARREL 2026 both opened
                              # higher on the old name's results and then lost their first six and
                              # eight series; four such teams in three seasons is too few to say the
                              # idea is wrong, but nothing supports switching it on.
ACS_SCALE            = 0.0035261  # rating points per 1 combat score above team-mates: DAMAGE_SCALE x 0.6067,
                              # the slope of (damage above team-mates) on (combat score above
                              # team-mates) over the 64,050 map rows that have both (correlation 0.964)
DAMAGE_SCALE         = 0.0058119  # rating points per 1 ADR above teammates: makes the damage number's
                              # spread over rostered players equal the rating number's (474 players,
                              # 2024-26), so K_Z keeps its meaning
PRIOR_SPREAD         = 1.75   # the prior's distance from its region's starting level is multiplied by
                              # this before it enters the solve. WHY: the player values are fitted to
                              # what teams go on to do, so the prior is on a TRUE-STRENGTH scale (slope
                              # of first-half strength on the day-0 rating: 1.02 [0.86, 1.18]). In-season
                              # BenPom ratings are not: they are spread ~1.5x wider than what follows
                              # (slope of rest-of-season strength on the mid-season rating: 0.67
                              # [0.56, 0.79]; plain v6 0.59), and the site's probability scale is fitted
                              # to that wider spread. Feeding a true-scale anchor into a wide-scale
                              # system made every early-season probability too timid (Kickoff: the
                              # scale that fitted best was 1.52x the site's, [1.26, 1.88]). Putting the
                              # anchor on the in-season scale fixes it at the source: Kickoff best
                              # scale 1.13 [0.93, 1.38], favourites stated 63.2% and won 64.4%.
                              # Evidence, season chain 2024-26, 1,835 series, team-resampled ranges:
                              # x1.5 -2.4 millinats [-3.1, -1.5], x1.75 -3.1 [-4.3, -1.8], x2.0 -3.6
                              # [-5.1, -1.9] vs x1.0; choosing it on earlier seasons and scoring the
                              # next: fit 2024 -> x1.75 -> 2025 -4.3; fit 2024-25 -> x2.5 -> 2026 -4.6.
                              # 1.75 is where the day-0 slope (0.70) meets the in-season one; larger
                              # values keep helping 2025-26 but hurt 2024, whose anchor was weakest.
SEASON_RECORD_ONLY   = True   # a player's old-team share, and whether he counts as "returning" or as
                              # having a record at all, come from the maps he played in last season
                              # PROPER (up to its Champions final). What he played after it, in the
                              # offseason, still feeds his individual number but no longer makes him a
                              # member of the team he just joined. Before 2026-12-30 a signing who had
                              # played one offseason event for his new team was "returning" and
                              # inherited a fifth of that team's old strength (C9 opened 2024 without
                              # leaf, Zellsis and yay and was rated an intact five). The same cut
                              # defines last season's closing five, so who left — and the star-loss
                              # charge — is read against the roster that actually finished the season.
STAR_LOSS_SEASON_ONLY = True  # the star-loss charge reads a departed player's number from last season
                              # proper too — not from what he has since done for his next team
OFFSEASON_DIRECT     = True   # ... and what such a signing DID play for his new team in the offseason is
                              # read as a direct comparison with team-mates whose value is known:
                              #   on each map,  mean(value of the known team-mates)
                              #                 + K_Z x (his damage number - theirs)
                              # averaged over his offseason maps and trusted n / (n + Z_SHRINK_MAPS)
                              # against his no-record value (Challengers line, or the flat number).
                              # Needs two team-mates with a record on the map.
DIRECT_SHRINK_MAPS   = None   # reliability constant for that comparison; None = Z_SHRINK_MAPS
LINEUP_FOLLOW        = True   # the rating follows the five a team actually fields: when a team has
                              # played LINEUP_CONFIRM matches in a row with a new five, its anchor
                              # moves by the value of who came in minus who went out, and its earlier
                              # results count by the share of that match's five still playing (see
                              # LineupFollower). False = everything stays on the opening five.
                              # On since 2026-12-30 at the owner's request ("build out the mid-season
                              # roster changes"). Honest evidence, season chain 2024-26, 249 changes of
                              # five: -0.4 millinats [-1.9, +1.0] overall, -2.8 [-8.9, +3.4] on the 260
                              # series where a side has three or more new players; not statistically
                              # established, never worse in a whole season by more than 0.5. Variants
                              # that RESET the anchor at full strength (the first version) were worse
                              # (+1.1); acting after one match was worse (+0.9); requiring two changed
                              # players or three matches made no difference.
OVERLAP_POWER        = 1.0    # a carried result counts by (share of that match's five still here) ** OVERLAP_POWER
                              # on each side, and the solver takes the geometric mean of the two sides. At 1.0 a
                              # team that kept one of five keeps sqrt(0.2) = 45% of the weight of its old
                              # results (Evil Geniuses opened 2024 at +3.19 on a player-built anchor of +0.66).
                              # Tested 2026-12-30 on 1,774 series, millinats vs 1.0 [90% range] (2024/2025/2026):
                              #   0.5  +0.21 [-0.2, +0.6], Kickoff + first Masters +2.21 [+0.8, +3.7]
                              #   1.5  +0.08 [-0.3, +0.4] (-0.7/+0.6/+0.2)
                              #   2.0  +0.33 [-0.3, +0.9] (-1.1/+1.2/+0.6)   (weight proportional to who stayed)
                              #   3.0  +1.06 [ 0.0, +2.1]      4.0  +1.88 [+0.5, +3.2]
                              # A steeper discount helps 2024 and hurts 2025 and 2026. Entering each side of a
                              # carried game on its own (against the opponent's closing rating, so opponents lose
                              # nothing): -0.1 to +0.2 on log-loss and squared error against first-half strength
                              # worse by +0.26 to +0.29 [+0.01, +0.57]. Stays 1.0.
OVERLAP_LOW_POWER    = 2.0    # the same exponent for a five that kept at most one player: one of five keeps a
                              # FIFTH of the weight of its old results on the preseason day, not 45%
                              # (None = OVERLAP_POWER). Evil Geniuses 2024: +3.19 (9th) -> +2.19 (12th).
OVERLAP_LOW_FADE     = 8.0    # maps: that exponent relaxes back to OVERLAP_POWER, halving its distance every
                              # 8 maps the team plays in the new season (None = it never relaxes).
                              # The user's design (2026-12-30). Without the fade the discount helped Kickoff
                              # (-1.90 [-3.2, -0.7]) and made Stage 1 worse in all three seasons (+0.88
                              # [+0.4, +1.5]); all series -0.15 [-0.4, +0.1]. With it, on 1,774 series vs no
                              # discount (millinats [90% range], 2024/2025/2026):
                              #   all series -0.20 [-0.4, -0.1] (-0.6/+0.1/-0.2)   Kickoff -1.26 [-2.2, -0.4]
                              #   Stage 1 -0.02 [-0.2, +0.2]   first Masters -0.05   side events +0.12 [+0.1, +0.2]
                              # Fade 4 / 16 maps: all -0.15 / -0.21, Stage 1 -0.10 / +0.20. Exponent 4 with
                              # fade 8 scores -0.36 [-0.7, -0.1] (Kickoff -2.52, EG 2024 20th) but leans harder
                              # on one season; 2.0 is the value with a reason behind it (weight = share that
                              # stayed). Caveat: the Kickoff gain is mostly 2024 (Gen.G, EG); 2025 is +0.1.
# SYSTEMATIC SEARCH, 2026-12-30 (after BBL 2026: a whole five promoted from one T2 team, opened 34th, won
# Kickoff 4-0 and sat 8th in EMEA at +0.28, then went 3-6; and Nongshim 2nd after winning Santiago, then 2-4).
# The opening rating misses first-half strength by 3.0 (rmse) for a five with 4-5 no-record players against
# 2.0 for a known five, so these were tried on all 1,774 series (millinats vs final, 90% range) and DROPPED:
#   anchor held more loosely per no-record player (worth 12 / 6 / 3 maps instead of 24): +0.13 / +0.56 / +1.08,
#     Kickoff +0.9 / +2.5 / +4.6 worse; the same per player new to the team (16 / 12 / 8): +0.11 / +0.34 / +0.79;
#     a shorter anchor half-life for no-record players (9 maps): -0.11 [-0.8, +0.6]
#   Masters maps weighted x1.5 / x2: +0.29 / +0.74 (Stage 1 +1.7 / +3.3 worse: winners regress; Champions -2.5 / -4.3)
#   cross-region offsets refitted every match day: +0.1 on cross-region series; weighted to recent internationals
#     (half-life 480 / 240 / 120 days): +3.4 / +7.3 / +16.7 worse
#   a within-event form term at internationals (in-sample weight +1.55 [+0.34, +2.65]) fitted only on earlier
#     internationals: -5.8 [-16.2, +5.4] on 182 series, all of it 2024 (-23 / +6 / -1)
#   own probability scale for best-of-fives that are not grand finals (favourite stated 65%, won 56%; in-sample
#     scale 0.54 [0.18, 0.84]) fitted on earlier ones: -2.7 [-21, +15]
#   the v6 core one step either way (decay half-lives, margin power, both ridges, Champions and playoff
#     multipliers; 14 runs): nothing better; shorter decay, linear margins and no playoff multiplier are worse
# Also measured: recent form (last five series) carries a NEGATIVE weight, -0.24 [-0.43, -0.06]: the ratings
# are, if anything, slightly quick to follow results. Overall calibration by stated chance is within 2 points
# in every bucket but 60-65% (stated 62.5, won 59.0) and 70-75% (72.5 / 76.2).
LINEUP_CONFIRM       = 2      # consecutive matches a new five must play before the anchor moves
LINEUP_K             = 24.0   # maps the new anchor is worth (the preseason anchor is PRIOR_K)
LINEUP_MIN_CHANGED   = 1      # re-anchor only when at least this many of the five are new
LINEUP_SPREAD        = 1.0    # spread applied to the swap's value (None = PRIOR_SPREAD). At 1.0 a
                              # mid-season swap moves the anchor by the players' values as they are,
                              # not stretched: -0.3 millinats against 1.75, better in every season.
LINEUP_REWEIGHT      = True   # re-weight and shift the team's earlier results for the new five
LINEUP_ANCHOR        = "shift"  # what happens to the anchor at a change of five:
                              #   "reset"   new anchor = that morning's rating + the swap's value,
                              #             worth LINEUP_K maps, fading from scratch (first version)
                              #   "scaled"  the same, worth LINEUP_K x (players changed / 5)
                              #   "shift"   the existing anchor moves by the swap's value and keeps
                              #             fading on its schedule
                              #   "blend"   what is left of the existing anchor (moved by the swap)
                              #             plus LINEUP_K x (players changed / 5) maps of new anchor
                              #             at that morning's rating + the swap
LINEUP_VALUE         = "record"  # how a player who comes in is valued: "record" = the preseason rules
                              # (his record is what he played BEFORE this stint; with none he is a
                              # Challengers line / flat value, blended with a direct comparison against
                              # the team-mates he has now played beside); "legacy" = the first version,
                              # in which the confirmation matches themselves made him a member who
                              # inherits the team's current standing
PRIOR_SPREAD_ABOUT   = "region"  # "region": spread each team's distance from its own region's level;
                              # "global": spread around one common level for all regions
PRIOR_CENTRE         = True   # subtract each region's mean player-built distance (over its established
                              # teams) before spreading, so the prior only redistributes strength inside
                              # a region and never moves the region's level. Without it the level crept
                              # up every season (rostered players out-rated the team-mates who were
                              # dropped, so the average prior sat above the region level: board mean
                              # +0.6 in 2024, +1.3 in 2025, +2.0 in 2026). Season chain 2024-26:
                              # -0.4 millinats [-1.1, +0.3] overall, -2.5 [-4.9, 0.0] on Kickoff and the
                              # first Masters, nothing either way on cross-region series.
REGION_CARRY         = 0.5    # share of last season's gap BETWEEN Americas, EMEA and Pacific that is
                              # carried into the new season (1 = all of it, the model before 2026-12-30).
                              # Each of the three regions' starting level is moved this far toward their
                              # common mean, in the priors AND in last season's cross-region results
                              # (BuildRatingTimeline "region_shift"), so a team's place inside its own
                              # region is untouched. Evidence, 2024-26 walk-forward: on the 159
                              # international series between the three regions every step of shrinking
                              # the carried gap lowered log-loss in all three seasons and every step of
                              # widening it raised it (x0.75 -1.8 millinats, x0.5 -3.3, x0 -5.2, x1.25
                              # +2.1); first international of the year (32 series) x0.5 -10.2, all three
                              # seasons. Fitted weight on the carried gap, with the rest of the rating
                              # free to rescale: -0.48, 90% [-2.27, +0.63]. Model-free: a pair of
                              # regions' head-to-head map margin one year against the next, 9
                              # pair-years, slope -0.22 [-0.38, +0.51]. Zero fits best but only ~2.3:1
                              # over full carry, and three seasons cannot tell 0 from 0.5; 0.5 is the
                              # fit-weighted middle (~0.4). Re-checked 2026-12-30 on the quantity this
                              # constant actually multiplies (each region's AVERAGE level among Kickoff
                              # teams vs the three-region mean, season-only Massey): carry-over into the
                              # first half +0.74 (by season +0.99/+0.55/+0.56), into the full season
                              # +0.33 (+0.44/+0.06/+0.92); squared miss of the region level is lowest at
                              # 0.75 (first half) and 0.25-0.5 (full season), and 0.5 is the best of the
                              # two combined. Win-based estimators say less, level-based say more; 0.25
                              # and 0.75 cannot be told apart from 0.5. No major-region cross-play in
                              # the 2026 offseason, so nothing newer to learn from. CN is NOT in the group: its gap has widened
                              # every year (fitted weight 2.5 [1.84, 3.24]).
REGION_CARRY_GROUP   = ("Americas", "EMEA", "Pacific")
WHO_LEFT_WEIGHT      = 1.0    # carried results shifted for who left, as a multiple of K_Z (0 = off).
                              # On the three season openers ALONE this cannot be told from nothing:
                              # Kickoff log-loss -0.7 millinats [-3, +2]; first-half map-margin squared
                              # error -0.086 [-0.262, +0.086] on 2,249 maps (better in 79% of resamples;
                              # 2024 and 2025 better, 2026 not). It is on because the mechanism is
                              # confirmed on a larger sample at exactly this weight (see WHO LEFT in
                              # build_priors) and it adds no constant. Set to 0 to drop it.
T2_TEAM_MIN_ROUNDS   = 30     # rounds in an event before a player counts toward his T2 team's average
PLAYER_WINDOW_D  = 400    # days of history behind a player's value
# HOW THE INDIVIDUAL NUMBER IS AVERAGED (owner's questions, tested 2026-12-30 on 1,774 series, millinats vs
# final, 90% range). It is the plain average over every map of the window: no recency weight, no event weight.
#   recency inside the season, a map counting 0.5 ** (age / 60, 120, 240 days): +1.22 [+0.5, +2.0],
#     +0.47 [+0.1, +0.8], +0.20 [0.0, +0.4]: the more the recent maps are favoured, the worse
#   only the player's last event: +1.79 [+0.4, +3.2] (first Masters +9.6); last two events: +0.72 [-0.1, +1.5]
#   Masters and Champions maps weighted x2 / x4: -0.07 [-0.2, +0.1] / -0.11 [-0.4, +0.2]; x0.5 / x0 (domestic
#     only): +0.06 / +0.14. International maps are at most slightly more telling; not enough to act on.
# More maps help, newer maps do not: hence the season before at half weight (INDIV_OLDER_WEIGHT) and no decay.
INDIV_INACTIVE     = False  # True: a player with no record last season but one the season before (sat out, or
                            # dropped to T2) gets that older individual number, averaged with his Challengers
                            # line if he has one. 23 of the 185 no-record players on the 2025-27 boards had
                            # 5+ rated maps from earlier seasons. On: -0.10 [-0.3, +0.1] (2025 -0.2, 2026
                            # -0.1): the right direction, not established. 2027 moves if on: AQ -1.5,
                            # YFP +0.8, CR -0.4. Off.
INDIV_OLDER_WEIGHT = 0.5  # weight of a map from the YEAR BEFORE that window in a player's individual number
                          # (0 = last season only; 1 = both seasons count map for map)
INDIV_OLDER_FADE = 8.0    # maps: the part of a team's anchor that comes from that older season ("prior_extra"
                          # in the file) fades out on its own clock, halving every 8 maps the team plays
                          # (None = it stays for as long as the anchor).
                          # ON at the owner's call, 2026-12-30, after NRG 2027 (zekken and eeiu valued on an
                          # ordinary 2026: VLR rating 1.03 each; NRG 14th -> 11th). Without the fade it was a
                          # wash: all series -0.04 [-0.4, +0.3], Kickoff -1.68 [-3.3, -0.1], Stage 2 +0.49,
                          # side events (EWC, its qualifiers, invitationals) +0.73. The fade was the owner's
                          # idea ("do some sort of decay like before"). With weight 0.5 / fade 8, on 1,774
                          # series vs last-season-only (millinats, 90% range):
                          #   all series -0.24 [-0.5, -0.0] (2024 n/a: no older season on disk, 2025 -0.1,
                          #   2026 -0.5); Kickoff -1.31, first Masters -0.44, Stage 1 -0.18, Stage 2 +0.02,
                          #   side events +0.15 (the owner: "that's fine")
                          # Weight 1.0 / fade 8: -0.36 [-0.7, 0.0], Kickoff -2.02. Fade 4 / 16 within 0.05 of 8.
                          # Caveats: the gain is essentially one season, and the opening rating's squared
                          # error against first-half strength is slightly WORSE (+0.08 [-0.03, +0.19]).
PRIOR_K          = 24.0   # prior strength in map-equivalents. Flat 6-24 in backtest
                          # (24: 0.6644, 12: 0.6672); the high end leans on the roster
                          # as it is now over results earned by players who have left.
PRIOR_HALF_LIFE  = 18.0   # maps played in the new season per halving of the prior. 18 since
                          # 2026-12-30 (12 before). Season chain 2024-26: fading FASTER is clearly
                          # worse (6 maps: +0.8 to +1.6 millinats, every season); 18 vs 12 is -0.5
                          # [-1.2, +0.1] inside the final settings and was the pick of both
                          # era-transfer fits; 24+ adds nothing.
LEVEL_CENTRE     = "board" # where zero sits. "board": every season starts with its board (all the
                          # season's teams) averaging 0, so 0 means "an average team this season",
                          # as it did in plain v6 (all rated teams averaged -0.1 to +0.6 there).
                          # Without it the chain's level drifted: each season starts from the level
                          # the last one closed on, T2 sides and offseason results nudge it, and by
                          # 2027 the board averaged -2.5 with nobody above +5.2. One constant per
                          # season (level_shift in the file) moves every region's starting level
                          # together; gaps between teams and regions are untouched. "partner":
                          # centre on the partner teams only. None: off.
AUX_PRIOR_K      = 1.0    # (3.0 until the evening of 2026-12-30; 1 map is -0.11 [-0.2, -0.0] better,
                          # every season, and 0 no better than 1.) maps an unrated offseason opponent's prior (region level + T2 offset) is
                          # worth (None = PRIOR_K, a board team's, which it was until 2026-12-30).
                          # "Some unrated side from that region" is a far vaguer statement than a
                          # five built from player values, and held at 24 maps those sides dragged
                          # the board teams that met them: the non-partner Chinese sides of late
                          # 2023 were near parity with the partners-to-be, sat 3.4 below them by
                          # prior, and pulled the whole CN board down. Season chain 2024-26 with
                          # every offseason event in: 8 maps -0.26 millinats, 3 maps -0.44
                          # [-0.8, -0.1], 1 map -0.54 [-1.0, -0.1]; better in all three seasons,
                          # nearly all of it after Kickoff and on cross-region series.
AUX_RIDGE_SCALE  = 1.0    # scale on the two generic ridges that hold an unrated side to its prior
OFFSEASON_SCOPE  = "all"  # which offseason games count: "all"; "no_est_vs_aux" = not the games between
                          # an established board team and a side with no prior from players;
                          # "board_only" = only games between two board teams
AUX_OUT_OF_REGION = False # keep those sides out of their region's average (see BuildRatingTimeline).
                          # Tested, not adopted: +0.1 to +0.2 millinats (no gain).
OFFSEASON_WEIGHT = 1.0    # an offseason map counts like a regular map. Was 0.5 until
                          # 2026-12-27. Per-team test on the 2024-26 offseasons (57
                          # teams with 3+ maps): what the season showed beyond the
                          # no-offseason rating, regressed on the move full-weight
                          # offseason games imply, has slope 1.44 [0.86, 2.06] — half
                          # weight is outside that interval. Kickoff series log-loss
                          # is flat from x0.25 to x2 (best at x1: 0.6621); x4 is worse.
                          # Re-tested 2026-12-30 after Sentinels 2024 (8-0 in offseason
                          # series, opened 10th, won Kickoff and Madrid), all 1,774 series:
                          # x1.5 +0.26 [-0.1, +0.7], x2 +0.63 [-0.1, +1.4], worse in 2025
                          # and 2026; doubled only between two board teams +0.64
                          # [0.0, +1.3]; offseason maps fading the anchor like season maps
                          # +0.34 [-0.1, +0.8]. The slope above re-measured on the current
                          # build is 0.80 [0.13, 1.46] (90 teams). For every Sentinels 2024
                          # there is a FURIA 2024 (21 offseason maps, +1.24, then the worst
                          # first half in the Americas). Offseason playoff and final maps
                          # given the x1.6 playoff multiplier other events get (they have
                          # none: offseason games carry no stage): +0.24 [-0.1, +0.5],
                          # squared error +0.09 worse. Stays 1.0.

# Offseason events that feed the season's preseason solve. They are NOT in
# ALL_EVENTS on purpose: they never enter last season's timeline. Files live
# in data/{maps,series}/<id>.csv like every other event.
OFFSEASON_EVENTS = {
    # Past seasons: every event a VCT team played between Champions and the
    # preseason day that is not a registered event (the registered ones played
    # in that window already sit in the timeline as ordinary results, weighted
    # by roster overlap like any other carried game). Found by walking each
    # team's VLR match list (2026-12-30); showmatches left out, and so is any
    # match dated on or after the preseason day. Until then Red Bull Home
    # Ground was the only one on disk, which is how Sentinels opened 2024
    # without the AfreecaTV League they had just won over PRX, DRX and TL.
    2024: ["2023_rbhg", "2023_aftv_league", "2023_sen_invitational", "2023_china_evo_2",
           "2023_superdome_colombia", "2023_riot_one", "2023_meg", "2023_clash_of_nations"],
    2025: ["2024_rbhg", "2024_rbhg_qual", "2024_svl", "2024_sen_city", "2024_superb_cup",
           "2024_walle_cup", "2024_tixinha", "2024_riot_one", "2024_gwangju",
           "2024_monsters_reloaded"],
    2026: ["2025_rbhg", "2025_rbhg_emea_qual", "2025_project_blender", "2025_svl",
           "2025_sen_invitational", "2025_sen_city", "2025_monsters_reloaded"],
    2027: ["2026_rbhg", "2026_sen_city", "2026_project_blender",
           "2026_radiant_intl", "2026_shanghai_masters", "2026_gwangju",
           "2026_china_threshold", "2026_vcnt_s7_finals",
           "2027_kq_americas", "2027_kq_emea", "2027_kq_pacific"],
}

# Riot Games ONE (exhibition Bo1s at a fan event) is in the 2024 and 2025 lists although other
# fan-event exhibitions (KCX, KOICON, HereticsXP) are not on disk. Taking it out was tested on
# 2026-12-30: +0.17 millinats in each of the two seasons (no gain), so it stays as it was.

# Display labels (team cards list these matches under "Recent matches").
OFFSEASON_EVENT_LABELS = {
    "2023_rbhg": "Red Bull Home Ground 2023", "2024_rbhg": "Red Bull Home Ground 2024",
    "2025_rbhg": "Red Bull Home Ground 2025",
    "2023_aftv_league": "AfreecaTV Valorant League 2023", "2023_sen_invitational": "Sentinels Invitational 2023",
    "2023_china_evo_2": "China Evolution Series Act 2", "2023_superdome_colombia": "Superdome 2023 Colombia",
    "2023_riot_one": "Riot Games ONE 2023", "2023_meg": "Multiplatform Esports Game 2023",
    "2023_clash_of_nations": "ESL Clash of Nations 2023",
    "2024_rbhg_qual": "Red Bull Home Ground 2024 Qualifiers", "2024_svl": "SOOP Valorant League 2024",
    "2024_sen_city": "SEN City Classic 2024", "2024_superb_cup": "Superb Cup 2024",
    "2024_walle_cup": "WALL-E Cup 2024", "2024_tixinha": "Tixinha Invitational 2024",
    "2024_riot_one": "Riot Games ONE 2024", "2024_gwangju": "Gwangju Esports Series 2024",
    "2024_monsters_reloaded": "Monsters Reloaded 2024",
    "2025_rbhg_emea_qual": "Red Bull Home Ground 2025 EMEA Qualifiers",
    "2025_project_blender": "Project Blender 2025", "2025_svl": "SOOP Valorant League 2025",
    "2025_sen_invitational": "Sentinels Invitational 2025", "2025_sen_city": "SEN City Classic 2025",
    "2025_monsters_reloaded": "Monsters Reloaded 2025",
    "2026_rbhg": "Red Bull Home Ground 2026", "2026_sen_city": "SEN City Classic 2026",
    "2026_project_blender": "Project Blender 2026",
    "2026_radiant_intl": "Radiant Invitational 2026",
    "2026_shanghai_masters": "Shanghai Esports Masters 2026",
    "2026_gwangju": "Gwangju Esports Series 2026",
    "2026_china_threshold": "China Threshold 2026",
    "2026_vcnt_s7_finals": "China National Tournament S7",
    "2027_kq_americas": "Americas Kickoff Qualifier",
    "2027_kq_emea": "EMEA Kickoff Qualifier",
    "2027_kq_pacific": "Pacific Kickoff Qualifier",
}

# Territory of an offseason event, used to place unrated sides seen in it.
OFFSEASON_EVENT_REGION = {
    "2027_kq_americas": "Americas", "2027_kq_emea": "EMEA", "2027_kq_pacific": "Pacific",
    "2026_project_blender": "EMEA", "2026_china_threshold": "CN",
    "2026_vcnt_s7_finals": "CN", "2026_gwangju": "Pacific",
    "2023_aftv_league": "Pacific", "2023_sen_invitational": "Americas", "2023_china_evo_2": "CN",
    "2023_superdome_colombia": "Americas", "2023_riot_one": "Pacific", "2023_meg": "Americas",
    "2023_clash_of_nations": "Pacific",
    "2024_rbhg_qual": "EMEA", "2024_svl": "Pacific", "2024_sen_city": "Americas", "2024_superb_cup": "CN",
    "2024_walle_cup": "CN", "2024_tixinha": "Americas", "2024_riot_one": "Pacific", "2024_gwangju": "Pacific",
    "2024_monsters_reloaded": "EMEA",
    "2025_rbhg_emea_qual": "EMEA", "2025_project_blender": "EMEA", "2025_svl": "Pacific",
    "2025_sen_invitational": "Americas", "2025_sen_city": "Americas", "2025_monsters_reloaded": "EMEA",
}

# Offseason matches found by walking every board team's VLR match list (2026-12-30 audit:
# Ascension runs, qualifier rounds against unrated sides, Red Bull play-ins, ...). One file
# per VLR event, listed in data/offseason_manifest.json {season: [{"id", "label"}]}.
def _load_manifest():
    path = os.path.join(DATA_DIR, "offseason_manifest.json")
    if not os.path.exists(path):
        return
    try:
        man = json.load(open(path))
    except Exception:
        return
    for season, items in man.items():
        if not str(season).isdigit():
            continue
        lst = OFFSEASON_EVENTS.setdefault(int(season), [])
        for it in items:
            OFFSEASON_EVENT_LABELS.setdefault(it["id"], it.get("label", it["id"]))
            if it.get("use") and it["id"] not in lst:
                lst.append(it["id"])


_load_manifest()

# VLR team pages for the season's board (org code -> (vlr team id, slug)).
TEAM_PAGES = {
    2027: {
        "100T": (120, "100-thieves"), "G2": (11058, "g2-esports"), "KRÜ": (2355, "kr-esports"),
        "LEV": (2359, "leviat-n"), "LOUD": (6961, "loud"), "MIBR": (7386, "mibr"),
        "NRG": (1034, "nrg"), "SEN": (2, "sentinels"), "SRB": (9353, "shopify-rebellion-black"),
        "2G": (15072, "2game-esports"), "9ZG": (367, "9z-globant"), "YFP": (5038, "yfp"),
        "BBL": (397, "bbl-esports"), "FNC": (2593, "fnatic"), "FUT": (1184, "fut-esports"),
        "M8": (12694, "gentle-mates"), "KC": (8877, "karmine-corp"), "TH": (1001, "team-heretics"),
        "TL": (474, "team-liquid"), "VIT": (2059, "team-vitality"), "BAR": (14461, "bar-a-esports"),
        "MDR": (7967, "mandatory"), "MMM": (23069, "mix-my-miks"), "GS": (4572, "galatasaray"),
        "CR": (277, "crazy-raccoon"), "FS": (4050, "full-sense"), "GAM": (23700, "gam-esports"),
        "GEN": (17, "gen-g"), "PRX": (624, "paper-rex"), "RRQ": (878, "rex-regum-qeon"),
        "T1": (14, "t1"), "ZETA": (5448, "zeta-division"), "VL": (11229, "varrel"),
        "QTD": (18299, "qt-dig"), "XIP": (17167, "xipto-esports"), "SP": (623, "sharper-esports"),
        "AG": (1119, "all-gamers"), "EDG": (1120, "edward-gaming"), "BLG": (12010, "bilibili-gaming"),
        "JDG": (13576, "jd-gaming"), "TE": (12685, "trace-esports"), "TYL": (731, "tyloo"),
        "WBG": (1224, "weibo-gaming"), "XLG": (13581, "xi-lai-gaming"),
        "DRG": (11981, "dragon-ranger-gaming"), "NOVA": (12064, "nova-esports"),
        "AQ": (19531, "any-questions-gaming"), "AT": (20603, "a-team"),
    },
}


def rosters_path(year):   return os.path.join(DATA_DIR, f"rosters_{year}.json")
def preseason_path(year): return os.path.join(DATA_DIR, f"preseason_{year}.json")
def preseason_day(year):  return f"{year}-01-01"


# ── rosters ───────────────────────────────────────────────────────────────────

def _activity(urls, year):
    """ProfileURL -> (last match id played, maps played) over the last ~14
    months of map files, offseason events included — used to pick the active
    five when a team page lists more than five."""
    lo = f"{year - 2}_"
    last, n = defaultdict(int), defaultdict(int)
    mdir = os.path.join(DATA_DIR, "maps")
    for f in os.listdir(mdir):
        if not f.endswith(".csv") or f < lo:
            continue
        try:
            df = pd.read_csv(os.path.join(mdir, f), usecols=["ProfileURL", "MatchID"])
        except Exception:
            continue
        df = df[df["ProfileURL"].isin(urls)]
        for u, g in df.groupby("ProfileURL"):
            last[u] = max(last[u], int(g["MatchID"].max()))
            n[u] += len(g)
    return last, n


def scrape_rosters(year):
    from RefreshLiveData import _fetch
    teams = MTF.season_teams(year)
    partners = MTF.SEASON_PARTNERS.get(year, set())
    out = {}
    for org, (tid, slug) in TEAM_PAGES[year].items():
        soup = _fetch(f"https://www.vlr.gg/team/{tid}/{slug}", timeout=20)
        if soup is None:
            print(f"  {org}: team page fetch FAILED")
            continue
        name_el = soup.select_one(".team-header-name h1")
        listed, section = [], None
        cont = soup.select_one(".team-summary-container-1") or soup
        for el in cont.find_all(True):
            cls = el.get("class") or []
            if "wf-module-label" in cls:
                section = el.get_text(strip=True).lower()
            if "team-roster-item" in cls and section == "players":
                a = el.find("a", href=True)
                alias = el.select_one(".team-roster-item-name-alias")
                tags = [t.get_text(strip=True).lower() for t in el.select(".wf-tag")]
                if a and alias:
                    listed.append({"alias": alias.get_text(strip=True),
                                   "url": "https://www.vlr.gg" + a["href"],
                                   "tags": tags})
        active = [p for p in listed if not ({"sub", "inactive"} & set(p["tags"]))]
        note = ""
        if len(active) > 5:
            last, n = _activity({p["url"] for p in active}, year)
            active.sort(key=lambda p: (-last[p["url"]], -n[p["url"]]))
            note = f"{len(active)} active listed; kept the five who played most recently"
            active = active[:5]
        elif len(active) < 5:
            note = f"only {len(active)} active player(s) listed — roster not fully announced"
        out[org] = {"region": teams.get(org, ""), "name": name_el.get_text(strip=True) if name_el else org,
                    "partner": org in partners, "vlr_team_id": tid,
                    "players": [{"alias": p["alias"], "url": p["url"]} for p in active],
                    "benched": [p["url"] for p in listed
                                if {"sub", "inactive"} & set(p["tags"])],
                    "note": note}
        print(f"  {org:5s} {len(active)}: {', '.join(p['alias'] for p in active)}  {note}")
        time.sleep(0.6)
    with open(rosters_path(year), "w") as f:
        json.dump({"year": year, "scraped": datetime.now().strftime("%Y-%m-%d"), "teams": out},
                  f, ensure_ascii=False, indent=1)
    print(f"Saved {rosters_path(year)} ({len(out)} teams)")


# Rosters confirmed by hand before the VLR team page lists them. Applied only
# while the scraped page still shows fewer than five active players, so the
# scrape takes over again once VLR catches up.
ROSTER_OVERRIDES = {
    2027: {
        "MIBR": [   # confirmed 2026-12-29; VLR page listed no active players
            ("dgzin",   "https://www.vlr.gg/player/8873/dgzin"),
            ("mazino",  "https://www.vlr.gg/player/7603/mazino"),
            ("Kring",   "https://www.vlr.gg/player/32675/kring"),
            ("turkish", "https://www.vlr.gg/player/32801/turkish"),
            ("phc",     "https://www.vlr.gg/player/36433/phc"),
        ],
    },
}


ROSTER_RULE = "most_rounds"   # how a PAST season's opening five is read off its Kickoff:
                              #   "most_rounds"  the five with the most rounds over the whole Kickoff
                              #   "first_match"  the five who played the team's first Kickoff match
                              # A past season's announced rosters are not on disk, and the regular
                              # five over Kickoff is the closest record of them. "first_match" was
                              # tried on 2026-12-30 and scored 0.3-0.6 millinats better, but for the
                              # wrong reason: in every case where the two differ the opener was a
                              # stand-in for a player already on the roster (Leviatan 2026: Neon had
                              # played their four Super Champions Cup matches in November and missed
                              # two Kickoff matches, PxS filled in; Liquid 2026: Kicks, an academy
                              # player, for wayne; Apeks 2025: oderus for batujnax; FURIA 2025 played
                              # match one with five substitutes). Knowing the stand-in in advance is
                              # not something the live model has: it reads the announced roster.
                              # Short stand-in stretches are handled in season by LINEUP_FOLLOW.


def historical_rosters(year):
    """The five each team opened a PAST season with, read off that season's
    Kickoff (VCT and China) by ROSTER_RULE. Same shape as the scraped roster
    file. A past season's announced rosters are not on disk; who played the
    Kickoff opener is the closest record of them."""
    import BuildRatingTimeline as BRT
    teams = {}
    dates = json.load(open(os.path.join(DATA_DIR, "match_dates.json")))
    for eid in (f"{year}_kickoff", f"{year}_china_kickoff"):
        path = os.path.join(DATA_DIR, f"{eid}.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path, dtype=str)
        df["Rnd"] = pd.to_numeric(df["Rnd"], errors="coerce").fillna(0)
        df["ProfileURL"] = df["ProfileURL"].map(_canon_url)
        mp = None
        mpath = os.path.join(DATA_DIR, "maps", f"{eid}.csv")
        if ROSTER_RULE == "first_match" and os.path.exists(mpath):
            mp = pd.read_csv(mpath, dtype=str, usecols=["Player", "Org", "ProfileURL", "MatchID", "MapNum"])
            mp = mp[mp["MapNum"].astype(str).str.lower() != "all"].copy()
            mp["date"] = mp["MatchID"].map(dates)
            mp = mp[mp["date"].notna() & mp["ProfileURL"].notna()]
            mp["ProfileURL"] = mp["ProfileURL"].map(_canon_url)
            mp["_m"] = mp["MatchID"].astype(int)
        for org, grp in df.groupby("Org"):
            reg = BRT.ORG_REGIONS.get(org)
            if reg not in BRT.REGS:
                continue
            top = grp.sort_values("Rnd", ascending=False).drop_duplicates("ProfileURL").head(5)
            five = [(a, u) for a, u in zip(top["Player"], top["ProfileURL"]) if isinstance(u, str)]
            rule = "most rounds in Kickoff"
            if mp is not None:
                g = mp[mp["Org"] == org].sort_values(["date", "_m"])
                if len(g):
                    first = g[g["_m"] == g["_m"].iloc[0]]
                    cnt = (first.groupby("ProfileURL").agg(n=("MapNum", "size"), alias=("Player", "first"))
                           .reset_index().sort_values(["n", "ProfileURL"], ascending=[False, True]).head(5))
                    opener = list(zip(cnt["alias"], cnt["ProfileURL"]))
                    if len(opener) == 5 and len({u for _, u in opener} & {u for _, u in five}) >= 3:
                        if {u for _, u in opener} != {u for _, u in five}:
                            rule = "first Kickoff match (differs from most rounds)"
                        else:
                            rule = "first Kickoff match"
                        five = opener
                    else:
                        rule = "most rounds in Kickoff (first match was a stand-in line-up)"
            teams[org] = {"region": reg, "name": org, "partner": True,
                          "players": [{"alias": a, "url": u} for a, u in five],
                          "source": eid, "rule": rule}
    return teams


def load_rosters(year):
    p = rosters_path(year)
    derived = False
    if os.path.exists(p):
        try:
            derived = bool(json.load(open(p)).get("derived"))
        except Exception:
            derived = False
    if not os.path.exists(p) or derived:
        # a past season with no scraped roster file: read the opening fives
        # off its Kickoff (rebuilt every time, so the file follows ROSTER_RULE)
        if int(year) < MTF.CURRENT_SEASON:
            teams = historical_rosters(year)
            if teams:
                txt = json.dumps({"year": int(year), "derived": True, "rule": ROSTER_RULE,
                                  "source": "read off that season's Kickoff (see ROSTER_RULE in BuildPreseasonRatings)",
                                  "teams": teams}, ensure_ascii=False, indent=1)
                try:
                    same = os.path.exists(p) and open(p).read() == txt
                except Exception:
                    same = False
                if not same:                       # written whole, then swapped in
                    tmp = f"{p}.{os.getpid()}.tmp"
                    with open(tmp, "w") as f:
                        f.write(txt)
                    os.replace(tmp, p)
            return teams
        return {}
    teams = json.load(open(p)).get("teams", {})
    for org, five in ROSTER_OVERRIDES.get(year, {}).items():
        info = teams.get(org)
        if info is None or len(info.get("players", [])) >= 5:
            continue
        urls = {u for _, u in five}
        info["players"] = [{"alias": a, "url": u} for a, u in five]
        info["benched"] = [u for u in info.get("benched", []) if u not in urls]
        info["note"] = ""
    return teams


# ── Challengers (T2) lines ────────────────────────────────────────────────────

def challengers_path(year): return os.path.join(DATA_DIR, "challengers", f"vcl_{year}.csv")


def _player_id(url):
    m = re.search(r"/player/(\d+)", str(url))
    return int(m.group(1)) if m else None


def load_challengers(year):
    """player id -> his Challengers line for `year` (scrapers/ScrapeChallengersStats.py).

    standout = rounds-weighted mean, over his events, of (his rating minus the
    rounds-weighted rating of his team in that event). A team's average is
    taken over its players with T2_TEAM_MIN_ROUNDS+ rounds there. Where VLR
    has no rating for an event (China's Ascension and national tournaments)
    the standout is read off damage, else combat score, above the team's, on
    the same scales the VCT number uses (STATLESS_ROWS)."""
    path = challengers_path(year)
    if not os.path.exists(path):
        return {}
    a = pd.read_csv(path, dtype=str)
    for c in ("rnd", "rating", "adr", "acs"):
        a[c] = pd.to_numeric(a[c], errors="coerce") if c in a.columns else np.nan
    a["pid"] = a["url"].map(_player_id)
    a = a.dropna(subset=["pid", "rnd"])
    if not T2_STATLESS:
        a = a.dropna(subset=["rating"])
    a = a[(a["rnd"] > 0) & (a["rating"].notna() | a["adr"].notna() | a["acs"].notna())].copy()
    a["pid"] = a["pid"].astype(int)
    core = a[a["rnd"] >= T2_TEAM_MIN_ROUNDS]
    for c in ("rating", "adr", "acs"):
        ok = core[core[c].notna()]
        tm = (ok.assign(_w=ok[c] * ok["rnd"]).groupby(["eid", "team"]).agg(_w=("_w", "sum"), _r=("rnd", "sum")))
        a = a.join((tm["_w"] / tm["_r"]).rename(f"tm_{c}"), on=["eid", "team"])
    a["so"] = a["rating"] - a["tm_rating"]
    if T2_STATLESS:
        a["so"] = a["so"].fillna(DAMAGE_SCALE * (a["adr"] - a["tm_adr"])).fillna(ACS_SCALE * (a["acs"] - a["tm_acs"]))
    out = {}
    for pid, d in a.groupby("pid"):
        ok = d["so"].notna()
        rnd = float(d["rnd"].sum())
        z = float((d["so"][ok] * d["rnd"][ok]).sum() / d["rnd"][ok].sum()) if ok.any() else 0.0
        top = d.sort_values("rnd").iloc[-1]
        rr = d[d["rating"].notna()]
        out[pid] = {"rounds": int(rnd),
                    "rating": (round(float((rr["rating"] * rr["rnd"]).sum() / rr["rnd"].sum()), 3) if len(rr) else None),
                    "standout": round(z, 4), "team": str(top["team"]), "event": str(top["slug"])}
    return out


# ── player values ─────────────────────────────────────────────────────────────

def _map_rows(event_ids):
    rows = []
    for eid in event_ids:
        p = os.path.join(DATA_DIR, "maps", f"{eid}.csv")
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p, dtype=str, usecols=lambda c: c in
                         ("Player", "Org", "ProfileURL", "MatchID", "MapNum", "R2.0", "ADR", "ACS"))
        df["eid"] = eid
        rows.append(df)
    a = pd.concat(rows, ignore_index=True)
    a = a[a["MapNum"].astype(str).str.lower() != "all"].copy()
    a["MatchID"] = a["MatchID"].astype(int)
    a["ProfileURL"] = a["ProfileURL"].map(_canon_url)
    a["r"] = pd.to_numeric(a["R2.0"], errors="coerce")
    a["adr"] = pd.to_numeric(a["ADR"], errors="coerce") if "ADR" in a.columns else np.nan
    a["acs"] = pd.to_numeric(a["ACS"], errors="coerce") if "ACS" in a.columns else np.nan
    return a


# Events whose map rows still count toward PLAYER records (who played for
# whom, the individual numbers) although their results are not rated: no
# registry entry, so no builder loads them as games. Empty = no such events.
RECORD_ONLY_EVENTS = []
SIDE_EVENT_RE = r"china_evo|_acl$|ewc_qual|radiant|fgc_inv|shanghai_masters|super_champions|_ten_|convergence"
_CANON = None


def _canon_url(u):
    """One ProfileURL per VLR player id. A renamed player gets a new slug
    (/player/17770/alvin and /player/17770/alvinboy), and everything here is
    keyed on the URL string, so his record split in two. The spelling used on
    the most map rows wins."""
    global _CANON
    if not isinstance(u, str):
        return u
    if _CANON is None:
        cnt = {}
        for path in glob.glob(os.path.join(DATA_DIR, "maps", "*.csv")):
            try:
                col = pd.read_csv(path, dtype=str, usecols=["ProfileURL"])["ProfileURL"]
            except Exception:
                continue
            for url, n in col.value_counts().items():
                pid = _player_id(url)
                if pid is not None:
                    cnt.setdefault(pid, {})
                    cnt[pid][url] = cnt[pid].get(url, 0) + int(n)
        _CANON = {pid: max(sorted(d), key=lambda k: d[k]) for pid, d in cnt.items()}
    pid = _player_id(u)
    return _CANON.get(pid, u) if pid is not None else u


def chain_before(year):
    """The season chain up to (not including) `year`: every earlier season
    that has a preseason file, each solved with its own layer."""
    import BuildRatingTimeline as BRT
    return BRT.SeasonChain(years=[y for y in BRT.preseason_years() if y < int(year)],
                           today_s=preseason_day(year))


def build_priors(year, chain=None, write=True, quiet=False):
    """Compute rosters' player-sum priors + offseason overlaps and write the
    preseason file (without ratings — those are filled in by finalize()).

    Everything is read strictly before the season's preseason day, so the same
    function builds a past season's file from what was known at the time.
    `chain` is the season chain up to last season (BuildRatingTimeline
    .SeasonChain); last season's closing ratings come from it, i.e. from the
    ratings the site itself showed, preseason layer included."""
    import BuildRatingTimeline as BRT
    rosters = load_rosters(year)
    for _info in rosters.values():                 # one URL per player id (see _canon_url)
        for _p in _info.get("players", []):
            _p["url"] = _canon_url(_p.get("url"))
        if _info.get("benched"):
            _info["benched"] = [_canon_url(u) for u in _info["benched"]]
    if not rosters:
        raise SystemExit(f"no {rosters_path(year)} — run with --scrape-rosters first")
    teams = MTF.season_teams(year) if int(year) >= MTF.CURRENT_SEASON else {}
    off_ids = OFFSEASON_EVENTS.get(year, [])
    pday = preseason_day(year)

    # last season's closing ratings, as the chain rated them
    if chain is None:
        chain = chain_before(year)
    state = chain.closing_state(year)
    rating_prev = dict(state["ratings"])          # orgs with a rated game before the preseason day
    reg_of = dict(BRT.ORG_REGIONS)
    regmean = {}
    for reg in BRT.REGS:
        # only teams that actually played last season
        live = [rating_prev[t] for t in state["played"] if reg_of.get(t) == reg and t in rating_prev]
        regmean[reg] = float(np.mean(live)) if live else 0.0
    # REGION_CARRY: the three major regions start the season with only part of
    # last season's gap between them. reg_start is the level a region's teams
    # are built on; regmean stays last season's mean, which a player's old-team
    # share is still measured against (so in-region order does not move).
    _grp = [r for r in REGION_CARRY_GROUP if r in regmean]
    _gm = float(np.mean([regmean[r] for r in _grp])) if _grp else 0.0
    reg_shift = {reg: ((1.0 - REGION_CARRY) * (regmean[reg] - _gm) if reg in _grp else 0.0) for reg in regmean}
    reg_start = {reg: regmean[reg] - reg_shift[reg] for reg in regmean}
    # each region's absolute level: mean rating + the cross-region offset the
    # site model fits on international results — fitted here on the series
    # played before the preseason day (for the live season that is every
    # series to date, i.e. what data/site_model.json holds)
    try:
        _xoff = chain.xregion_asof(pday)
    except Exception:
        _xoff = {}
    reg_level = {reg: reg_start[reg] + float(_xoff.get(reg, 0.0)) for reg in regmean}

    # player history: registered events + this offseason's events
    reg_ids = [e["id"] for e in MTF.ALL_EVENTS] + list(RECORD_ONLY_EVENTS)
    a = _map_rows(reg_ids + off_ids)
    dates = json.load(open(os.path.join(DATA_DIR, "match_dates.json")))
    a["date"] = a["MatchID"].astype(str).map(dates)
    # A five that moved to another name: a side outside the board whose latest
    # five (within the last year) is, bar one player, a board team's opening
    # five. Its results are that team's results.
    aliases = {}
    a["OrgRec"] = a["Org"]
    if ALIAS_MIN_SHARED:
        _five_now = {o: {_p["url"] for _p in info.get("players", [])} for o, info in rosters.items()}
        _prev = a[(a["date"] < pday) & (a["date"] >= f"{year - 1}-01-01") & ~a["Org"].isin(set(rosters))]
        for _o, _g in _prev.groupby("Org"):
            _g = _g.sort_values(["date", "MatchID"])
            _last = set(_g[_g["MatchID"] == _g["MatchID"].iloc[-1]]["ProfileURL"].dropna())
            _best = max(_five_now, key=lambda t_: (len(_last & _five_now[t_]), t_))
            if len(_last & _five_now[_best]) >= ALIAS_MIN_SHARED:
                aliases[_o] = _best
        for _o, _t in aliases.items():
            a.loc[a["Org"] == _o, "Org"] = _t
            # the old name's rating and record become the board team's only
            # when the board team has none of its own (Giants -> GIANTX); a
            # board team with its own past keeps it (JD Gaming), and the
            # incoming five is then read as arrivals from an unrated side
            if _o in rating_prev and _t not in rating_prev:
                rating_prev[_t] = rating_prev[_o]
                a.loc[a["OrgRec"] == _o, "OrgRec"] = _t
    lo = (datetime.strptime(pday, "%Y-%m-%d") - timedelta(days=PLAYER_WINDOW_D)).strftime("%Y-%m-%d")
    h = a[(a["date"] >= lo) & (a["date"] < pday)].copy()
    h["Org"] = h["OrgRec"]
    # the season before that window, for the individual number only
    _older = {}
    if INDIV_OLDER_WEIGHT:
        lo0 = (datetime.strptime(lo, "%Y-%m-%d") - timedelta(days=365)).strftime("%Y-%m-%d")
        h0 = a[(a["date"] >= lo0) & (a["date"] < lo)].copy()
        if len(h0):
            _s0 = h0.groupby(["MatchID", "MapNum", "Org"])
            _z0 = h0["r"] - _s0["r"].transform("mean")
            _za0 = ACS_SCALE * (h0["acs"] - _s0["acs"].transform("mean"))
            if INDIVIDUAL_MEASURE == "adr":
                _zi0 = (DAMAGE_SCALE * (h0["adr"] - _s0["adr"].transform("mean"))).fillna(_z0)
            else:
                _zi0 = _z0
            if STATLESS_ROWS:
                _zi0 = _zi0.fillna(_za0)
            h0["zi"] = _zi0
            _older = {k: (float(v["mean"]), int(v["count"])) for k, v in
                      h0.dropna(subset=["zi"]).groupby("ProfileURL")["zi"].agg(["mean", "count"]).to_dict("index").items()}
    if not STATLESS_ROWS:
        h = h[h["r"].notna()].copy()
    _side = h.groupby(["MatchID", "MapNum", "Org"])
    h["tm"] = _side["r"].transform("mean")
    h["z"] = h["r"] - h["tm"]
    h["z_acs"] = ACS_SCALE * (h["acs"] - _side["acs"].transform("mean"))
    # the individual number (INDIVIDUAL_MEASURE): damage per round vs his own
    # five on the map, in rating-number units; falls back to the rating number
    # on the rare map with no ADR
    if INDIVIDUAL_MEASURE == "adr":
        h["zi"] = DAMAGE_SCALE * (h["adr"] - h.groupby(["MatchID", "MapNum", "Org"])["adr"].transform("mean"))
        h["zi"] = h["zi"].fillna(h["z"])
        if STATLESS_ROWS:
            h["zi"] = h["zi"].fillna(h["z_acs"])
    else:
        h["zi"] = h["z"].fillna(h["z_acs"]) if STATLESS_ROWS else h["z"]
    if STATLESS_ROWS:
        # the star-loss number (VLR rating above team-mates) falls back the same way
        h["z"] = h["z"].fillna(h["z_acs"])
    # A player's value is "a fifth of his old team + how he ran against his
    # teammates", so only maps played for a team that HAS a rating count.
    # Someone whose whole record is with unrated T2 sides is "no history".
    h = h[h["Org"].isin(set(rating_prev))]
    # n = maps played (the record); nz = maps that carry an individual number
    pstat = h.groupby("ProfileURL").agg(z=("z", "mean"), zi=("zi", "mean"), n=("MapNum", "size"),
                                        nz=("zi", "count"), nzr=("z", "count"), r=("r", "mean")).to_dict("index")
    for _st in pstat.values():
        for _k in ("z", "zi", "r"):
            if _st[_k] != _st[_k]:
                _st[_k] = 0.0
    porg = defaultdict(lambda: defaultdict(int))
    for (pu, org), nn in h.groupby(["ProfileURL", "Org"]).size().items():
        porg[pu][org] = int(nn)
    # maps for each org in last season's REGISTERED events only. A signing who
    # has so far only played offseason events for his new team (RBHG, a
    # qualifier) is a roster change, not a returning player; this only decides
    # the label and the breakdown, his value is computed the same way.
    # last season proper ends with its Champions final
    _ch = a[(a["eid"] == f"{year - 1}_champions") & a["date"].notna()]
    season_end = str(_ch["date"].max()) if (SEASON_RECORD_ONLY and len(_ch)) else None
    in_season = h["eid"].isin(reg_ids) if season_end is None else (h["eid"].isin(reg_ids) & (h["date"] <= season_end))
    porg_season = defaultdict(lambda: defaultdict(int))
    for (pu, org), nn in h[in_season].groupby(["ProfileURL", "Org"]).size().items():
        porg_season[pu][org] = int(nn)
    if SEASON_RECORD_ONLY and STAR_LOSS_SEASON_ONLY and season_end:
        pstat_season = h[in_season].groupby("ProfileURL").agg(z=("z", "mean"), n=("MapNum", "size"),
                                                              nzr=("z", "count")).to_dict("index")
        for _st in pstat_season.values():
            if _st["z"] != _st["z"]:
                _st["z"] = 0.0
    else:
        pstat_season = pstat

    # roster of every (match, org) — for overlap weights
    mros = {(int(mid), org): set(g["ProfileURL"].dropna())
            for (mid, org), g in a.groupby(["MatchID", "Org"])}

    # Teams with fewer than five announced players: fill the open slots with
    # last season's players who are neither on another team's season roster
    # nor benched on this one ("presumed returning"). Flagged in the output.
    taken = {p["url"] for info in rosters.values() for p in info.get("players", [])}
    last_five = {}
    last_five_date = {}
    reg_rows = a[a["eid"].isin(reg_ids) & (a["date"] < pday)
                 & ((a["date"] <= season_end) if season_end else True)].sort_values(["date", "MatchID"])
    # Side events (China Evolution Series, invitationals, EWC qualifiers) are
    # played with trial and second line-ups: a team's closing five is read off
    # its last LEAGUE match when it has one in the season.
    _side_ev = reg_rows["eid"].str.contains(SIDE_EVENT_RE, regex=True)
    for org, g in reg_rows.groupby("Org"):
        _main = g[~_side_ev.loc[g.index] & (g["date"] >= f"{year - 1}-01-01")]
        if SEASON_RECORD_ONLY and len(_main):
            g = _main
        last_mid = g["MatchID"].iloc[-1]          # latest by date (match ids are not chronological)
        lg = g[g["MatchID"] == last_mid].drop_duplicates("ProfileURL")
        # fixed order: most maps for this org in the window first (the regular
        # starters), then by name — so a "presumed returning" pick between two
        # candidates never depends on file or sort order
        lf = sorted(zip(lg["Player"], lg["ProfileURL"]),
                    key=lambda pu: (-(porg[pu[1]].get(org, 0) if isinstance(pu[1], str) else 0), str(pu[0]).lower()))
        last_five[org] = lf
        last_five_date[org] = str(lg["date"].max())
    for org, info in rosters.items():
        five = list(info.get("players", []))
        if len(five) >= 5:
            continue
        benched = set(info.get("benched", []))
        for alias, url in last_five.get(org, []):
            if len(five) >= 5:
                break
            if url in taken or url in benched or not isinstance(url, str):
                continue
            five.append({"alias": alias, "url": url, "presumed": True})
        info["players"] = five

    # Challengers lines from the season before, for players with no VCT history
    t2_lines = load_challengers(year - 1)
    if not t2_lines:
        print(f"  note: no {challengers_path(year - 1)} — no-history players get the flat value "
              f"(run scrapers/ScrapeChallengersStats.py {year - 1})")

    def _veteran(url, reg, rm_last):
        """A player with a record: a fifth of his old team(s) + his individual
        number, as seen from a team in region `reg`. None = no record."""
        st = pstat.get(url)
        n_record = (sum(porg_season[url].values()) if SEASON_RECORD_ONLY
                    else (st["n"] if st else 0))
        if not st or n_record < MIN_PLAYER_MAPS:
            return None
        orgs = porg_season[url] if SEASON_RECORD_ONLY else porg[url]
        nn = sum(orgs.values())
        base = xr = 0.0
        for o, c in orgs.items():
            if o in rating_prev:
                o_reg = reg_of.get(o) or MTF.season_teams(year).get(o) or reg
                base += (rating_prev[o] - regmean.get(o_reg, rm_last)) * c
                # Cross-region credit: a player carries his old team's
                # ABSOLUTE level, so a move between regions also carries
                # the gap between the two regions' levels (region mean +
                # the site model's cross-region offset). Zero for a move
                # within a region.
                if o_reg in reg_level and reg in reg_level:
                    xr += CROSS_REGION_CREDIT * (reg_level[o_reg] - reg_level[reg]) * c
        base = (base + xr) / nn
        xr /= nn
        _m0, _n0 = _older.get(url, (0.0, 0))
        _ne = st["nz"] + INDIV_OLDER_WEIGHT * _n0
        _me = ((st["zi"] * st["nz"] + INDIV_OLDER_WEIGHT * _n0 * _m0) / _ne) if _ne > 0 else 0.0
        zs = _me * _ne / (_ne + Z_SHRINK_MAPS)
        zs_last = st["zi"] * st["nz"] / (st["nz"] + Z_SHRINK_MAPS)
        return {"st": st, "orgs": orgs, "nn": nn, "main_org": max(orgs, key=orgs.get),
                "share": A_TEAM * base / 5.0, "xr": A_TEAM * xr / 5.0, "indiv": K_Z * zs,
                "older": K_Z * (zs - zs_last),
                "value": A_TEAM * base / 5.0 + K_Z * zs}

    # offseason maps (after last season's Champions final), by side — for the
    # direct comparison of a no-record signing with known team-mates
    _off_sides, _off_rows = {}, {}
    if SEASON_RECORD_ONLY and OFFSEASON_DIRECT and season_end:
        hoff = h[h["date"] > season_end]
        hoff = hoff[hoff["zi"].notna()]
        _off_sides = {k: list(zip(g["ProfileURL"], g["zi"]))
                      for k, g in hoff.groupby(["MatchID", "MapNum", "Org"])}
        for pu, g in hoff.groupby("ProfileURL"):
            _off_rows[pu] = list(zip(g["MatchID"], g["MapNum"], g["Org"], g["zi"]))
    _vet_cache = {}

    def _direct(url, reg, rm_last):
        ests = []
        for mid, mp, o, zi in _off_rows.get(url, []):
            known = []
            for u2, z2 in _off_sides.get((mid, mp, o), []):
                if u2 == url or not isinstance(u2, str):
                    continue
                k = (u2, reg)
                if k not in _vet_cache:
                    _vet_cache[k] = _veteran(u2, reg, rm_last)
                if _vet_cache[k] is not None:
                    known.append((_vet_cache[k]["value"], z2))
            if len(known) >= 2:
                ests.append(float(np.mean([v for v, _ in known]))
                            + K_Z * (float(zi) - float(np.mean([z for _, z in known]))))
        if not ests:
            return None
        return {"est": round(float(np.mean(ests)), 4), "n": len(ests)}

    out_teams = {}
    for org, info in rosters.items():
        reg = teams.get(org) or info.get("region") or ""
        partner = bool(info.get("partner"))
        five = info.get("players", [])
        rm = reg_start.get(reg, 0.0)
        rm_last = regmean.get(reg, 0.0)
        prior = rm
        plist = []
        for p in five:
            vet = _veteran(p["url"], reg, rm_last)
            if vet is None:
                # value filled in by finalize(): ROOKIE on a partner team, a
                # fifth of the region's T2 offset on an open team
                entry = {"alias": p["alias"], "url": p["url"], "status": "no_history",
                         "value": None}
                line = t2_lines.get(_player_id(p["url"]))
                if line:
                    entry["t2"] = line
                if p["url"] in _older and _older[p["url"]][1] >= MIN_PLAYER_MAPS:
                    entry["older_vct"] = {"zi": round(_older[p["url"]][0], 4), "n": int(_older[p["url"]][1])}
                d = _direct(p["url"], reg, rm_last)
                if d:
                    entry["direct"] = d
                plist.append(entry)
                continue
            st, orgs, nn = vet["st"], vet["orgs"], vet["nn"]
            _line = t2_lines.get(_player_id(p["url"])) if THIN_RECORD_MAPS else None
            plist.append({"alias": p["alias"], "url": p["url"], "presumed": bool(p.get("presumed")),
                          **({"t2": _line, "thin_w": round(nn / (nn + THIN_RECORD_MAPS), 4)} if _line else {}),
                          "status": ("returning" if orgs.get(org, 0) >= 0.5 * nn and porg_season[p["url"]].get(org, 0) > 0
                                     else "incoming"),
                          "from": vet["main_org"], "maps": int(st["n"]), "vlr_rating": round(st["r"], 3),
                          "z": round(st["z"], 3), "zi": round(st["zi"], 3), "team_share": round(vet["share"], 3),
                          "cross_region": round(vet["xr"], 3),
                          "individual": round(vet["indiv"], 3), "value": round(vet["value"], 3),
                          **({"older": round(vet["older"], 3)} if abs(vet["older"]) > 5e-4 else {})})
            prior += vet["value"]
        missing = 5 - len(five)
        # unannounced slots count as a region-average player (value 0)
        n_ret = sum(1 for p in plist if p["status"] == "returning")
        out_teams[org] = {
            "region": reg, "name": info.get("name", org), "partner": partner,
            "prior": None, "prior_base": round(prior, 4),
            "n_unknown": sum(1 for p in plist if p["status"] == "no_history"),
            "region_mean": round(rm, 4),
            "last_rating": (round(rating_prev[org], 4) if org in rating_prev else None),
            "continuity": round(n_ret / 5.0, 2), "unannounced_slots": missing,
            "players": plist, "roster_note": info.get("note", ""),
        }
        # who left since the end of last season (for display): the five from the
        # team's final match of last season who are not on the roster now
        if last_five_date.get(org, "") >= f"{year - 1}-01-01":
            now_urls = {p["url"] for p in five}
            out_teams[org]["departed"] = [{"alias": a_, "url": u_} for a_, u_ in last_five.get(org, [])
                                          if isinstance(u_, str) and u_ not in now_urls]
        # stars who walked out: last season's final five, no longer here. Always
        # recorded (the lab page shows what the charge would do); only charged
        # when STAR_LOSS_WEIGHT is set.
        if True:
            here = {p["url"] for p in five}
            gone = []
            for alias, url in last_five.get(org, []):
                st = pstat_season.get(url)
                if url in here or not st or st["n"] < MIN_PLAYER_MAPS:
                    continue
                zs_ = st["z"] * st["nzr"] / (st["nzr"] + Z_SHRINK_MAPS)
                if zs_ > STAR_LOSS_BAR:
                    gone.append({"alias": alias, "individual_value": round(zs_, 3)})
            if gone:
                excess = sum(g["individual_value"] - STAR_LOSS_BAR for g in gone)
                kept = (n_ret / 5.0) if STAR_LOSS_SCALE == "continuity" else 1.0
                out_teams[org]["star_loss"] = {"players": gone, "excess": round(excess, 4),
                                               "value": round(-STAR_LOSS_WEIGHT * excess * kept, 4)}

    # overlap of each offseason / past match roster with the season five
    cur = {org: {p["url"] for p in info.get("players", [])} for org, info in rosters.items()}
    # Sides outside the board that played offseason events (ex-partners now in
    # the open circuit, qualifier opponents): their "current five" is whoever
    # played their latest offseason match, so an ex-partner that lost its
    # roster no longer carries last season's rating into those games.
    off_rows = a[a["eid"].isin(off_ids)]
    aux = {}
    for org, g in off_rows.groupby("Org"):
        if org in cur:
            continue
        last_mid = g["MatchID"].max()
        cur[org] = set(g[g["MatchID"] == last_mid]["ProfileURL"].dropna())
        ev = g["eid"].mode().iat[0]
        aux[org] = {"region": reg_of.get(org) or OFFSEASON_EVENT_REGION.get(ev) or "",
                    "rated_before": org in rating_prev}
    # a side with no region of its own takes the region of the sides it met
    # (two passes, so a side that only met other unplaced sides is placed too)
    _opp = defaultdict(list)
    for _mid, _g in off_rows.groupby("MatchID"):
        _os = list(_g["Org"].unique())
        if len(_os) == 2:
            _opp[_os[0]].append(_os[1]); _opp[_os[1]].append(_os[0])
    _reg_known = lambda o_: ((rosters.get(o_) or {}).get("region") or teams.get(o_) or reg_of.get(o_)
                             or (aux.get(o_) or {}).get("region") or "")
    for _ in range(2):
        for org, ax in aux.items():
            if ax["region"]:
                continue
            _rs = [r_ for r_ in (_reg_known(o_) for o_ in _opp.get(org, [])) if r_]
            if _rs:
                ax["region"] = max(sorted(set(_rs)), key=_rs.count)
    # Only results from BEFORE the season (and its own offseason events) are
    # "carried": a result played during the season is the season's own
    # evidence and is never reweighted or shifted against the opening five.
    _mdate = a.drop_duplicates("MatchID").set_index("MatchID")["date"].to_dict()
    _off_mids = set(off_rows["MatchID"])
    def _carried(mid):
        d = _mdate.get(mid)
        return mid in _off_mids or (isinstance(d, str) and d < pday)
    overlap = {}
    for (mid, org), r in mros.items():
        if not _carried(mid):
            continue
        if org in cur and cur[org]:
            ov = min(len(r & cur[org]) / 5.0, 1.0)
            if ov < 1.0:
                overlap[f"{mid}|{org}"] = round(ov, 2)   # 1.0 is the default; store only < 1

    # WHO LEFT. A carried result was earned by that match's five. If the
    # players still here were the ones carrying it, it understates the team
    # that remains; if the stars left, it overstates it. Each carried result
    # is therefore shifted by K_Z x (summed individual value of the players
    # from that match who are still on the roster), with individual value
    # measured WITH THIS ORG and centred on that match's five, so an intact
    # five gets exactly zero. Same K_Z as the prior's individual term — no
    # new constant. Evidence (2026-12-29): on all 334 sustained roster
    # changes of 2023-26, predicting the new five's first 8 matches (1,903
    # series) from the old five's rating plus this shift, with nothing fit:
    # log-loss 0.6520 -> 0.6495, 90% [-4.9, -0.1] millinats, one-sided
    # p 0.045; the freely fitted weight is 8.9, 90% [4.1, 13.3]. In the
    # preseason backtest itself the extra shift is worth nothing measurable
    # (-0.7 [-3, +2]) because the prior already charges departures through
    # the stayers' own values — this just stops the carried results arguing
    # the other way.
    zo = h.groupby(["ProfileURL", "Org"])["zi"].agg(["mean", "count"])
    zo = {k: (v["mean"] * v["count"] / (v["count"] + Z_SHRINK_MAPS) if v["count"] else 0.0)
          for k, v in zo.to_dict("index").items()}
    carry_adj = {}
    for (mid, org), five in mros.items():
        now = cur.get(org)
        if org not in rosters or not now or not five or not _carried(mid):
            continue
        keep = five & now
        if not keep or len(keep) == len(five):
            continue
        shift = (sum(zo.get((u, org), 0.0) for u in keep)
                 - len(keep) / len(five) * sum(zo.get((u, org), 0.0) for u in five))
        if abs(shift) > 1e-9 and WHO_LEFT_WEIGHT:
            carry_adj[f"{mid}|{org}"] = round(WHO_LEFT_WEIGHT * K_Z * shift, 4)

    doc = {
        "year": year, "as_of": datetime.now().strftime("%Y-%m-%d"),
        "preseason_day": pday,
        "org_aliases": aliases,
        "params": {"A_TEAM": A_TEAM, "K_Z": K_Z, "Z_SHRINK_MAPS": Z_SHRINK_MAPS,
                   "ROOKIE": ROOKIE, "CROSS_REGION_CREDIT": CROSS_REGION_CREDIT,
                   "T2_LEVEL_ESTABLISHED": T2_LEVEL_ESTABLISHED, "T2_LEVEL_NEW": T2_LEVEL_NEW,
                   "T2_SHRINK_ROUNDS": T2_SHRINK_ROUNDS, "WHO_LEFT_WEIGHT": WHO_LEFT_WEIGHT,
                   "STAR_LOSS_WEIGHT": STAR_LOSS_WEIGHT, "STAR_LOSS_BAR": STAR_LOSS_BAR,
                   "REGION_CARRY": REGION_CARRY, "PRIOR_SPREAD": PRIOR_SPREAD,
                   "PRIOR_SPREAD_ABOUT": PRIOR_SPREAD_ABOUT, "PRIOR_CENTRE": PRIOR_CENTRE,
                   "ROSTER_RULE": ROSTER_RULE, "THIN_RECORD_MAPS": THIN_RECORD_MAPS, "STAR_LOSS_SCALE": STAR_LOSS_SCALE,
                   "ALIAS_MIN_SHARED": ALIAS_MIN_SHARED, "T2_STATLESS": T2_STATLESS,
                   "SEASON_RECORD_ONLY": SEASON_RECORD_ONLY, "OFFSEASON_DIRECT": OFFSEASON_DIRECT,
                   "STAR_LOSS_SEASON_ONLY": STAR_LOSS_SEASON_ONLY,
                   "LINEUP_FOLLOW": LINEUP_FOLLOW, "LINEUP_CONFIRM": LINEUP_CONFIRM, "LINEUP_K": LINEUP_K,
                   "LINEUP_MIN_CHANGED": LINEUP_MIN_CHANGED, "LINEUP_SPREAD": LINEUP_SPREAD,
                   "LINEUP_REWEIGHT": LINEUP_REWEIGHT, "LINEUP_VALUE": LINEUP_VALUE,
                   "LINEUP_ANCHOR": LINEUP_ANCHOR,
                   "OVERLAP_POWER": OVERLAP_POWER, "OVERLAP_LOW_POWER": OVERLAP_LOW_POWER,
                   "OVERLAP_LOW_FADE": OVERLAP_LOW_FADE,
                   "INDIV_OLDER_WEIGHT": INDIV_OLDER_WEIGHT, "INDIV_OLDER_FADE": INDIV_OLDER_FADE,
                   "INDIV_INACTIVE": INDIV_INACTIVE,
                   "MIN_PLAYER_MAPS": MIN_PLAYER_MAPS, "PLAYER_WINDOW_D": PLAYER_WINDOW_D,
                   "INDIVIDUAL_MEASURE": INDIVIDUAL_MEASURE, "DAMAGE_SCALE": DAMAGE_SCALE,
                   "STATLESS_ROWS": STATLESS_ROWS, "ACS_SCALE": ACS_SCALE,
                   "PRIOR_K": PRIOR_K, "PRIOR_HALF_LIFE": PRIOR_HALF_LIFE,
                   "OFFSEASON_WEIGHT": OFFSEASON_WEIGHT, "AUX_PRIOR_K": AUX_PRIOR_K, "LEVEL_CENTRE": LEVEL_CENTRE,
                   "AUX_RIDGE_SCALE": AUX_RIDGE_SCALE, "OFFSEASON_SCOPE": OFFSEASON_SCOPE,
                   "AUX_OUT_OF_REGION": AUX_OUT_OF_REGION},
        "offseason_events": off_ids,
        "offseason_event_labels": {e: OFFSEASON_EVENT_LABELS.get(e, e) for e in off_ids},
        "calibration": {
            "sample": "season openers 2024/2025/2026: 140 team-seasons, 284 Kickoff series",
            "regression_first_half_strength": {
                "last_rating_only_corr_oos": 0.41, "player_sum_corr_oos": 0.51,
                "A_TEAM": "0.74 +/- 0.14", "K_Z": "4.4 +/- 2.2", "ROOKIE": "-0.31 +/- 0.18",
                "returner_team_share": "0.85 +/- 0.12", "incomer_team_share": "0.94 +/- 0.41"},
            "kickoff_logloss_static_day0": {
                "deployed_solve": 0.6937, "coin_flip": 0.6931,
                "player_sum_prior_leave_one_year_out": 0.6658,
                "diff_90ci_millinats": [-49, -8]},
            "kickoff_logloss_static_full_solve": {
                "deployed_solve": 0.6937, "kz4.5_k12": 0.6672, "kz8_k24_live": 0.6625,
                "kz12_k24": 0.6612, "live_diff_90ci_millinats": [-47, -16]},
            "kickoff_logloss_walk_forward": {
                "deployed_solve": 0.6696, "kz4.5_k12_h12": 0.6570, "kz8_k24_h12_live": 0.6557,
                "live_diff_90ci_millinats": [-29, 1]},
            "star_weight_tests": {
                "production_share_term_coef": "0.23 +/- 0.13 of a full allocation; no LOYO gain",
                "production_weighted_overlap": "0.6677 vs 0.6672 count overlap",
                "lost_one_top2_producer_vs_none": "-1.1 +/- 0.6 vs the kz4.5 model (n=43 vs 25)",
                "lost_both_top2_producers": "n=2 in three seasons"},
            "offseason_weight": "x0 and x2+ worse than x0.5-x1",
            "t2_top_offset_evidence": "13 T2 play-in sides, 2026: mean -2.44, median -3.00 vs region mean",
        },
        # region_means = the level each region STARTS the season on (after
        # REGION_CARRY); region_means_last = last season's closing means;
        # region_shift = last minus start, read by the timeline solver
        "region_means": {k: round(v, 4) for k, v in reg_start.items()},
        "region_means_last": {k: round(v, 4) for k, v in regmean.items()},
        "region_shift": {k: round(v, 4) for k, v in reg_shift.items()},
        "region_levels": {k: round(v, 4) for k, v in reg_level.items()},
        "xregion_offsets_asof": {k: round(float(v), 4) for k, v in (_xoff or {}).items()},
        "t2_top_offset": T2_TOP_OFFSET, "filler_offset": FILLER_SEED,
        "aux": aux, "aux_priors": {},
        "overlap_orgs": sorted(o for o, r in cur.items() if r),
        "teams": out_teams,
        "overlap_lt1": overlap,
        "carry_adj": carry_adj,
    }
    if write:
        with open(preseason_path(year), "w") as f:
            json.dump(doc, f, ensure_ascii=False, indent=1)
        if not quiet:
            print(f"Saved priors for {len(out_teams)} teams -> {preseason_path(year)}")
    return doc


def finalize(year, chain=None, doc=None, write=True, quiet=False):
    """Run the timeline solve with the preseason layer and write the ratings +
    a what-moved-it breakdown back into the preseason file.

    `chain` is the season chain up to last season (see build_priors); the
    season's solver is seeded from it exactly as the timeline build seeds it,
    so the rating written here is the timeline's own preseason checkpoint."""
    import BuildRatingTimeline as BRT
    if doc is None:
        doc = json.load(open(preseason_path(year)))
    if chain is None:
        chain = chain_before(year)
    regmean = doc["region_means"]

    def set_priors(filler):
        unk_open = T2_TOP_OFFSET / 5.0
        for org, t in doc["teams"].items():
            # ROOKIE (-0.3) is what a no-history player was worth on an
            # ESTABLISHED team — one that scouted him into a rated roster. On
            # a team new to the board he is worth the T2 value instead: the 15
            # promoted/new orgs of 2024-26 (4.0 no-history players each) ran
            # 1.33 below the rookie-valued model, 90% [-2.45, -0.13], i.e.
            # about -0.63 a player — in line with T2_TOP_OFFSET / 5 = -0.5,
            # which was measured independently. Established teams with 3+
            # no-history players showed no such gap (+0.58 [-0.33, +1.48]).
            established = t["partner"] and t.get("last_rating") is not None
            unk = ROOKIE if established else unk_open
            level = T2_LEVEL_ESTABLISHED if established else T2_LEVEL_NEW
            tot = 0.0
            # an open slot on a team that is not an established partner is a
            # T2-level player, not a region-average one
            if t.get("unannounced_slots") and not established:
                tot += unk_open * int(t["unannounced_slots"])
            for p in t["players"]:
                if p["status"] != "no_history":
                    if p.get("t2") and p.get("thin_w") is not None:
                        # short VCT record + a Challengers line: blend the two
                        ln = p["t2"]
                        rel = ln["rounds"] / (ln["rounds"] + T2_SHRINK_ROUNDS)
                        t2v = level + K_Z * ln["standout"] * rel
                        rec = p.get("value_record", p["value"])
                        p["value_record"] = rec
                        p["value"] = round(p["thin_w"] * rec + (1.0 - p["thin_w"]) * t2v, 3)
                        tot += p["value"] - rec
                    continue
                line = p.get("t2")
                if line:
                    # a Challengers line the year before: level + the same
                    # individual term a VCT player gets, off his T2 team
                    rel = line["rounds"] / (line["rounds"] + T2_SHRINK_ROUNDS)
                    p["individual"] = round(K_Z * line["standout"] * rel, 3)
                    p["value"] = round(level + K_Z * line["standout"] * rel, 3)
                else:
                    p["value"] = round(unk, 3)
                _ov = p.get("older_vct")
                if _ov and INDIV_INACTIVE:
                    # sat out (or played T2) last season, but has a VCT record
                    # from the season before: that individual number counts too
                    _ne = INDIV_OLDER_WEIGHT * _ov["n"]
                    _told = K_Z * _ov["zi"] * _ne / (_ne + Z_SHRINK_MAPS)
                    if line:
                        p["value"] = round(level + 0.5 * (K_Z * line["standout"] * rel + _told), 3)
                    else:
                        p["value"] = round(unk + _told, 3)
                d = p.get("direct")
                if d and OFFSEASON_DIRECT:
                    # his offseason maps for the new team, measured against
                    # team-mates of known value
                    w_ = d["n"] / (d["n"] + (DIRECT_SHRINK_MAPS or Z_SHRINK_MAPS))
                    p["no_record_value"] = p["value"]
                    p["value"] = round(w_ * d["est"] + (1.0 - w_) * p["value"], 3)
                tot += p["value"]
            raw = t["prior_base"] + tot + (t.get("star_loss") or {}).get("value", 0.0)
            t["prior_raw"] = round(raw, 4)
        # distance from the region's starting level, optionally centred on the
        # region's established teams, then spread
        centre = {}
        if PRIOR_CENTRE:
            for reg in set(t["region"] for t in doc["teams"].values()):
                dv = [t["prior_raw"] - float(t.get("region_mean") or 0.0) for t in doc["teams"].values()
                      if t["region"] == reg and t["partner"] and t.get("last_rating") is not None]
                centre[reg] = float(np.mean(dv)) if dv else 0.0
        doc["prior_centre"] = {k: round(v, 4) for k, v in centre.items()}
        # the level the spread is taken around: one common level for every
        # region ("global": the average centred prior of the established
        # teams), or each team's own region level ("region")
        cen = lambda t: t["prior_raw"] - centre.get(t["region"], 0.0)
        est = [cen(t) for t in doc["teams"].values() if t["partner"] and t.get("last_rating") is not None]
        pivot = float(np.mean(est)) if (PRIOR_SPREAD_ABOUT == "global" and est) else None
        doc["prior_pivot"] = None if pivot is None else round(pivot, 4)
        eff = {}                      # each region's level after the spread
        for reg, rm_ in regmean.items():
            eff[reg] = float(rm_) if pivot is None else pivot + PRIOR_SPREAD * (float(rm_) - pivot)
        doc["region_means_spread"] = {k: round(v, 4) for k, v in eff.items()}
        # what the older season contributes to each anchor, after the same
        # centring and spread (so prior - prior_extra is the last-season-only anchor)
        ex = {org: sum(float(p_.get("older") or 0.0) * float(p_.get("thin_w") if p_.get("thin_w") is not None else 1.0)
                       for p_ in t["players"]) for org, t in doc["teams"].items()}
        exc = {}
        if PRIOR_CENTRE:
            for reg in set(t["region"] for t in doc["teams"].values()):
                dv = [ex[o] for o, t in doc["teams"].items()
                      if t["region"] == reg and t["partner"] and t.get("last_rating") is not None]
                exc[reg] = float(np.mean(dv)) if dv else 0.0
        for org, t in doc["teams"].items():
            rm_ = float(t.get("region_mean") or 0.0)
            piv = rm_ if pivot is None else pivot
            t["prior"] = round(piv + PRIOR_SPREAD * (cen(t) - piv), 4)
            _pe = PRIOR_SPREAD * (ex[org] - exc.get(t["region"], 0.0))
            if abs(_pe) > 5e-5:
                t["prior_extra"] = round(_pe, 4)
            else:
                t.pop("prior_extra", None)
        doc["aux_priors"] = {
            org: round(eff.get(a["region"], 0.0)
                       + (T2_TOP_OFFSET if a["rated_before"] else filler), 4)
            for org, a in doc["aux"].items() if a["region"] in regmean}
        doc["filler_offset"] = round(filler, 4)
        doc["t2_top_offset"] = T2_TOP_OFFSET

    filler = FILLER_SEED
    set_priors(filler)
    # the season's own solver (its offseason games + its layer), seeded with
    # the region levels last season closed on — the timeline build's solver
    s, seed = chain.season_solver(doc)
    pday = doc["preseason_day"]
    dnum = int(np.datetime64(pday, "D").astype(int))
    n_before = s._n_hist(dnum, inclusive=False)
    n_incl = s._n_hist(dnum, inclusive=True)
    _solve = lambda n, **kw: s.solve(n, year, seed, old_chain=True, **kw)
    nmaps = defaultdict(float)
    for i in range(n_before, n_incl):
        for o in (s.games[i]["winner"], s.games[i]["loser"]):
            nmaps[o] += 1
    fresh = {org: a["region"] for org, a in doc["aux"].items()
             if not a["rated_before"] and a["region"] in regmean and org in s.tidx
             and nmaps[org] > 0}
    def mean_resid(f):
        """Unrated sides' mean solved rating minus their own prior at filler
        level f. UNWEIGHTED on purpose: weighting by maps played weights the
        sides that kept winning (they are the ones with more maps) and drags
        the level up."""
        set_priors(f)
        for org, v in doc["aux_priors"].items():
            if org in s.tidx:
                s.pre_prior[s.tidx[org]] = v
        r = _solve(n_incl)
        lv = doc.get("region_means_spread") or regmean
        return float(np.mean([r[s.tidx[o]] - (lv[rg] + f) for o, rg in fresh.items()]))

    def apply_priors(f):
        set_priors(f)
        for org, v in doc["aux_priors"].items():
            if org in s.tidx:
                s.pre_prior[s.tidx[org]] = v
        for org, t in doc["teams"].items():
            if org in s.tidx and t.get("prior") is not None:
                s.pre_prior[s.tidx[org]] = float(t["prior"])

    def shift_level(m):
        """Lower every level in the file by m (one constant for all regions)."""
        doc["level_shift"] = round(float(doc.get("level_shift", 0.0)) + float(m), 6)
        for reg in list(doc["region_means"]):
            doc["region_means"][reg] = round(float(doc["region_means"][reg]) - float(m), 6)
        for t in doc["teams"].values():
            if t.get("region_mean") is not None:
                t["region_mean"] = round(float(t["region_mean"]) - float(m), 6)
            t["prior_base"] = round(float(t["prior_base"]) - float(m), 6)
        s.pre_level = float(doc["level_shift"])

    if len(fresh) >= FILLER_MIN_SIDES:
        # secant root-find for mean_resid(f) = 0 (the curve is nearly linear)
        lo_b, hi_b = -15.0, 0.0
        f0, f1 = FILLER_SEED, FILLER_SEED - 1.0
        r0, r1 = mean_resid(f0), mean_resid(f1)
        for it in range(T2_EB_ITERS):
            if abs(r1 - r0) < 1e-9:
                break
            f2 = min(hi_b, max(lo_b, f1 - r1 * (f1 - f0) / (r1 - r0)))
            f0, r0, f1 = f1, r1, f2
            r1 = mean_resid(f1)
            if abs(f1 - f0) < 0.01:
                break
        filler = f1
        if not quiet:
            print(f"  filler level: region mean {filler:+.2f} (residual {r1:+.4f}; "
                  f"{len(fresh)} unrated sides; top-T2 level pinned at {T2_TOP_OFFSET:+.1f})")
    else:
        # too few unrated sides to estimate a level from (a past season's
        # offseason is one invitational): keep the seed level
        filler = FILLER_SEED
        if not quiet:
            print(f"  filler level: seed {filler:+.2f} ({len(fresh)} unrated side(s) — not estimated)")
    apply_priors(filler)
    full = _solve(n_incl)
    if LEVEL_CENTRE:
        # put zero at the board's average: shift every level by one constant
        # until the solved preseason ratings of the centring set average 0
        cset = [o for o, t in doc["teams"].items() if o in s.tidx
                and (LEVEL_CENTRE == "board" or t.get("partner"))]
        for _ in range(6):
            m = float(np.mean([full[s.tidx[o]] for o in cset])) if cset else 0.0
            if abs(m) < 0.002:
                break
            shift_level(m)
            apply_priors(filler)
            full = _solve(n_incl)
    no_off = _solve(n_before)                    # carried games + prior
    no_prior = _solve(n_incl, use_prior=False)   # games only
    off_maps = defaultdict(float)
    for i in range(n_before, n_incl):
        g = s.games[i]
        for o in (g["winner"], g["loser"]):
            off_maps[o] += 1
    ranked = sorted(doc["teams"], key=lambda o: -float(full[s.tidx[o]]) if o in s.tidx else 99)
    for rank, org in enumerate(ranked, 1):
        t = doc["teams"][org]
        if org not in s.tidx:
            t.update({"rating": t["prior"], "rank": rank, "offseason_maps": 0})
            continue
        i = s.tidx[org]
        t.update({"rating": round(float(full[i]), 4), "rank": rank,
                  "rating_no_offseason": round(float(no_off[i]), 4),
                  "rating_games_only": round(float(no_prior[i]), 4),
                  "offseason_effect": round(float(full[i] - no_off[i]), 4),
                  "offseason_maps": int(off_maps.get(org, 0))})
    if write:
        with open(preseason_path(year), "w") as f:
            json.dump(doc, f, ensure_ascii=False, indent=1)
    if quiet:
        return doc
    print(f"\n{'#':>2} {'team':5s} {'reg':8s} {'pre':>6s} {'last':>6s} {'prior':>6s} {'offΔ':>6s} cont offmaps")
    for org in ranked:
        t = doc["teams"][org]
        lr = f"{t['last_rating']:+.2f}" if t.get("last_rating") is not None else "   —"
        print(f"{t['rank']:2d} {org:5s} {t['region']:8s} {t['rating']:+6.2f} {lr:>6s} {t['prior']:+6.2f} "
              f"{t.get('offseason_effect', 0):+6.2f} {t['continuity']:.1f}  {t.get('offseason_maps', 0):3d}"
              f"{'' if t['partner'] else '  (open)'}")
    return doc


# ── the anchor follows the five on the server ────────────────────────────────

class LineupFollower:
    """Re-anchors a team when it is confirmed on a new five during the season.

    The preseason anchor describes the five a team opened with. When the team
    has fielded a different five in LINEUP_CONFIRM consecutive matches, the
    same logic is applied again at that point (BuildRatingTimeline
    .V6Solver.reanchor):
      * the new anchor is the team's rating that morning, moved by the value
        of the players who came in minus the value of those who went out
        (a fifth of the old team's distance from its region + the individual
        number, exactly as the preseason prior values a player), spread by
        PRIOR_SPREAD, worth LINEUP_K maps and fading with the maps played
        from there;
      * every earlier result of the team, this season's included, is weighted
        by the share of that match's five still playing and shifted for who
        left.
    Everything is read from matches played before the day being solved, so
    the walk stays causal: a change is acted on from the day after it is
    confirmed. BuildRatingTimeline.SeasonChain builds one of these per season
    whose preseason file has LINEUP_FOLLOW on."""

    def __init__(self, doc):
        import BuildRatingTimeline as BRT
        self.doc = doc
        self.year = int(doc["year"])
        prm = doc.get("params") or {}
        g = lambda k, d: prm.get(k, d)
        self.confirm = int(g("LINEUP_CONFIRM", LINEUP_CONFIRM))
        self.k = float(g("LINEUP_K", LINEUP_K))
        self.spread = float(g("PRIOR_SPREAD", 1.0))
        if g("LINEUP_SPREAD", None) is not None:
            self.spread = float(g("LINEUP_SPREAD", None))
        self.min_changed = int(g("LINEUP_MIN_CHANGED", 1))
        self.reweight = bool(g("LINEUP_REWEIGHT", True))
        self.value_rule = g("LINEUP_VALUE", "legacy")
        self.anchor_rule = g("LINEUP_ANCHOR", "reset")
        self.a_team = float(g("A_TEAM", A_TEAM))
        self.kz = float(g("K_Z", K_Z))
        self.shrink = float(g("Z_SHRINK_MAPS", Z_SHRINK_MAPS))
        self.wl = float(g("WHO_LEFT_WEIGHT", WHO_LEFT_WEIGHT))
        self.rookie = float(g("ROOKIE", ROOKIE))
        self.t2_level = float(g("T2_LEVEL_ESTABLISHED", T2_LEVEL_ESTABLISHED))
        self.t2_shrink = float(g("T2_SHRINK_ROUNDS", T2_SHRINK_ROUNDS))
        self.xcred = float(g("CROSS_REGION_CREDIT", CROSS_REGION_CREDIT))
        self.min_maps = int(g("MIN_PLAYER_MAPS", MIN_PLAYER_MAPS))
        self.window = int(g("PLAYER_WINDOW_D", PLAYER_WINDOW_D))
        measure = g("INDIVIDUAL_MEASURE", INDIVIDUAL_MEASURE)
        scale = float(g("DAMAGE_SCALE", DAMAGE_SCALE))
        self.xoff = doc.get("xregion_offsets_asof") or {}
        self.reg_of = dict(BRT.ORG_REGIONS)
        self.t2 = load_challengers(self.year - 1)

        ids = [e["id"] for e in MTF.ALL_EVENTS] + list(RECORD_ONLY_EVENTS) + list(doc.get("offseason_events", []))
        a = _map_rows(ids)
        dates = json.load(open(os.path.join(DATA_DIR, "match_dates.json")))
        a["date"] = a["MatchID"].astype(str).map(dates)
        a = a[a["date"].notna() & a["ProfileURL"].notna()].copy()
        # the five of a match = the five with the most maps in it; the full
        # set (a sixth who came on for a map) is what overlap is measured on
        cnt = a.groupby(["MatchID", "Org", "ProfileURL"]).size().reset_index(name="n")
        self.five, self.match_set = {}, {}
        for (mid, org), grp in cnt.groupby(["MatchID", "Org"]):
            top = grp.sort_values(["n", "ProfileURL"], ascending=[False, True])
            self.five[(int(mid), org)] = frozenset(top["ProfileURL"].head(5))
            self.match_set[(int(mid), org)] = set(top["ProfileURL"])
        # per-map individual numbers (the preseason model's own definition)
        statless = bool(g("STATLESS_ROWS", False))
        h = (a if statless else a[a["r"].notna()]).copy()
        grp = h.groupby(["MatchID", "MapNum", "Org"])
        h["z"] = h["r"] - grp["r"].transform("mean")
        z_acs = float(g("ACS_SCALE", ACS_SCALE)) * (h["acs"] - grp["acs"].transform("mean"))
        if measure == "adr":
            h["zi"] = (scale * (h["adr"] - grp["adr"].transform("mean"))).fillna(h["z"])
        else:
            h["zi"] = h["z"]
        if statless:
            h["zi"] = h["zi"].fillna(z_acs)
        self.h = h[["ProfileURL", "Org", "date", "zi", "MatchID", "MapNum"]].sort_values("date").reset_index(drop=True)
        # every side of every map: who played and their number (for the direct comparison)
        self._side = {k: list(zip(grp_["ProfileURL"], grp_["zi"]))
                      for k, grp_ in self.h.groupby(["MatchID", "MapNum", "Org"])}
        self._w = self.h.iloc[0:0]

        self.cur = {org: frozenset(p["url"] for p in t.get("players", []))
                    for org, t in doc.get("teams", {}).items() if len(t.get("players", [])) >= 5}
        self.pending = {}
        self.done = None
        self._seen = set()
        self.log = []

    # -- individual numbers as they stood on a given morning --------------------
    def _numbers(self, day_s, rated):
        lo = (datetime.strptime(day_s, "%Y-%m-%d") - timedelta(days=self.window)).strftime("%Y-%m-%d")
        h = self.h
        w = h[(h["date"] >= lo) & (h["date"] < day_s) & h["Org"].isin(rated)]
        self._w = w
        po = w.groupby(["ProfileURL", "Org"])["zi"].agg(["mean", "count"])
        zo = {k: (v["mean"] * v["count"] / (v["count"] + self.shrink) if v["count"] else 0.0)
              for k, v in po.to_dict("index").items()}
        pp = w.groupby("ProfileURL")["zi"].agg(["mean", "count", "size"])
        zp = {k: ((v["mean"] * v["count"] / (v["count"] + self.shrink) if v["count"] else 0.0), int(v["size"]))
              for k, v in pp.to_dict("index").items()}
        main = {}
        for (pu, org), nn in w.groupby(["ProfileURL", "Org"]).size().items():
            if pu not in main or nn > main[pu][1]:
                main[pu] = (org, nn)
        return zo, zp, {k: v[0] for k, v in main.items()}

    def before_day(self, solver, day_s, n_before):
        if self.done is None:
            # start reading matches from the season's first game
            self.done = int(np.searchsorted(solver.g_date, f"{self.year}-01-01", side="left"))
        fresh = []
        for i in range(self.done, n_before):
            gm = solver.games[i]
            if solver.is_pre[i] or gm["date_s"][:4] != str(self.year):
                continue
            for org in (gm["winner"], gm["loser"]):
                key = (gm["match_id"], org)
                if org in self.cur and key not in self._seen:
                    self._seen.add(key)
                    fresh.append((key, gm["date_s"]))
        self.done = max(self.done, n_before)
        changes = []
        for (mid, org), mday in fresh:
            five = self.five.get((mid, org))
            if not five or len(five) < 5:
                continue
            if five == self.cur[org] or len(five - self.cur[org]) < self.min_changed:
                self.pending.pop(org, None)
                continue
            pf, n, d0 = self.pending.get(org, (None, 0, mday))
            if pf == five:
                n += 1
            else:
                n, d0 = 1, mday
            self.pending[org] = (five, n, d0)
            if n >= self.confirm:
                changes.append((org, five, d0))
                self.pending.pop(org, None)
        if not changes:
            return
        r_now = solver.solve(n_before, self.year, solver._chain)
        rated = {t for t, rows in solver.team_game_rows.items() if rows and rows[0] < n_before}
        zo, zp, main = self._numbers(day_s, rated)
        # each region's level this morning: its board teams' average rating
        lvl = {}
        for reg in set(t.get("region") for t in self.doc["teams"].values()):
            v = [r_now[solver.tidx[o]] for o, t in self.doc["teams"].items()
                 if t.get("region") == reg and t.get("partner") and o in solver.tidx]
            if v:
                lvl[reg] = float(np.mean(v))
        for org, five, d0 in changes:
            self._apply(solver, org, five, n_before, day_s, r_now, zo, zp, main, lvl, d0)

    def _value_record(self, solver, org, reg, pu, r_now, zo, lvl, own_gap, first_day, old_five):
        """An incoming player by the preseason rules. His record is what he
        played before this stint with `org` began (first_day)."""
        w = self._w
        rows = w[w["ProfileURL"] == pu]
        stint = rows[(rows["Org"] == org) & (rows["date"] >= first_day)]
        rec = rows.drop(stint.index)
        if len(rec) < self.min_maps:
            line = self.t2.get(_player_id(pu))
            if line:
                rel = line["rounds"] / (line["rounds"] + self.t2_shrink)
                val = self.t2_level + self.kz * line["standout"] * rel
            else:
                val = self.rookie
            ests = []
            for mid, mp, zi in zip(stint["MatchID"], stint["MapNum"], stint["zi"]):
                if zi != zi:
                    continue
                known = [(self.a_team * own_gap / 5.0 + self.kz * zo.get((u, org), 0.0), z)
                         for u, z in self._side.get((mid, mp, org), []) if u != pu and u in old_five and z == z]
                if len(known) >= 2:
                    ests.append(float(np.mean([v for v, _ in known]))
                                + self.kz * (float(zi) - float(np.mean([z for _, z in known]))))
            if ests:
                wgt = len(ests) / (len(ests) + self.shrink)
                val = wgt * float(np.mean(ests)) + (1.0 - wgt) * val
            return val
        base, nn = 0.0, 0
        for o, c in rec.groupby("Org").size().items():
            if o == org:
                gap = own_gap
            elif o in solver.tidx:
                o_reg = self.reg_of.get(o) or reg
                gap = float(r_now[solver.tidx[o]]) - lvl.get(o_reg, lvl.get(reg, 0.0))
                if o_reg != reg and o_reg in lvl and reg in lvl:
                    gap += self.xcred * ((lvl[o_reg] + float(self.xoff.get(o_reg, 0.0)))
                                         - (lvl[reg] + float(self.xoff.get(reg, 0.0))))
            else:
                gap = 0.0
            base += gap * c
            nn += c
        nz = int(rows["zi"].notna().sum())
        zs = float(rows["zi"].mean()) * nz / (nz + self.shrink) if nz else 0.0
        return self.a_team * (base / nn) / 5.0 + self.kz * zs

    def _value(self, solver, org, reg, pu, r_now, zo, zp, main, lvl, leaving, first_day=None, old_five=()):
        """What one player is worth to `org`, the preseason prior's way."""
        t = solver.tidx[org]
        own_gap = float(r_now[t]) - lvl.get(reg, 0.0)
        if leaving:
            return self.a_team * own_gap / 5.0 + self.kz * zo.get((pu, org), 0.0)
        if self.value_rule == "record" and first_day is not None:
            return self._value_record(solver, org, reg, pu, r_now, zo, lvl, own_gap, first_day, old_five)
        st = zp.get(pu)
        if not st or st[1] < self.min_maps:
            line = self.t2.get(_player_id(pu))
            if line:
                rel = line["rounds"] / (line["rounds"] + self.t2_shrink)
                return self.t2_level + self.kz * line["standout"] * rel
            return self.rookie
        from_org = main.get(pu)
        if from_org == org or from_org not in solver.tidx:
            base = own_gap if from_org == org else 0.0
        else:
            o_reg = self.reg_of.get(from_org) or reg
            base = float(r_now[solver.tidx[from_org]]) - lvl.get(o_reg, lvl.get(reg, 0.0))
            if o_reg != reg and o_reg in lvl and reg in lvl:
                base += self.xcred * ((lvl[o_reg] + float(self.xoff.get(o_reg, 0.0)))
                                      - (lvl[reg] + float(self.xoff.get(reg, 0.0))))
        return self.a_team * base / 5.0 + self.kz * st[0]

    def _apply(self, solver, org, five, n_before, day_s, r_now, zo, zp, main, lvl, first_day=None):
        old = self.cur[org]
        reg = (self.doc["teams"].get(org) or {}).get("region") or self.reg_of.get(org) or ""
        ins, outs = five - old, old - five
        v_in = sum(self._value(solver, org, reg, pu, r_now, zo, zp, main, lvl, False, first_day, old) for pu in ins)
        v_out = sum(self._value(solver, org, reg, pu, r_now, zo, zp, main, lvl, True) for pu in outs)
        t = solver.tidx[org]
        swap = self.spread * (v_in - v_out)
        anchor = float(r_now[t]) + swap
        k_new, keep_fade = self.k, False
        share = min(len(ins), 5) / 5.0
        if self.anchor_rule == "scaled":
            k_new = self.k * share
        elif self.anchor_rule in ("shift", "blend"):
            k_rem = solver.anchor_weight(org, n_before)
            old_anchor = float(solver.pre_prior[t]) if k_rem > 0 else float(r_now[t])
            if self.anchor_rule == "shift":
                anchor, keep_fade = old_anchor + swap, True
            else:
                k_add = self.k * share
                tot = k_rem + k_add
                anchor = (k_rem * (old_anchor + swap) + k_add * (float(r_now[t]) + swap)) / tot if tot > 0 else anchor
                k_new = tot
        overlap, shift = {}, {}
        for i in solver.team_game_rows[org]:
            if i >= n_before:
                break
            if not self.reweight:
                # leave the earlier results exactly as they were weighted
                won = solver.games[i]["winner"] == org
                overlap[i] = float(solver.pre_cw[i] if won else solver.pre_cl[i])
                sh0 = float(solver.pre_adj_w[i] if won else solver.pre_adj_l[i])
                if sh0:
                    shift[i] = sh0
                continue
            ms = self.match_set.get((solver.games[i]["match_id"], org))
            if not ms:
                continue
            keep = ms & five
            overlap[i] = min(len(keep) / 5.0, 1.0)
            if self.wl and keep and len(keep) != len(ms):
                sft = (sum(zo.get((u, org), 0.0) for u in keep)
                       - len(keep) / len(ms) * sum(zo.get((u, org), 0.0) for u in ms))
                if abs(sft) > 1e-9:
                    shift[i] = self.wl * self.kz * sft
        solver.reanchor(org, n_before, anchor, k_new, overlap, shift, keep_fade=keep_fade)
        self.cur[org] = five
        self.log.append({"date": day_s, "org": org, "in": sorted(str(u).rstrip("/").split("/")[-1] for u in ins),
                         "out": sorted(str(u).rstrip("/").split("/")[-1] for u in outs),
                         "rating_before": round(float(r_now[t]), 3), "anchor": round(anchor, 3),
                         "value_in": round(float(v_in), 3), "value_out": round(float(v_out), 3)})


FIRST_LAYER_SEASON = 2024   # the first season with a season before it on disk (2023)


def build_chain(years=None, write=False, quiet=True, today_s=None):
    """Build every season's preseason file in order, each from the chain so
    far, and return the finished season chain. Season N's file is built from
    season N-1's closing ratings AS THE CHAIN RATED THEM, so past seasons are
    rated the way the live season is: a preseason anchor that fades as the
    season's maps are played, then that season's close feeds the next."""
    import BuildRatingTimeline as BRT
    years = list(years or range(FIRST_LAYER_SEASON, MTF.CURRENT_SEASON + 1))
    chain = BRT.SeasonChain(docs={}, today_s=today_s)
    for y in years:
        doc = build_priors(y, chain=chain, write=write, quiet=quiet)
        doc = finalize(y, chain=chain, doc=doc, write=write, quiet=quiet)
        chain.add_season(doc)
    return chain


if __name__ == "__main__":
    year = MTF.CURRENT_SEASON
    if "--history" in sys.argv:
        # every season from the first one that has a predecessor on disk
        build_chain(write=True, quiet=False)
    else:
        if "--scrape-rosters" in sys.argv:
            scrape_rosters(year)
        build_priors(year)
        finalize(year)
