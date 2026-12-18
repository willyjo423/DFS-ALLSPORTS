"""How much of the field will own each player.

The measurement used to be closed
---------------------------------
DraftKings' standings endpoint returns a login page to a script - identically
139,263 bytes for a 182,000-entry contest and a 52,000-entry one, which is how
you know it is one generic wall rather than data. So for the whole life of this
module ownership was modelled against nothing, and the docstring said so.

That changed. A finished contest's standings CSV, exported from the browser,
carries a `%Drafted` column per player. One real board is now in hand:

    DK NFL Showdown, DET @ BUF, contest 195775024, 784 entries,
    58 priced players, 29 of them also on our published board.

Everything below is fitted against it. The numbers in CALIBRATION are the
actual field ownership from that contest and `check_calibration` re-scores the
model against them, so the claims in this docstring are executable rather than
editorial.

What the real board proved wrong
--------------------------------
The old version led with points and then leaned hard on points-per-dollar
(VALUE_WEIGHT 0.80, second-heaviest term). Measured against the field, value
is not weakly predictive - it is predictive with the WRONG SIGN:

    Spearman correlation with actual ownership, 29 players
        projected points alone      +0.86
        salary alone                +0.81
        points per $1,000           -0.42      <-- the old second-heaviest term
        the old blended appeal      +0.46

The field does not hunt value on a showdown slate. It rosters the expensive,
obvious players, and it rosters them roughly in projection order. Value is
what a model thinks a lineup should be built from; it is not what the person
clicking through the lobby in four minutes is looking at. Feeding it in with a
positive coefficient dragged the cheap end of the board up and the good players
down, and cost about half of the available rank correlation.

Two consequences, both visible in the contest:

  * Ownership was spread far too flat. The old model put 20% of all ownership
    on the cheapest fifteen players; the field put 8%. It had Ty Johnson at
    17.1% (actual 0.1%), Tyler Conklin 14.6% (actual 0.3%), Greg Dortch 15.6%
    (actual 1.1%). Nobody rosters the fourth tight end.

  * The genuinely popular players were called as contrarian. Dalton Kincaid
    came out at 6.4% against an actual 50.9%; DJ Moore 8.3% against 43.4%;
    Sam LaPorta 27.2% against 50.9%.

Retuning CONCENTRATION does not fix any of this, and that is worth stating
plainly because the old docstring named it as "the first thing to calibrate if
a real ownership file ever arrives". It was the wrong thing. Sweeping the
temperature from 0.5 to 6.0 moves mean absolute error from 12.6pp to 12.5pp -
temperature changes how steep a ranking is, and this ranking was not steep in
the wrong way, it was in the wrong ORDER. No temperature repairs an ordering.

What replaced it
----------------
Projected points, plus salary as its own positive term, plus a punt bonus that
now only reaches players with a real projection. Fitted by grid search on the
board above, minimising KL(actual || model) - not mean absolute error, because
MAE on a board where half the pool is owned near zero is minimised by staying
flat, which is the exact failure being repaired.

                          old        new     actual
    KL(actual||model)     0.427      0.179      -
    mean abs error        12.0pp      9.9pp     -
    Spearman rho           0.46       0.87      -
    share on top 8          62%        75%      74%
    share on bottom 15      20%        11%       8%

What this fit does NOT cover
----------------------------
One slate, one sport, one game type, 29 players. Specifically untested:

  * Classic boards. The scale constraint (`slot_demand`) is arithmetic and
    still holds, but the shape coefficients are fitted on showdown only.
  * MLB. The same contest export exists for MLB and has not been joined yet.
  * The ceiling term. The published board carries no ceiling column, so
    ceiling could not be separated from the median. It is folded into the
    points term at a fixed blend rather than given a free coefficient, which
    keeps the fitted points:salary ratio intact instead of quietly changing it.

Why it matters even as an estimate
----------------------------------
A tournament is not won by a good lineup; it is won by a good lineup nobody
else had. The same contest shows what the old errors cost: Jared Goff was
modelled at 59.2% owned, came in at 23.5%, and scored 32.78 - the largest
leverage play on the slate, and the model had it marked as chalk. He was in
four of the top five lineups.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .spec import FLEX_SLOTS as O_FLEX_SLOTS

log = logging.getLogger(__name__)

# How sharply the field concentrates. Fitted, not eyeballed: grid search over
# 0.20-4.00 against the DET @ BUF contest, minimising KL(actual || model).
# The surface is shallow - anything from 0.7 to 1.1 scores within 0.01 KL - so
# this is not a knife-edge value, which is the honest thing to say about a
# parameter fitted on a single board.
CONCENTRATION = 0.90

# The field's preferences. Three terms now, where there were five.
#
# POINTS leads, as it always did, and on the real board it is the single best
# predictor available (rho +0.86 on its own).
#
# SALARY is new and replaces VALUE outright. Ownership rises with price, near
# monotonically (rho +0.81), because expensive players are the ones the field
# has heard of and the ones the projections it reads also like. The old model
# had no term for this at all - it had a small STUD_BONUS at the very top and
# a points-per-dollar term pulling the opposite way everywhere else.
#
# VALUE is gone. Not down-weighted, gone. See the docstring: measured against a
# real field it correlates -0.42 with ownership. A term that points backwards
# is worse than a missing one.
POINTS_WEIGHT = 1.00
SALARY_WEIGHT = 0.80
PUNT_BONUS = 0.80

# Ceiling, folded into the points term rather than given its own coefficient.
# Tournament players do chase upside, but the published board carries no
# ceiling column, so a free coefficient for it could not be fitted and adding
# an unfitted one would silently change the points:salary ratio that WAS
# fitted. This blend keeps that ratio and still lets upside move a player.
CEILING_BLEND = 0.20

# A punt is played for salary relief, but only when the cheap player might
# actually score. The old gate was the 35th percentile of projection, which on
# a 35-man showdown board admits most of the bench; the fit wanted it at the
# 60th. Frank Gore Jr. at $400 was 21.3% owned on the real board, so genuine
# punts exist - they are just much rarer than the old gate allowed.
PUNT_PROJECTION_GATE = 0.60
PUNT_SALARY_PCT = 0.15

# CLASSIC SLATES ARE A DIFFERENT FIELD, AND MEASURABLY SO.
#
# Everything above was fitted on one SHOWDOWN board, where the field buys the
# famous, expensive players and value points the wrong way. Classic is the
# opposite game: eight or nine slots under one cap means everybody is hunting
# the cheap player whose projection outruns his price, and the top of a
# classic board is value plays, not stars.
#
# Measured on a real DK NBA classic main slate (2026-11-16, 7 games, 81-player
# pool, a $12K GPP's %Drafted for every player down to 4.7%):
#
#     Spearman rho with actual ownership     shape (top 8 share)
#       showdown weights (pts + .8 salary)   0.25      0.54-0.74
#       classic weights  (pts + 1.0 value)   0.47      0.47      actual 0.49
#     KL(actual||model)                      1.50 -> 0.51
#
# Salary dropped out of the fit entirely (best weight 0.0) and the field is
# FLATTER than the showdown temperature implies - the best concentration was
# at the bottom of the grid, so 0.5 is a ceiling on steepness, not a precise
# value. One slate, one sport: treat these as the starting point that
# fit_ownership.py replaces as soon as a classic contest export from the
# sport itself is dropped in.
CLASSIC_POINTS_WEIGHT = 1.00
CLASSIC_SALARY_WEIGHT = 0.00
CLASSIC_VALUE_WEIGHT = 1.00
CLASSIC_CONCENTRATION = 0.50
CLASSIC_DKPPG_WEIGHT = 0.0
CLASSIC_IMPLIED_WEIGHT = 0.0
# Some positions are chosen more decisively than others: the field crowds
# onto a handful of goalies far harder than onto skaters. Per-position
# overrides of the concentration, from real contests where we have them.
CLASSIC_POSITION_CONCENTRATION: dict = {}


def slot_demand(roster: dict) -> dict[str, float]:
    """How many of each position a single entry must field.

    This is where the scale comes from, and it is the one part of this module
    that is arithmetic rather than fitted. A classic lineup holds exactly one
    quarterback, so quarterback ownership across the slate sums to exactly 1.0
    - and any model that produces something else is wrong in a way that can be
    checked rather than argued about.
    """
    slots = roster["slots"]
    flex_positions = list(roster.get("flex_positions") or [])
    demand: dict[str, float] = {}
    # FLEX_SLOTS rather than a tuple of names written out here. The literal
    # tuple this replaced listed FLEX and UTIL and not SFLEX, so college
    # football's superflex was counted as a required position called "SFLEX" -
    # a position no player holds, so its demand went to a phantom while the
    # real flex demand was understated by half. That is not a crash; it is
    # every CFB ownership number being quietly wrong.
    for s in slots:
        if s in O_FLEX_SLOTS or s == "CPT":
            continue
        demand[s] = demand.get(s, 0.0) + 1.0

    # The HARD minimum per position, before any flex is shared out: how many
    # of each a lineup must field whatever else it does. Kept because an
    # explicit override has to respect it.
    required = dict(demand)

    spare = sum(1 for s in slots if s in O_FLEX_SLOTS)
    if spare and not flex_positions:
        # Spare slots with nothing declared eligible for them. There is no
        # position to attribute that demand to, so the total cannot reach the
        # roster size and the check at the bottom will say so loudly.
        #
        # The one roster shaped like this is SHOWDOWN - every slot drawn from
        # the whole board - and `project` never calls this function for one: it
        # short-circuits on "CPT" in slots and scales the whole board to the
        # roster size directly. So this branch means a roster has flex slots
        # and forgot to say who may fill them, which is worth reporting rather
        # than returning a silent zero for.
        log.error("this roster has %d flex slot(s) and an EMPTY "
                  "flex_positions, so there is no position to attribute their "
                  "demand to. Showdown is handled separately; any other "
                  "roster shaped like this needs flex_positions filled in.",
                  spare)
    if spare and flex_positions:
        # A flex is shared. Split it by how much of the flex-eligible pool each
        # position represents, which is closer to how a field actually fills it
        # than splitting evenly would be.
        #
        # THE EVEN-SPLIT FALLBACK WAS UNREACHABLE AND THE EFFECT WAS SILENT.
        # Written as `total = sum(...) or float(len(flex_positions))`, total
        # was never zero, so `if total else 1/len(...)` never fired - and when
        # no flex-eligible position is ALSO a required slot, every `share`
        # came out as 0/len = 0 and the spare slots were handed no demand at
        # all. A roster whose every slot is flex totalled 0.0, which is every
        # ownership number on that board divided by nothing.
        base = {p: demand.get(p, 0.0) for p in flex_positions}
        total = sum(base.values())
        for p in flex_positions:
            share = (base[p] / total) if total > 0 else 1.0 / len(flex_positions)
            demand[p] = demand.get(p, 0.0) + spare * share

    # The total is load-bearing: it is what every ownership number is scaled
    # to, so whatever happens below has to leave it equal to the roster size.
    want = float(sum(1 for s in slots if s != "CPT"))

    def _rebalance(d: dict[str, float], pinned: set[str]) -> dict[str, float]:
        """Scale everything not pinned so the total comes back to `want`."""
        left = want - sum(d[p] for p in pinned if p in d)
        free = {p: v for p, v in d.items() if p not in pinned}
        have = sum(free.values())
        if left < -1e-9:
            log.error("the pinned position demands already total %.2f on a "
                      "%d-man roster, so they cannot all be satisfied; "
                      "leaving the arithmetic alone", want - left, int(want))
            return d
        if have <= 0:
            if left > 1e-9:
                log.error("nothing is left to carry %.2f roster spots after "
                          "the pinned demands; leaving the arithmetic alone",
                          left)
                return d
            return d
        scale = left / have
        out = dict(d)
        for p in free:
            out[p] = free[p] * scale
        return out

    # A sport may state the demand it has MEASURED, instead of leaving it to
    # the flex-pool-share split above.
    #
    # College football is why this exists. The superflex takes a quarterback,
    # a runner or a receiver, so the share split hands quarterbacks about 1.33
    # per lineup - they are roughly a third of the eligible pool. The field
    # does not play it that way at all: two quarterbacks IS the shape of the
    # format, and a quarterback fills the superflex in the large majority of
    # entries. Scaling quarterback ownership to 1.33 when the field rosters
    # nearer 1.9 understates every quarterback on the board by a third and
    # overstates every running back and receiver to pay for it - which lands
    # directly on leverage, since leverage is a projection rank minus an
    # ownership rank.
    #
    # Only a measured number belongs here. A guess wearing a measurement's
    # clothes is worse than the arithmetic it replaces, because the arithmetic
    # is at least checkable from the roster rules alone.
    override = {str(p): float(v)
                for p, v in (roster.get("position_demand") or {}).items()
                if str(p) in demand}
    # A negative or impossible override is refused rather than applied.
    # `_rebalance` only guarded its own total, so a `position_demand` of -1
    # passed slot_demand's self-check - the total still came to 8.000 - and
    # then `_allocate(want=-1)` returned zeros for that position, leaving the
    # ownership actually produced summing to 9.0 on an eight-man roster. A
    # wrong number that the self-check calls right is worse than no check.
    # The bound is not 0-to-roster-size: it is "at least the required minimum
    # for this position, and no more than the roster size minus every OTHER
    # position's required minimum". A demand of 8 quarterbacks on an eight-man
    # roster that also requires two backs and three receivers is arithmetically
    # impossible, and the looser bound let it through - `_rebalance` then had
    # nothing left to distribute, logged, and returned a total of 2.0 on an
    # eight-man roster.
    bad = {}
    for p, v in override.items():
        lo = required.get(p, 0.0)
        hi = want - sum(c for q, c in required.items() if q != p)
        if not (lo - 1e-9 <= v <= hi + 1e-9):
            bad[p] = (v, lo, hi)
    if bad:
        log.error("these position_demand values are arithmetically impossible "
                  "on a %g-man roster and are IGNORED: %s", want,
                  ", ".join(f"{p}={v:g} (must be {lo:g} to {hi:g})"
                            for p, (v, lo, hi) in sorted(bad.items())))
        override = {p: v for p, v in override.items() if p not in bad}
    if override:
        demand.update(override)
        demand = _rebalance(demand, set(override))

    # A position with a hard ceiling cannot be demanded above it, and whatever
    # the clip takes away has to go somewhere or the total stops matching the
    # roster. A roster that capped quarterbacks at one while leaving them
    # flex-eligible would otherwise have been handed an impossible 1.33.
    # ITERATED, because one pass is not enough. Rebalancing to restore the
    # total pushes demand ONTO the uncapped positions, and a ceiling that did
    # not bind before the rebalance can bind after it: a QB cap of 1.4 against
    # a share-split demand of 1.5 came out of a single pass at 1.5, over its
    # own ceiling. Three passes is ample for the handful of positions any
    # roster has, and the loop reports if it has not settled.
    caps = {str(p): float(v)
            for p, v in (roster.get("max_position") or {}).items()
            if str(p) in demand}
    pinned = set(override)
    for _ in range(3):
        clipped = {p: min(demand[p], c) for p, c in caps.items()
                   if demand[p] > c + 1e-9}
        if not clipped:
            break
        log.info("per-position ceilings bind: %s", ", ".join(
            f"{p} {demand[p]:.2f}->{c:.2f}" for p, c in clipped.items()))
        demand.update(clipped)
        pinned |= set(clipped)
        demand = _rebalance(demand, pinned)
    over = {p: (demand[p], c) for p, c in caps.items()
            if demand[p] > c + 1e-6}
    if over:
        log.error("position demand is still above its ceiling after three "
                  "rebalances, so ownership at %s will be scaled to more of "
                  "them than a lineup may hold: %s", ", ".join(sorted(over)),
                  ", ".join(f"{p} {d:.2f} > {c:.2f}"
                            for p, (d, c) in sorted(over.items())))

    total = sum(demand.values())
    if abs(total - want) > 1e-6:
        log.error("position demand totals %.3f on a %d-man roster. Every "
                  "ownership number is scaled to this, so it being wrong is "
                  "every ownership number being wrong: %s",
                  total, int(want),
                  ", ".join(f"{p} {v:.2f}" for p, v in sorted(demand.items())))
    return demand


def appeal(pool: pd.DataFrame, classic: bool = False) -> pd.Series:
    """How attractive each player looks to somebody building a lineup fast.

    Built from what the field demonstrably responds to - projected points and
    price - rather than from what a model thinks is efficient. That distinction
    used to be stated as a principle and implemented backwards; it is now
    implemented the way the measured board says.
    """
    salary = pd.to_numeric(pool["salary"], errors="coerce")

    def column(name: str) -> pd.Series:
        """A numeric Series aligned to the pool, whether or not the column
        exists. `pool.get(name)` returns None for a missing column and
        `pd.to_numeric(None)` returns a bare scalar, not a Series - which is
        how the first version of this turned a missing column into an
        AttributeError two calls later instead of an empty column here."""
        if name not in pool.columns:
            return pd.Series(np.nan, index=pool.index, dtype=float)
        return pd.to_numeric(pool[name], errors="coerce")

    # The AVAILABILITY-ADJUSTED projection, not the conditional one. The field
    # does not roster a player who is not playing, however good he is when he
    # does - so ownership has to be driven by the unconditional expectation.
    # Reading the conditional median here would have made a doubtful star look
    # like the chalk of the slate.
    median = column("mean")
    if median.isna().all():
        median = column("median")
    median = median.fillna(0.0)

    ceiling = column("ceiling")
    if "p_play" in pool.columns:
        ceiling = ceiling * column("p_play").fillna(1.0)
    ceiling = ceiling.fillna(median)

    # One points term, with upside blended in at a fixed weight. See
    # CEILING_BLEND for why this is not a separate coefficient.
    points = (1.0 - CEILING_BLEND) * median + CEILING_BLEND * ceiling

    def z(s: pd.Series) -> pd.Series:
        sd = float(s.std(ddof=0))
        return (s - float(s.mean())) / sd if sd > 1e-9 else s * 0.0

    if classic:
        # Value as the field computes it: median points per $1,000.
        value = (median / (salary / 1000.0)).replace([np.inf, -np.inf], np.nan)
        score = (CLASSIC_POINTS_WEIGHT * z(points)
                 + CLASSIC_SALARY_WEIGHT * z(salary.fillna(0.0))
                 + CLASSIC_VALUE_WEIGHT * z(value.fillna(0.0)))
        # What the field SEES rather than what we project: DraftKings' own
        # season average beside the salary in the lobby, and the Vegas team
        # total every content site leads with. Zero until fitted on real
        # contests, so an unfitted sport behaves exactly as before.
        if CLASSIC_DKPPG_WEIGHT and "dkppg" in pool.columns:
            dkv = (column("dkppg") / (salary / 1000.0)).replace([np.inf, -np.inf], np.nan)
            # A board with no season averages (RotoWire's NHL feed carries
            # none) would turn every score into NaN and every player into the
            # same ownership. Skip the term unless most of the board has it.
            if dkv.notna().mean() >= 0.5:
                score = score + CLASSIC_DKPPG_WEIGHT * z(dkv.fillna(dkv.median()))
        if CLASSIC_IMPLIED_WEIGHT and "implied" in pool.columns:
            imp = column("implied")
            if imp.notna().mean() >= 0.5:
                score = score + CLASSIC_IMPLIED_WEIGHT * z(imp.fillna(imp.median()))
        if "playing" in pool.columns:
            score = score.mask(pool["playing"].isin(("out", "doubtful")), -1e9)
        return score

    score = POINTS_WEIGHT * z(points) + SALARY_WEIGHT * z(salary.fillna(0.0))

    # The punt bonus, gated on a real projection. Without the gate the bonus
    # lands hardest on exactly the players who will not take a snap, which is
    # how an early version of this module arrived at a board led by long
    # snappers at 65% ownership.
    rank = salary.rank(pct=True)
    usable = median >= float(median.quantile(PUNT_PROJECTION_GATE))
    score = score + PUNT_BONUS * ((rank <= PUNT_SALARY_PCT) & usable).astype(float)

    # A player nobody can use is owned by nobody, whatever his price implies.
    if "playing" in pool.columns:
        score = score.mask(pool["playing"].isin(("out", "doubtful")), -1e9)
    return score


# No single player is ever owned by two-thirds of a field at one roster slot.
# On the DET @ BUF board Josh Allen was 62.5% in the flex and 24.0% at captain,
# so 86.5% across the six slots - which is why this cap is applied to the
# allocation and not to a per-slot share, and why the fit still preferred 0.65
# over 0.80 or 0.95 when it was allowed to choose.
MAX_OWNERSHIP = 0.65


def _allocate(scores: np.ndarray, want: float,
              concentration: float) -> np.ndarray:
    """Shape from the softmax, scale from the roster, cap applied honestly.

    The cap is the awkward part. Clipping a player at 65% removes ownership
    that the roster constraint says must exist somewhere - every entry still
    fields that slot - so the excess is pushed onto the players who are not at
    the cap, repeatedly until it settles. An earlier version redistributed
    across the WHOLE board instead of within the constrained group, which broke
    the very sums that make this model more than a guess: quarterback ownership
    came out at 128% when exactly one quarterback is in every lineup.
    """
    n = len(scores)
    if n == 0 or want <= 0:
        return np.zeros(n)
    out = _softmax(scores, concentration) * want

    # The cap has to be feasible or the redistribution below never settles.
    # If the pool is smaller than the roster demands - six showdown slots
    # against eight priced players, say - then every player must be owned
    # above 65% by arithmetic, and holding the cap there would push the excess
    # round the board fifty times and then return values ABOVE the cap anyway,
    # which is what the old `min(MAX_OWNERSHIP, ...)` line silently did. It
    # read as if it lowered the cap on a tiny slate; its condition was
    # `want < n * 1e-9`, which is never true for a real board, so it was dead
    # code that evaluated to MAX_OWNERSHIP every time.
    if want > n * MAX_OWNERSHIP:
        # Infeasible: every player must sit above the cap for the roster to
        # fill, so there is exactly one answer and it is uniform. Returning it
        # directly also avoids the iteration below converging only
        # geometrically onto it and leaving a value a hair over the cap.
        log.warning("ownership cap raised from %.0f%% to %.0f%%: %d players "
                    "cannot fill %.1f roster slots without it",
                    100 * MAX_OWNERSHIP, 100 * want / n, n, want)
        return np.full(n, want / n)
    cap = MAX_OWNERSHIP

    for _ in range(50):
        over = out > cap + 1e-12
        if not over.any():
            break
        excess = float((out[over] - cap).sum())
        out[over] = cap
        room = ~over
        if not room.any() or out[room].sum() <= 0:
            # Everyone is at the cap; the demand cannot be met without
            # exceeding it, which means the slate is smaller than the roster.
            break
        out[room] += excess * (out[room] / out[room].sum())
    return out


def project(pool: pd.DataFrame, roster: dict,
            concentration: float | None = None) -> pd.Series:
    """Projected ownership per player, as a fraction of the field.

    Softmax of appeal within each position, scaled so the position sums to
    what a lineup actually demands. The softmax supplies the shape; the roster
    supplies the scale.
    """
    showdown = "CPT" in roster["slots"]
    score = appeal(pool, classic=not showdown)
    if concentration is None:
        concentration = CONCENTRATION if showdown else CLASSIC_CONCENTRATION
    out = pd.Series(0.0, index=pool.index, dtype=float)

    if "CPT" in roster["slots"]:
        # Showdown has no position requirements - six slots drawn from the
        # whole board - so the board is one pool and the demand is six. The
        # number this produces is therefore CPT + FLEX ownership combined,
        # which is what a standings export sums to as well.
        out.loc[:] = _allocate(score.to_numpy(dtype=float),
                               float(len(roster["slots"])), concentration)
    else:
        demand = slot_demand(roster)
        for position, idx in pool.groupby(
                pool["position"].astype(str)).groups.items():
            idx = list(idx)
            out.loc[idx] = _allocate(score.loc[idx].to_numpy(dtype=float),
                                     float(demand.get(position, 0.0)),
                                     CLASSIC_POSITION_CONCENTRATION.get(
                                         str(position), concentration)
                                     if not showdown else concentration)

    log.info("ownership: %d players, total %.0f%% against %d roster slots",
             len(out), 100 * out.sum(), len(roster["slots"]))
    return out


def _softmax(x: np.ndarray, temperature: float) -> np.ndarray:
    x = np.where(np.isfinite(x), x, -1e9)
    z = x * temperature
    z = z - z.max()
    e = np.exp(z)
    total = e.sum()
    return e / total if total > 0 else np.full_like(e, 1.0 / len(e))


def duplication(own: np.ndarray, field_size: int) -> float:
    """Roughly how many other entries will field this exact lineup.

    The number that turns a good lineup into a good BET. A lineup whose six
    players are each owned by 30% is played by about 0.3^6 of the field - which
    in a 200,000-entry tournament is 146 other people splitting first place
    with you. The same score from six 8%-owned players is yours alone.

    Approximate on purpose: it ignores that roster rules make some combinations
    impossible, which overstates duplication slightly and uniformly. Since it
    is used to RANK lineups against each other, a uniform bias is harmless in a
    way that a wrong shape would not be.
    """
    p = np.clip(np.asarray(own, dtype=float), 1e-9, 1.0)
    return float(field_size * np.prod(p))


def leverage(pool: pd.DataFrame, own: pd.Series) -> pd.Series:
    """Where the model likes a player more than the field will.

    Expressed as the gap between two ranks rather than two raw numbers,
    because ownership and projected points are not in the same units and
    subtracting them directly would mean nothing.
    """
    median = pd.to_numeric(pool.get("median"), errors="coerce").fillna(0.0)
    return (median.rank(pct=True) - own.rank(pct=True)).round(3)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
# The real board. name -> (salary, our published median, actual CPT+FLEX
# ownership as a fraction). Taken from the DraftKings contest-standings export
# for contest 195775024 (DET @ BUF showdown, 784 entries) joined to our own
# published dk-showdown-153434.json. Only the 29 players that appear in both
# are here; the three the field rostered that our board did not carry at all
# (Tyler Bass 25.1%, Joshua Palmer 19.1%, Jake Bates 16.2%) are a pool bug,
# not an ownership bug, and are recorded in MISSING_FROM_BOARD instead.
CALIBRATION: dict[str, tuple[int, float, float]] = {
    "Josh Allen":          (11400, 24.06, 0.8648),
    "Jahmyr Gibbs":        (12000, 20.93, 0.6632),
    "Sam LaPorta":         ( 5400, 11.35, 0.5089),
    "Dalton Kincaid":      ( 6800,  8.75, 0.5089),
    "DJ Moore":            ( 7800, 10.21, 0.4337),
    "James Cook III":      ( 9400, 14.67, 0.3699),
    "Amon-Ra St. Brown":   (10400, 18.35, 0.3520),
    "Jameson Williams":    ( 7400, 13.46, 0.2832),
    "Jared Goff":          ( 9600, 19.00, 0.2347),
    "Frank Gore Jr.":      (  400,  8.02, 0.2130),
    "Khalil Shakir":       ( 6400, 11.33, 0.1595),
    "Bills":               ( 3600,  6.00, 0.1289),
    "Dawson Knox":         ( 2800,  5.93, 0.1276),
    "Isaac TeSlaa":        ( 3800,  5.37, 0.1135),
    "Jackson Hawes":       (  600,  3.35, 0.0804),
    "Keon Coleman":        ( 4000,  6.43, 0.0753),
    "Ray Davis":           ( 2400,  3.96, 0.0664),
    "Sione Vaki":          ( 3000,  1.72, 0.0523),
    "Brock Wright":        ( 1800,  3.96, 0.0510),
    "Lions":               ( 3400,  6.00, 0.0370),
    "Greg Dortch":         ( 1000,  4.76, 0.0115),
    "Tay Martin":          (  800,  3.90, 0.0089),
    "Keleki Latu":         (  200,  2.73, 0.0089),
    "Tom Kennedy":         ( 1200,  2.59, 0.0051),
    "Jacob Saylors":       ( 1400,  1.61, 0.0051),
    "Trent Sherfield Sr.": (  200,  2.41, 0.0038),
    "Tyler Conklin":       ( 1600,  4.25, 0.0026),
    "Ty Johnson":          ( 2000,  5.36, 0.0013),
    "Dominic Lovett":      (  200,  2.41, 0.0013),
}

# Players the field rostered that our published board did not contain at all.
# Not an ownership failure - a pool failure, upstream in the DraftKings
# draftables join. Joshua Palmer was in the winning lineup. Kickers are a
# legal showdown position and were simply absent.
MISSING_FROM_BOARD: dict[str, float] = {
    "Tyler Bass": 0.2513,
    "Joshua Palmer": 0.1913,
    "Jake Bates": 0.1620,
}

# What the model scored on that board BEFORE this rewrite, and what it has to
# beat to count as an improvement. These are hard numbers from the join, not
# targets chosen to be easy.
BASELINE = {"kl": 0.427, "mae": 0.120, "rho": 0.46}


def check_calibration(concentration: float = CONCENTRATION) -> dict[str, float]:
    """Re-score this module against the one real board there is.

    Returns KL(actual || model), mean absolute error in ownership fraction,
    and Spearman rank correlation. A test asserts these beat BASELINE, so a
    future edit that quietly reintroduces a value term fails rather than
    shipping.
    """
    names = list(CALIBRATION)
    pool = pd.DataFrame({
        "name": names,
        "position": ["FLEX"] * len(names),
        "salary": [CALIBRATION[n][0] for n in names],
        "median": [CALIBRATION[n][1] for n in names],
    })
    roster = {"slots": ["CPT", "FLEX", "FLEX", "FLEX", "FLEX", "FLEX"],
              "flex_positions": []}
    model = project(pool, roster, concentration=concentration).to_numpy(float)
    actual = np.array([CALIBRATION[n][2] for n in names], dtype=float)

    p = np.clip(model / model.sum(), 1e-9, None)
    q = actual / actual.sum()
    kl = float((q[q > 0] * np.log(q[q > 0] / p[q > 0])).sum())

    n = len(names)
    rm = np.argsort(np.argsort(-model))
    ra = np.argsort(np.argsort(-actual))
    rho = 1.0 - 6.0 * float(((rm - ra) ** 2).sum()) / (n * (n * n - 1))

    return {"kl": kl,
            "mae": float(np.abs(model - actual).mean()),
            "rho": rho,
            "n": float(n)}


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    got = check_calibration()
    print(f"{'':16}{'now':>9}{'before':>9}")
    print(f"{'KL(actual||fit)':16}{got['kl']:9.3f}{BASELINE['kl']:9.3f}")
    print(f"{'mean abs error':16}{100*got['mae']:8.1f}%{100*BASELINE['mae']:8.1f}%")
    print(f"{'spearman rho':16}{got['rho']:9.2f}{BASELINE['rho']:9.2f}")
    print(f"{'players':16}{int(got['n']):9d}")
    print()
    print("missing from the published board entirely:")
    for who, own in MISSING_FROM_BOARD.items():
        print(f"   {who:<16}{100*own:5.1f}% owned")


# ------------------------------------------------- per-sport refits on disk
FIT_DIR = "data"


def use_fit(sport: str) -> dict | None:
    """Swap in the classic coefficients fitted for this sport, if any.

    fit_ownership.py writes data/ownership_fit_<sport>.json from a real
    contest export; a publish calls this once at start. No file means the
    defaults above, which were fitted on NBA and say so.
    """
    import json
    import os
    global CLASSIC_POINTS_WEIGHT, CLASSIC_SALARY_WEIGHT
    global CLASSIC_VALUE_WEIGHT, CLASSIC_CONCENTRATION
    global CLASSIC_DKPPG_WEIGHT, CLASSIC_IMPLIED_WEIGHT, CLASSIC_POSITION_CONCENTRATION
    path = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), FIT_DIR, f"ownership_fit_{sport}.json")
    if not os.path.exists(path):
        log.info("ownership: no %s fit on disk, using the default classic "
                 "weights", sport)
        return None
    try:
        fit = json.load(open(path))
        CLASSIC_POINTS_WEIGHT = float(fit["points"])
        CLASSIC_SALARY_WEIGHT = float(fit["salary"])
        CLASSIC_VALUE_WEIGHT = float(fit["value"])
        CLASSIC_CONCENTRATION = float(fit["concentration"])
        CLASSIC_DKPPG_WEIGHT = float(fit.get("dkppg", 0.0))
        CLASSIC_IMPLIED_WEIGHT = float(fit.get("implied", 0.0))
        CLASSIC_POSITION_CONCENTRATION = {str(k): float(v) for k, v in
                                          (fit.get("position_concentration") or {}).items()}
    except (OSError, ValueError, KeyError) as exc:
        log.warning("ownership fit %s unreadable (%s) - defaults kept",
                    path, exc)
        return None
    log.info("ownership: %s fit loaded (%s slates, rho %.2f)", sport,
             fit.get("slates"), fit.get("rho", float("nan")))
    return fit


# ---------------------------------------------------------------------------
# Mega-chalk catcher
# ---------------------------------------------------------------------------
# The softmax spreads ownership too evenly at the top: a cheap player handed a
# starting role by late news lands in nearly every optimal lineup on the
# slate, the field (which runs the same optimizers) piles in at 40-60%, and
# the formula still says 25%. So: count how often each player appears in the
# best-projected lineups of our own pool, and never let his ownership sit
# below what that frequency implies. Everyone else is scaled down so each
# position still sums to what a lineup demands.
CHALK_DRAWS = 40        # re-solves with jiggled projections
CHALK_NOISE = 0.15
CHALK_START = 0.5       # optimal frequency where the floor begins
CHALK_SLOPE = 0.6       # 100% optimal -> 60% owned; 75% -> 45%
CHALK_FLAG = 0.30


def optimal_frequency(players: list[dict], solve_one, draws: int = CHALK_DRAWS,
                      noise: float = CHALK_NOISE, seed: int = 3) -> np.ndarray:
    """How often each player is in THE optimal lineup when every projection
    is jiggled by ~15% - the 'optimal %' the industry tools publish, and what
    a field running optimizers converges on."""
    rng = np.random.default_rng(seed)
    freq = np.zeros(len(players))
    done = 0
    for _ in range(draws):
        shock = np.exp(rng.normal(0, noise, len(players)))
        noisy = [dict(p, proj=(p.get("proj") or 0.0) * f, med=(p.get("med") or 0.0) * f)
                 for p, f in zip(players, shock)]
        try:
            pick = solve_one(noisy)
        except Exception:                                      # noqa: BLE001
            pick = None
        if pick:
            freq[list(pick)] += 1
            done += 1
    return freq / max(done, 1)


def chalk_adjust(payload: dict, solve_one=None) -> list[str]:
    """In place on a published payload; returns the names it raised."""
    players = payload.get("players") or []
    pool = payload.get("lineups") or []
    if not players or solve_one is None:
        for p in players:
            p["chalk"] = bool((p.get("own") or 0) >= CHALK_FLAG)
        return []
    freq = optimal_frequency(players, solve_one)
    own = np.array([float(p.get("own") or 0) for p in players])
    floor = np.where(freq >= CHALK_START, CHALK_SLOPE * freq, 0.0)
    raised = floor > own
    if raised.any():
        total = own.sum()
        new = np.where(raised, floor, own)
        # Hand the excess back from everyone not raised, in proportion, so the
        # board still sums to the roster's demand.
        # Where the roster states a per-position demand (college football's
        # quarterbacks, 1.8 per lineup), the excess comes back from the SAME
        # position, or raising one quarterback pushes the quarterback total
        # past the stated demand (2.03 vs 1.80, which failed every CFB build
        # from 2026-11-22). Everything else hands it back from the whole board.
        pinned = set((payload.get("roster") or {}).get("position_demand") or {})
        pos = np.array([str(p.get("pos") or "") for p in players])
        groups = [pos == q for q in pinned] + [~np.isin(pos, list(pinned))]
        for g in groups:
            rest = g & ~raised
            excess = new[g].sum() - own[g].sum()
            if excess > 0 and rest.any() and own[rest].sum() > 0:
                new[rest] = np.maximum(own[rest] - excess * own[rest] / own[rest].sum(), 0.0)
        own = new
    names = []
    for i, p in enumerate(players):
        p["opt"] = round(float(freq[i]), 3)
        if raised[i]:
            names.append(f"{p['name']} {100 * own[i]:.0f}% (optimal in {100 * freq[i]:.0f}% of re-solves)")
        p["own"] = round(float(own[i]), 5)
        p["chalk"] = bool(own[i] >= CHALK_FLAG)
    # Lineup ownership and duplication follow the new numbers.
    import math
    fs = float(payload.get("field_size") or 100_000)
    for L in pool:
        o = [players[i]["own"] for i in L["p"]]
        L["own"] = round(100 * sum(o), 1)
        L["dup"] = round(fs * math.prod(max(x, 1e-4) for x in o), 4)
    if names:
        log.info("chalk: raised %d player(s): %s", len(names), "; ".join(names[:6]))
    return names


# NBA, small fields: the field piles onto the best points-per-dollar plays far
# harder than the formula says (2026-11-28: Tre Jones 58% drafted vs 6% on the
# board, Dybantsa 54% vs 14%). A tilt of the published ownership toward value,
# fitted leave-one-contest-out on 5 DraftKings exports (picked 0.2 in every
# fold): ownership error 4.24 -> 3.69 pts, chalk error 16.0 -> 15.3, rank
# order unchanged. 0 = off.
NBA_VALUE_TILT = 0.2


def value_tilt(payload: dict, b: float, min_proj: float = 8.0) -> None:
    """In place: own *= exp(b * z(points per $1k)), renormalised to the roster
    size and capped at 95%; lineup ownership and duplication follow."""
    if not b:
        return
    import math
    pl = payload.get("players") or []
    n_slots = len((payload.get("roster") or {}).get("slots") or []) or 8
    pr = np.array([float(p.get("proj") or 0) for p in pl])
    sal = np.array([float(p.get("salary") or 1) for p in pl])
    o = np.array([float(p.get("own") or 0) for p in pl])
    ok = pr > min_proj
    if ok.sum() < 5:
        return
    val = np.where(ok, pr / sal * 1000, 0.0)
    z = np.where(ok, (val - val[ok].mean()) / (val[ok].std() + 1e-9), 0.0)
    w = o * np.exp(b * z)
    total = o.sum() or n_slots
    for _ in range(5):
        w = np.minimum(w / w.sum() * total, 0.95)
    for p, x in zip(pl, w):
        p["own"] = round(float(x), 5)
        p["chalk"] = bool(x >= CHALK_FLAG)
    fs = float(payload.get("field_size") or 100_000)
    for L in payload.get("lineups") or []:
        oo = [pl[i]["own"] for i in L["p"]]
        L["own"] = round(100 * sum(oo), 1)
        L["dup"] = round(fs * math.prod(max(x, 1e-4) for x in oo), 4)


# Learned NBA ownership (2026-12-01). Fitted on 7 DraftKings contest exports
# over 5 nights (11-20 .. 11-30) to the field's real %Drafted: log-ownership
# ~ z(projection), z(points per $1k), z(salary), starting tonight, and the
# "+N%/min with teammates out" bump. Leave-one-night-out, a 50/50 blend with
# the formula cut ownership error on all 5 nights (MAE 6.3 -> 5.4 points;
# 11-30: 5.6 -> 4.5) and chalk error (players 20%+ owned) 21.7 -> 20.0. What
# it adds over the formula: a cheap player starting for injured teammates
# (Brazile, Kornet, Tre Jones) and stars with big projections (Tatum) are
# owned far more than projection-and-value alone gave. Refit as exports come in.
NBA_LEARNED = {"z_proj": 1.58, "z_val": 0.53, "z_sal": -0.82, "starter": 0.70, "bump": 0.88, "cheap_start": 0.29}  # refit 2026-12-01 on 10 nights (5 DK contest files + 5 FantasyLabs, slot-converted); held-out 9.97 -> 9.86, 6/10 nights better
NBA_LEARNED_W = 0.5


def learned_blend(payload: dict, coef: dict | None = None, w: float = NBA_LEARNED_W,
                  min_proj: float = 8.0) -> None:
    """In place: own = (1-w) * own + w * learned, the learned share summing to
    the same roster total; capped at 95%; lineup ownership and duplication
    follow. Fails safe: leaves ownership untouched if too few players."""
    import math
    import re
    coef = coef or NBA_LEARNED
    if not w:
        return
    pl = payload.get("players") or []
    pr = np.array([float(p.get("proj") or 0) for p in pl])
    sal = np.array([float(p.get("salary") or 1) for p in pl])
    o = np.array([float(p.get("own") or 0) for p in pl])
    ok = (pr >= min_proj) & np.array([p.get("status") != "out" for p in pl])
    if ok.sum() < 10 or o.sum() <= 0:
        return

    def z(v):
        return np.where(ok, (v - v[ok].mean()) / (v[ok].std() + 1e-9), 0.0)
    news = [str(p.get("news") or "") for p in pl]
    starter = np.array([1.0 if "starting (" in s else 0.0 for s in news])
    bump = np.array([float(m.group(1)) / 100 if (m := re.search(r"\+(\d+)%/min", s)) else 0.0
                     for s in news])
    x = (coef["z_proj"] * z(pr) + coef["z_val"] * z(pr / sal * 1000) + coef["z_sal"] * z(sal)
         + coef["starter"] * starter + coef["bump"] * bump
         + coef["cheap_start"] * ((sal <= 4500) & (starter > 0)))
    s = np.where(ok, np.exp(x - x[ok].max()), 0.0)
    total = o.sum()
    learned = s / s.sum() * total
    for _ in range(10):
        learned = np.minimum(learned, 0.95)
        learned = learned / learned.sum() * total
    new = (1 - w) * o + w * learned
    for _ in range(5):
        new = np.minimum(new / new.sum() * total, 0.95)
    for p, v in zip(pl, new):
        p["own"] = round(float(v), 5)
        p["chalk"] = bool(v >= CHALK_FLAG)
    fs = float(payload.get("field_size") or 100_000)
    for L in payload.get("lineups") or []:
        oo = [pl[i]["own"] for i in L["p"]]
        L["own"] = round(100 * sum(oo), 1)
        L["dup"] = round(fs * math.prod(max(v, 1e-4) for v in oo), 4)


# NHL star tax (2026-12-01). Against the field's real ownership on three
# recent DraftKings main slates (FantasyLabs: 11-22, 11-27, 11-28), skaters at
# $7K+ were owned about half of what the board said (McDavid 52% vs 22% on
# 11-27, the EDM top line every night) and $3.6-5K skaters about 1.4x. Skater
# ownership *= exp(-b * z(salary)), renormalised to the same total, b=0.15.
# Leave-one-slate-out it cut the error on the players that matter (8%+ owned
# either side) on 3 of 3 slates: 8.4->6.8, 8.9->7.3, 6.7->5.8.
NHL_STAR_TAX = 0.15


def salary_tilt(payload: dict, b: float = NHL_STAR_TAX, skip_pos=("G",)) -> None:
    """In place, skaters only; lineup ownership and duplication follow."""
    import math
    if not b:
        return
    pl = payload.get("players") or []
    o = np.array([float(p.get("own") or 0) for p in pl])
    g = np.array([str(p.get("pos") or "") not in skip_pos for p in pl]) & (o > 0)
    if g.sum() < 10:
        return
    s = np.array([float(p.get("salary") or 0) for p in pl])
    z = (s[g] - s[g].mean()) / (s[g].std() + 1e-9)
    w = o[g] * np.exp(-b * z)
    new = o.copy()
    new[g] = np.minimum(w / w.sum() * o[g].sum(), 0.95)
    for p, v in zip(pl, new):
        p["own"] = round(float(v), 5)
        p["chalk"] = bool(v >= CHALK_FLAG)
    fs = float(payload.get("field_size") or 100_000)
    for L in payload.get("lineups") or []:
        oo = [pl[i]["own"] for i in L["p"]]
        L["own"] = round(100 * sum(oo), 1)
        L["dup"] = round(fs * math.prod(max(v, 1e-4) for v in oo), 4)
