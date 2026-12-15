"""Shrink the projections of the cheapest, best-value players on a slate.

The players whose projection looks like the best value on the slate are,
more often than not, the ones whose projection is too high: projecting is
noisy, and the noise that makes a $3,800 player look like a smash is the
same noise that sends the ownership model to him. On past slates the cheap
players (at or under $4,500) in the top 10% of projected value scored:

    NFL  0.78 / 0.68 / 0.67 of projection (2019-21 replay, 1,000+ players),
         against 0.95 for cheap players of ordinary value
    NHL  0.94-1.05 against 1.16 for ordinary cheap players (this season)
    NBA  no consistent gap (the NBA failure was minutes; see nba_publish)

Fitted on the first half of the slates, checked on the second half:
NFL 0.77 (0.80 on the held-out half alone), mean error 4.66 -> 3.97 at 0.80;
NHL 0.86 (0.88 held out), 4.59 -> 4.45 at 0.88. The factors below are the
held-out ratios, not the error-minimising ones, which would shrink further.

Applied before ownership and the lineup pool, so both see the corrected
number (2026-12-14: Cormac Ryan's inflated value made him 95% projected
ownership; 0.28% real).
"""
from __future__ import annotations

FACTOR = {"nfl": 0.80, "nhl": 0.88}
CHEAP = 4500             # salary at or under
TOP = 0.90               # value rank on the slate at or above
SCALE_KEYS = ("proj", "med", "mean", "ceil", "ceil_model", "model", "avg", "value")


def shrink(players: list[dict], sport: str, log=None) -> int:
    """Scale the cheap top-value players' projections in place; returns how many."""
    k = FACTOR.get(sport)
    if not k:
        return 0
    live = [p for p in players
            if (p.get("proj") or 0) > 0 and (p.get("salary") or 0) > 0 and p.get("status") != "out"
            and p.get("pos") not in ("DST", "G")]
    if len(live) < 20:
        return 0
    val = sorted(p["proj"] / (p["salary"] / 1000) for p in live)
    cut = val[min(len(val) - 1, int(TOP * len(val)))]
    hit = [p for p in live if p["salary"] <= CHEAP and p["proj"] / (p["salary"] / 1000) >= cut]
    for p in hit:
        for key in SCALE_KEYS:
            if isinstance(p.get(key), (int, float)):
                p[key] = round(p[key] * k, 2)
        if isinstance(p.get("q"), list):
            p["q"] = [round(v * k, 2) if isinstance(v, (int, float)) else v for v in p["q"]]
        p["shrunk"] = k
    if log is not None and hit:
        log.info("value shrink x%.2f on %d cheap top-value players: %s", k, len(hit),
                 ", ".join(p.get("name", "?") for p in hit[:12]))
    return len(hit)


def shrink_frame(pool, sport: str, qcols: list[str], log=None) -> int:
    """The same shrink on a pool DataFrame (NHL): median, mean, model and
    quantile columns of the cheap top-value skaters, before ownership and the
    simulation read them."""
    import numpy as np
    k = FACTOR.get(sport)
    if not k or pool is None or len(pool) < 20:
        return 0
    med = np.asarray(pool["median"], float)
    sal = np.asarray(pool["salary"], float)
    pos = pool["position"].astype(str).to_numpy() if "position" in pool else np.array([""] * len(pool))
    ok = (med > 0) & (sal > 0) & ~np.isin(pos, ["G", "DST"])
    if ok.sum() < 20:
        return 0
    val = np.where(ok, med / (sal / 1000), np.nan)
    cut = np.nanquantile(val, TOP)
    hit = ok & (sal <= CHEAP) & (val >= cut)
    cols = [c for c in ["median", "mean", "proj", "model", "ceiling", *qcols] if c in pool]
    for c in cols:
        pool.loc[hit, c] = pd_num(pool.loc[hit, c]) * k
    if log is not None and hit.any():
        log.info("value shrink x%.2f on %d cheap top-value skaters: %s", k, int(hit.sum()),
                 ", ".join(map(str, pool.loc[hit, "name"].head(12))) if "name" in pool else "")
    return int(hit.sum())


def pd_num(s):
    import pandas as pd
    return pd.to_numeric(s, errors="coerce")
