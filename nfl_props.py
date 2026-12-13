"""NFL player props from FanDuel (public, no login), blended into the NFL
projections.

FanDuel posts passing / rushing / receiving yards and receptions with
alternate ladders, passing TDs, interceptions and anytime / 2+ / 3+
touchdown scorer markets. The reading and the maths are shared with the
college board (cfb_props.py): each ladder is fitted (a normal for yards, a
Poisson with the posted tails for counts) and turned into expected
DraftKings points with the 100/300-yard bonuses.

Why the market gets most of the weight: a sportsbook's player line already
prices the injury report, the depth chart, the game script and the weather,
which a box-score model only sees after the fact. The old NFL board (and the
college board copied from it) weighted the market 0.85, and NBA's own
graded nights put its props weight at 0.74 (docs/data/grades/nba). The
weight here is 0.85 when model and market roughly agree and moves toward
0.95 as they split, since a large gap is usually news the model missed.

Props are posted for a player who plays, so the blend is on the
conditional projection; the chance to play (pp) is applied after.

Saved daily under docs/data/props/nfl/<date>.json, as a fallback when
FanDuel is unreachable and as the record to grade the weight against.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta, timezone

import cfb_props as CP

log = logging.getLogger("nfl_props")
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(HERE, "docs", "data", "props", "nfl")
SKILL = {"QB", "RB", "WR", "TE"}


def load(day: str | None = None, fetch=None) -> dict:
    """Today's props (Eastern date): a fresh pull merged over the saved file."""
    day = day or datetime.now(timezone(timedelta(hours=-5))).date().isoformat()
    path = os.path.join(CACHE_DIR, f"{day}.json")
    old: dict = {}
    if os.path.exists(path):
        try:
            with open(path) as f:
                old = json.load(f).get("players", {})
        except (OSError, ValueError):
            old = {}
    try:
        new = (fetch or (lambda: CP.fetch("nfl")))()
    except Exception as exc:                                   # noqa: BLE001
        log.warning("fanduel NFL props unavailable (%s)", str(exc)[:80])
        new = {}
    if new:
        old.update(new)
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(path, "w") as f:
            json.dump({"fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       "players": old}, f, separators=(",", ":"), sort_keys=True)
    return old


def apply(players: list[dict], props: dict, quantiles) -> int:
    """Blend props into NFL player rows, in place. `model` and `props` keep
    the two numbers (conditional on playing) for grading."""
    import props_match as PM
    if not props:
        return 0
    index = PM.build(props)
    n, gaps = 0, []
    for p in players:
        if p.get("status") == "out" or p.get("pos") not in SKILL:
            continue
        st = PM.match(index, p["name"], p.get("team", ""))
        if not st:
            continue
        mk = CP.market_dk(st, p["pos"])
        if not mk:
            continue
        pp = float(p.get("pp") or 1.0)
        model = float(p.get("proj") or 0) / max(pp, 1e-6)
        if model <= 0:
            continue
        w = CP._weight(model, mk["dk"]) * min(1.0, mk["share"])
        target = (1 - w) * model + w * mk["dk"]
        f = target / model
        p["proj"] = p["mean"] = round(target * pp, 2)
        if p.get("q"):
            p["q"] = [round(float(v) * f, 3) for v in p["q"]]
            p["med"], p["ceil"] = p["q"][2], p["q"][4]
        p["model"], p["props"] = round(model, 2), round(mk["dk"], 2)
        try:                                     # ceiling from the ladders
            from engine import ladder_ceiling as LC
            lc = LC.football(st, p["pos"], CP.yards_fit, CP.count_expected)
            if lc and lc["mean"] > 0 and p.get("q"):
                mkt97 = lc["q97"] * target / lc["mean"]
                p["ceil_model"], p["ceil_props"] = round(float(p["q"][-1]), 2), round(mkt97, 2)
                LC.stretch_to(p, quantiles, LC.blend(float(p["q"][-1]), mkt97, "nfl"))
                p["ceil"] = p["q"][4]
        except Exception as exc:                               # noqa: BLE001
            log.debug("ladder ceiling failed for %s (%s)", p.get("name"), exc)
        if p.get("salary"):
            p["value"] = round(p["proj"] / (p["salary"] / 1000), 2)
        gaps.append(mk["dk"] - model)
        n += 1
    if n:
        log.info("props: blended %d NFL players, props - model mean %+.2f, mean |gap| %.2f",
                 n, sum(gaps) / n, sum(abs(g) for g in gaps) / n)
    return n
