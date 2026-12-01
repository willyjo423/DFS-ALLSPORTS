"""NBA projection calibration (2026-12-01).

Graded against what players scored on the 12 lock boards of 2026-11-18..30
(1,445 player-nights), our NBA projections ran too far from salary and gave
too much to minutes bumps:

  - players we projected as chalk (15%+ owned) scored 2.8 under projection
  - the top value fifth (5.1+ pts per $1K) scored 3.2 under
  - players with an 18%+ "teammates out" bump scored 3.4 under

A linear recalibration, fit each night on the other 11 (held out):
  scored = -2.44 + 0.698 * proj + 1.687 * salary($K) - 0.167 * bump * proj
cut error 8.00 -> 7.88 (better on 9 of 12 nights), took the chalk miss from
-2.8 to 0.0, and the 12 best-value plays it picked each night scored
5.31 pts per $1K against 5.23 (7 of 12 nights).

Applied after ownership is set (ownership models the field, which reads
uncalibrated projections like ours), and before the lineup pool and sims.
"""
from __future__ import annotations

import re

A, B, C, D = -2.438, 0.698, 1.687, -0.167
MIN_MED = 8.0              # fit on players projected 8+
LO, HI = 0.60, 1.15        # never move a projection more than this


def calibrate(payload: dict) -> int:
    n = 0
    for p in payload.get("players") or []:
        med = float(p.get("med") or 0.0)
        if p.get("status") == "out" or med < MIN_MED:
            continue
        m = re.search(r"\+(\d+)%/min", str(p.get("news") or ""))
        bump = float(m.group(1)) / 100 if m else 0.0
        new = A + B * med + C * float(p.get("salary") or 0) / 1000 + D * bump * med
        new = min(max(new, LO * med), HI * med)
        delta = new - med
        p["med"] = round(new, 2)
        pp = float(p.get("pp") or 0.0)
        p["proj"] = p["mean"] = round(new * pp, 2)
        for k in ("ceil", "ceil_model", "ceil_props", "model"):
            if p.get(k):
                p[k] = round(float(p[k]) + delta, 2)
        p["calib"] = round(delta, 1)
        n += 1
    return n
