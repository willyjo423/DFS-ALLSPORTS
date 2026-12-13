"""Props vs model: who is right when they disagree?

    python props_gap.py                       # NBA and NHL, printed
    python props_gap.py --out docs/data/grades/props_gap.json

Every graded night's lock-time board carries, per player, our model alone
("model") and the books' number ("props"), and data/actuals has what he
scored. Players are grouped by how far apart the two were and which way:

  best_w        the props weight that fit that group best: the regression of
                (actual - model) on (props - model). 0 = trust the model,
                1 = trust the books.
  props_closer  % of players the props were closer for.
  boom          % who scored the sport's boom multiple of salary, and
  hit_ceil      % who reached our ceiling, to see whether disagreement
                signals a player about to go off.

Then a walk-forward test (weight fitted on earlier nights, scored on the
next) of the blend rules: a flat weight, the old "trust the books more the
further apart" escalation, and a flat weight on a gap capped at 25%.

NBA boards from 2026-12-01 on shift "model" by the calibration ("calib");
that is undone here so model and props are compared before calibration.
NHL "model" is the calibrated projection the props are blended over, which
is what nhl_props.apply sees, so it is used as is. Goalies are left out
(their props are a different market).
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

import projection_audit as PA

log = logging.getLogger("props_gap")
BOOM = {"nba": 6.0, "nhl": 3.5}
BUCKETS = [(-9, -.25, "props 25%+ under model"), (-.25, -.10, "props 10-25% under"),
           (-.10, .10, "within 10%"), (.10, .25, "props 10-25% over"),
           (.25, 9, "props 25%+ over model")]
MIN_TRAIN = 7


def frame(sport: str) -> pd.DataFrame:
    if "calib" not in PA.FEATS:
        PA.FEATS.append("calib")
    df = PA.rows(sport)
    if df.empty or "props" not in df or "model" not in df:
        return pd.DataFrame()
    df = df[df["status"].ne("out")].dropna(subset=["props", "model", "proj"]).copy()
    if sport == "nba":
        df = df[df["act_min"].fillna(0) > 0]
        df["m0"] = df["model"] - df["calib"].fillna(0)
    else:
        df = df[df["pos"] != "G"]
        df["m0"] = df["model"]
    df = df[df["m0"] > 0]
    df["gap"] = df["props"] - df["m0"]
    df["rel"] = df["gap"] / df["m0"]
    return df


def _best_w(x: pd.DataFrame) -> float | None:
    sxx = float((x["gap"] ** 2).sum())
    return round(float((x["gap"] * (x["actual"] - x["m0"])).sum()) / sxx, 3) if sxx > 0 else None


def _escalate(w0: float, rel: pd.Series) -> pd.Series:
    wm = min(0.97, max(w0 + 0.10, 0.95))
    return w0 + (wm - w0) * np.clip((rel.abs() - 0.10) / 0.15, 0, 1)


def study(sport: str, df: pd.DataFrame) -> dict:
    out = {"players": int(len(df)), "nights": int(df["day"].nunique()), "buckets": []}
    for lo, hi, label in BUCKETS:
        x = df[(df["rel"] > lo) & (df["rel"] <= hi)]
        if x.empty:
            continue
        out["buckets"].append({
            "group": label, "n": int(len(x)),
            "model": round(float(x["m0"].mean()), 2), "props": round(float(x["props"].mean()), 2),
            "actual": round(float(x["actual"].mean()), 2),
            "best_w": _best_w(x),
            "props_closer": round(100 * float(((x["actual"] - x["props"]).abs()
                                               < (x["actual"] - x["m0"]).abs()).mean()), 1),
            "boom": round(100 * float((x["actual"] >= BOOM[sport] * x["salary"] / 1000).mean()), 1),
            "hit_ceil": (round(100 * float((x["actual"] >= x["ceil"]).mean()), 1)
                         if "ceil" in x and x["ceil"].notna().any() else None),
        })
    days = sorted(df["day"].unique())
    rules = {"flat": [], "escalate": [], "flat_cap25": []}
    for i in range(MIN_TRAIN, len(days)):
        tr, te = df[df["day"].isin(days[:i])], df[df["day"] == days[i]]
        w0 = _best_w(tr)
        if w0 is None or te.empty:
            continue
        pred = {"flat": te["m0"] + w0 * te["gap"],
                "escalate": te["m0"] + _escalate(w0, te["rel"]) * te["gap"],
                "flat_cap25": te["m0"] + w0 * te["gap"].clip(-.25 * te["m0"], .25 * te["m0"])}
        for k, p in pred.items():
            rules[k].append((float((te["actual"] - p).abs().mean()), len(te)))
    if rules["flat"]:
        base = [m for m, _ in rules["flat"]]
        out["walk_forward"] = {
            k: {"mae": round(float(np.average([m for m, _ in v], weights=[n for _, n in v])), 3),
                "nights": len(v),
                "beats_flat": int(sum(m < b - 1e-9 for (m, _), b in zip(v, base)))}
            for k, v in rules.items()}
    out["best_w_all"] = _best_w(df)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    res = {}
    for sport in ("nba", "nhl"):
        df = frame(sport)
        if df.empty:
            continue
        r = res[sport] = study(sport, df)
        print(f"\n{sport.upper()}: {r['players']} players, {r['nights']} nights, "
              f"best props weight overall {r['best_w_all']}")
        print(f"  {'group':<24}{'n':>6}{'model':>7}{'props':>7}{'actual':>7}{'best_w':>8}"
              f"{'props closer':>14}{'boom%':>7}{'ceil%':>7}")
        for b in r["buckets"]:
            print(f"  {b['group']:<24}{b['n']:>6}{b['model']:>7}{b['props']:>7}{b['actual']:>7}"
                  f"{b['best_w']!s:>8}{b['props_closer']:>13}%{b['boom']:>7}{b['hit_ceil']!s:>7}")
        for k, v in (r.get("walk_forward") or {}).items():
            print(f"  walk-forward {k:<11} MAE {v['mae']:.3f}  beats flat on {v['beats_flat']}/{v['nights']} nights")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
