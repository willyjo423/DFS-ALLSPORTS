"""Which lineups should the page put first? Replay every graded night.

For each night with final box scores (data/actuals), take the board as it
stood at lock, score every lineup in its pool with what actually happened,
and ask how well each selection rule would have done for 1, 5 and 20
entries:

  best   the best actual score among the picked lineups, as a percentile of
         the whole pool (100 = picked the pool's best lineup)
  share  that best score as a share of the hindsight-optimal lineup

    python selection_replay.py               # nba and nhl
    python selection_replay.py --sport nhl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import grade_nightly as GN

ACT = Path(__file__).resolve().parent / "data" / "actuals"


def nights(sport: str):
    for f in sorted((ACT / sport).glob("*.json")):
        day = f.stem
        board = GN.lock_board(sport, day)
        if not board or not board.get("lineups"):
            continue
        act = json.loads(f.read_text())
        if not act:
            continue
        P = board["players"]
        pts = np.array([float((GN.match(sport, p, act) or {}).get("dk") or 0.0) for p in P])
        L = board["lineups"]
        scores = np.array([pts[x["p"]].sum() for x in L])
        yield day, board, L, scores, pts


def _diverse(order: list[int], L: list[dict], n: int, max_share: int) -> list[int]:
    """First n of `order`, skipping any lineup sharing more than `max_share`
    players with one already taken."""
    out = []
    for j in order:
        s = set(L[j]["p"])
        if all(len(s & set(L[k]["p"])) <= max_share for k in out):
            out.append(j)
        if len(out) == n:
            break
    for j in order:                      # pad if diversity ran out
        if len(out) == n:
            break
        if j not in out:
            out.append(j)
    return out


def rules(L: list[dict]) -> dict:
    """Selection rules: name -> function(n) -> lineup indices."""
    idx = list(range(len(L)))
    g = lambda k, d=0.0: np.array([float(x.get(k) if x.get(k) is not None else d) for x in L])  # noqa: E731
    top1, top01, top10, cash = g("top1"), g("top01"), g("top10"), g("cash")
    proj, ceil, own = g("proj"), g("ceil"), g("own")
    port = g("port", 1e9)
    rank = lambda a: np.argsort(np.argsort(-a)) / max(len(a) - 1, 1)  # noqa: E731
    R = {
        "page (port)": sorted(idx, key=lambda j: port[j]),
        "top1": sorted(idx, key=lambda j: -top1[j]),
        "top0.1": sorted(idx, key=lambda j: (-top01[j], -top1[j])),
        "top10": sorted(idx, key=lambda j: -top10[j]),
        "proj": sorted(idx, key=lambda j: -proj[j]),
        "ceil": sorted(idx, key=lambda j: -ceil[j]),
        "proj+top1": sorted(idx, key=lambda j: rank(proj)[j] + rank(top1)[j]),
        "proj+top10": sorted(idx, key=lambda j: rank(proj)[j] + rank(top10)[j]),
    }
    R["cash"] = sorted(idx, key=lambda j: -cash[j])
    for t in ("small", "mid", "large"):
        r_t = np.array([float((x.get("roit") or {}).get(t, -1e9)) for x in L])
        if (r_t > -1e9).any():
            R[f"roi {t}"] = sorted(idx, key=lambda j: -r_t[j])
            # Scenario lineups' simulated ROI runs ahead of their results
            # (older backtests): the page has always put them last here.
            scen = np.array([str(x.get("src", "")).startswith("scenario") for x in L])
            R[f"roi {t} (no scen)"] = sorted(idx, key=lambda j: (scen[j], -r_t[j]))
    size = len(L[0]["p"]) if L else 8
    out = {k: (lambda n, o=o: o[:n]) for k, o in R.items()}
    for base in ("top1", "proj+top1", "proj+top10", "top10"):
        o = R[base]
        out[f"{base} diverse"] = lambda n, o=o: _diverse(o, L, n, size - 3)
    out["random"] = None
    return out


def replay(sport: str, ns=(1, 5, 20)) -> dict:
    res: dict = {}
    count = 0
    for day, board, L, scores, pts in nights(sport):
        if len(L) < 40:
            continue
        count += 1
        pct = lambda v: 100.0 * (scores < v).mean() + 50.0 * (scores == v).mean()  # noqa: E731
        hind = max(scores.max(), 1e-9)
        for name, fn in rules(L).items():
            for n in ns:
                if fn is None:
                    # Expected best of n random lineups, by simulation.
                    rng = np.random.default_rng(0)
                    b = [scores[rng.choice(len(L), n, replace=False)].max() for _ in range(200)]
                    best = float(np.mean([pct(x) for x in b]))
                    sh = float(np.mean(b) / hind)
                else:
                    pick = fn(n)
                    v = scores[pick].max()
                    best, sh = pct(v), v / hind
                r = res.setdefault(name, {}).setdefault(n, {"best": [], "share": []})
                r["best"].append(best)
                r["share"].append(sh)
    return {"nights": count,
            "rules": {k: {n: {m: round(float(np.mean(v)), 1 if m == "best" else 3)
                              for m, v in d.items()} for n, d in v.items()}
                      for k, v in res.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sport", choices=("nba", "nhl"), action="append")
    a = ap.parse_args(argv)
    for sport in a.sport or ["nba", "nhl"]:
        out = replay(sport)
        print(f"\n{sport.upper()}: {out['nights']} nights   (best-of-N pool percentile / share of pool best)")
        print(f"  {'rule':<22}" + "".join(f"{'N=' + str(n):>16}" for n in (1, 5, 20)))
        for k, v in sorted(out["rules"].items(), key=lambda kv: -kv[1][20]["best"]):
            print(f"  {k:<22}" + "".join(f"{v[n]['best']:>9.1f} {v[n]['share']:.2f}" + " " for n in (1, 5, 20)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
