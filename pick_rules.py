"""Which way of picking lineups from the engine's pool wins? Graded on every
backtest dump (data/backtest_dumps): real DraftKings points, the simulated
field's contest lines.

For 1, 3, 20 and 150 entries (with the page's exposure caps) each rule's
picks are scored: how often they cash, whether any reaches the top 1%, and a
payout index shaped like a typical tournament (cash 1, top 10% 3, top 1% 20,
win 200 per entry). Also: how the pool's lineups did by the size of their
biggest same-team stack.

    python pick_rules.py                     # every sport with dumps
    python pick_rules.py --only nfl-hist     # dumps whose name starts so
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

DUMPS = Path(__file__).resolve().parent / "data" / "backtest_dumps"
SETS = {"NFL 2019-21 (main slates)": "nfl-hist-",
        "NBA 2017-21": "nba-hist-",
        "NBA 2026": "nba.json",
        "NHL 2026": "nhl.json",
        "CFB 2026": "cfb.json"}
ENTRIES = ((1, 1.0), (3, 0.67), (20, 0.40), (150, 0.30))


def _rk(a: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(-a)) / max(len(a) - 1, 1)


def orders(L: list[dict]) -> dict:
    g = lambda k, d=0.0: np.array([float(x.get(k) if x.get(k) is not None else d) for x in L])  # noqa: E731
    proj, top1, top10, cash, port = g("proj"), g("top1"), g("top10"), g("cash"), g("port", 1e9)
    best = proj.max()
    return {
        "sim score (port)": np.argsort(port, kind="stable"),
        "Top 1%": np.lexsort((-proj, -top1)),
        "Top 1%, proj >= 90% of best": np.lexsort((-proj, -top1, proj < 0.9 * best)),
        "2x cash + Top 1%": np.argsort(2 * _rk(cash) + _rk(top1), kind="stable"),
        "cash + Top 1%": np.argsort(_rk(cash) + _rk(top1), kind="stable"),
        "cash rate": np.lexsort((-proj, -cash)),
        "Top 10%": np.lexsort((-proj, -top10)),
        "projection": np.argsort(-proj, kind="stable"),
    }


def pick(L: list[dict], order, n: int, expo: float) -> list[int]:
    out, cnt, cap = [], defaultdict(int), max(1, int(expo * n))
    for j in order:
        if len(out) >= n:
            break
        if any(cnt[i] >= cap for i in L[j]["p"]):
            continue
        out.append(int(j))
        for i in L[j]["p"]:
            cnt[i] += 1
    return out


def load(prefix: str) -> list[dict]:
    files = sorted(DUMPS.glob(prefix + "*")) if not prefix.endswith(".json") else [DUMPS / prefix]
    out = []
    for f in files:
        if not f.exists():
            continue
        out += [v for v in json.loads(f.read_text()).values() if v.get("lineups") and v.get("lines")]
    return out


def grade(nights: list[dict]) -> dict:
    res = {}
    for n, expo in ENTRIES:
        if n > 3 and min(len(v["lineups"]) for v in nights) < n + 50:
            continue
        for name in orders(nights[0]["lineups"]):
            s = []
            for v in nights:
                L, ln = v["lineups"], v["lines"]
                J = pick(L, orders(L)[name], n, expo)
                a = np.array([L[j]["actual"] for j in J])
                pay = ((a >= ln["cash"]) * 1.0 + (a >= ln["top10"]) * 2 + (a >= ln["top1"]) * 17
                       + (a >= ln["win"]) * 180)
                s.append(((a >= ln["cash"]).mean(), float((a >= ln["top1"]).any()), pay.mean()))
            res[(n, name)] = np.array(s).mean(0).round(4).tolist()
    return res


def stacks(nights: list[dict]) -> dict:
    by = defaultdict(list)
    for v in nights:
        ln = v["lines"]
        for x in v["lineups"]:
            by[min(int(x.get("st1") or 0), 6)].append((x["actual"] >= ln["cash"], x["actual"] >= ln["top1"]))
    return {k: (len(v), round(100 * np.mean([a for a, _ in v]), 1), round(100 * np.mean([b for _, b in v]), 2))
            for k, v in sorted(by.items())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="dump name prefix, e.g. nfl-hist")
    ap.add_argument("--out", help="write the results as JSON here")
    a = ap.parse_args(argv)
    report = {}
    for label, prefix in SETS.items():
        if a.only and not prefix.startswith(a.only):
            continue
        nights = load(prefix)
        if not nights:
            continue
        res = grade(nights)
        st = stacks(nights)
        report[label] = {"slates": len(nights), "rules": {f"{n}|{k}": v for (n, k), v in res.items()},
                         "stacks": {str(k): v for k, v in st.items()}}
        print(f"\n## {label}: {len(nights)} slates")
        for n in sorted({n for n, _ in res}):
            rows = sorted(((k, v) for (m, k), v in res.items() if m == n), key=lambda kv: -kv[1][2])
            print(f"\n{n} entr{'y' if n == 1 else 'ies'}: | rule | cash rate | any top 1% | payout index |")
            for k, v in rows:
                print(f"  | {k} | {100 * v[0]:.1f}% | {100 * v[1]:.1f}% | {v[2]:.3f} |")
        print("\nbiggest same-team stack in the lineup -> lineups, % cashing, % top 1%:")
        for k, v in st.items():
            print(f"  {k} players: {v[0]} lineups, {v[1]}% cash, {v[2]}% top 1%")
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
