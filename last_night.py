"""Did last night's published boards hold the winning lineups?

Scores every lineup we published for a slate against the real box scores and
against that slate's simulated contest field (win = top 0.1%, top 1%, top
10%, cash lines), and grades the lineups the page would have picked for 1, 3,
20 and 150 entries.

    python last_night.py --date 2026-12-15 nba:158260 nhl:158146
Writes docs/data/lastnight/<date>.json and prints a summary.
"""
from __future__ import annotations

import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import backtest as B

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "docs" / "data"
OUT = DATA / "lastnight"
# (entries, exposure cap, sort[, play]) - keep in step with CONTESTS in docs/index.html.
# With a 4th field the rule builds that many lineups and plays the one lineup it
# names ("-own" = lowest owned, "ceil" = highest ceiling): single-entry GPP.
PICKS = {"nhl": ((3, 0.67, "proj", "ceil"), (3, 0.67, "lev"), (20, 0.40, "lev"), (150, 0.30, "lev")),
         "nba": ((3, 0.67, "proj", "-own"), (3, 0.67, "lev"), (20, 0.40, "port"), (150, 0.30, "lev"))}
OLD = {"nhl": ((1, 1.0, "blend"), (3, 0.67, "blend"), (20, 0.40, "blend"), (150, 0.30, "blend")),
       "nba": ((1, 1.0, "top1"), (3, 0.67, "blend"), (20, 0.40, "port"), (150, 0.30, "port"))}


def _board(sport: str, dg: str) -> dict:
    for f in [DATA / f"{sport}_dk_classic_{dg}.json", *DATA.glob(f"archive/*/{sport}_dk_classic_{dg}.json")]:
        if f.exists():
            return json.loads(f.read_text())
    raise SystemExit(f"no board for {sport} {dg}")


def _order(sport: str, L: list[dict], how: str) -> list[int]:
    n = len(L)
    rank = lambda k: {j: r for r, j in enumerate(sorted(range(n), key=lambda j: -L[j].get(k, 0)))}
    if how == "lev":
        def r(k):
            m = rank(k)
            return np.array([m[j] for j in range(n)]) / max(n - 1, 1)
        sc = r("ceil") + r("top10") + 0.5 * r("top1") - r("own")             # 0 = best rank
        o = sorted(range(n), key=lambda j: (sc[j], -L[j]["proj"]))
    elif how == "blend":
        c, t = rank("cash"), rank("top1")
        o = sorted(range(n), key=lambda j: (2 * c[j] + t[j], -L[j]["proj"]))
    elif how == "port":
        k = sorted((j for j in range(n) if "port" in L[j]), key=lambda j: L[j]["port"])
        o = k + sorted(set(range(n)) - set(k), key=lambda j: -L[j]["top1"])
    else:
        o = sorted(range(n), key=lambda j: (-L[j].get(how, 0), -L[j]["proj"]))
    return o


def _stacked(b: dict, L: dict) -> bool:
    cnt = defaultdict(int)
    for i in L["p"]:
        pl = b["players"][i]
        if pl.get("pos") != "G":
            cnt[pl["team"]] += 1
    v = sorted(cnt.values(), reverse=True) + [0, 0]
    return v[0] >= 3 and v[1] >= 2


def _pick(L: list[dict], order: list[int], n: int, expo: float) -> list[int]:
    out, cnt, cap = [], defaultdict(int), max(1, int(expo * n))
    for j in order:
        if len(out) >= n:
            break
        if any(cnt[i] >= cap for i in L[j]["p"]):
            continue
        out.append(j)
        for i in L[j]["p"]:
            cnt[i] += 1
    return out


def night(sport: str, dg: str, day: str, sims: int) -> dict:
    b = _board(sport, dg)
    act = B.actuals(sport, day)
    if not act:
        raise SystemExit(f"no box scores for {sport} {day}")
    bb = copy.deepcopy(b)
    if sport == "nhl" and max(x.get("own") or 0 for x in bb["players"]) < 0.08:
        # Flat ownership (the 12-17 RotoWire boards had no season averages):
        # re-estimate it so the simulated field looks like a real one.
        import nhl_news
        from engine import ownership as OWN
        OWN.use_fit("nhl")
        nhl_news.reown(bb)
        if len({x.get("team") for x in bb["players"]}) >= 8:
            OWN.salary_tilt(bb)
    p = B.rebuild(sport, bb, sims)       # keeps the published pool; sims the field
    if p is None:
        raise SystemExit(f"{sport} {dg}: field could not be simulated")
    inner = p.pop("_inner")
    r = B.score_night(sport, p, inner, act)
    if r is None:
        raise SystemExit(f"{sport} {dg}: too few players matched")
    lines = r["lines"]
    pp = np.array([(B.G.match(sport, pl, act) or {"dk": 0.0})["dk"] for pl in b["players"]])
    L = b["lineups"]                          # the published pool, as the page showed it
    pts = np.array([pp[x["p"]].sum() for x in L])
    names = lambda j: [b["players"][i]["name"] for i in L[j]["p"]]
    best = int(pts.argmax())
    res = {"sport": sport, "draft_group": dg, "slate": b.get("label"),
           "lines": {k: round(v, 1) for k, v in lines.items()},
           "pool": len(L), "pool_best": round(float(pts[best]), 1), "pool_best_lineup": names(best),
           "pool_beat_win": int((pts >= lines["win"]).sum()), "pool_top1": int((pts >= lines["top1"]).sum()),
           "picks": {}, "old_picks": {}}
    for key, rules in (("picks", PICKS[sport]), ("old_picks", OLD[sport])):
        for rule in rules:
            n, expo, how = rule[:3]
            o = _order(sport, L, how)
            if sport == "nhl" and how not in ("cash", "proj"):
                o = [j for j in o if _stacked(b, L[j])] + [j for j in o if not _stacked(b, L[j])]
            J = _pick(L, o, n, expo)
            if len(rule) > 3:                 # build n, play one
                k = rule[3].lstrip("-"); sg = -1 if rule[3].startswith("-") else 1
                J = [max(J, key=lambda j: sg * float(L[j].get(k) or 0))]
                n = 1
            a = pts[J]
            res[key][n] = {"best": round(float(a.max()), 1), "cash": int((a >= lines["cash"]).sum()),
                           "top10": int((a >= lines["top10"]).sum()), "top1": int((a >= lines["top1"]).sum()),
                           "win": int((a >= lines["win"]).sum()), "best_lineup": names(J[int(a.argmax())])}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--sims", type=int, default=6000)
    ap.add_argument("slates", nargs="+", help="sport:draft_group")
    a = ap.parse_args(argv)
    out = []
    for s in a.slates:
        sport, dg = s.split(":")
        r = night(sport, dg, a.date, a.sims)
        out.append(r)
        ln = r["lines"]
        print(f"\n## {sport.upper()} {r['slate']} ({dg})")
        print(f"field lines: win {ln['win']} | top 1% {ln['top1']} | top 10% {ln['top10']} | cash {ln['cash']}")
        print(f"pool of {r['pool']}: best {r['pool_best']} | {r['pool_beat_win']} at/above the win line, "
              f"{r['pool_top1']} in the top 1%")
        print("  best: " + ", ".join(r["pool_best_lineup"]))
        for n, v in r["old_picks"].items():
            print(f"{n:>3} entries, old order: best {v['best']} | cash {v['cash']} top10 {v['top10']} top1 {v['top1']} win {v['win']}")
        for n, v in r["picks"].items():
            print(f"{n:>3} entries: best {v['best']} | cash {v['cash']} top10 {v['top10']} top1 {v['top1']} win {v['win']}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.date}.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
