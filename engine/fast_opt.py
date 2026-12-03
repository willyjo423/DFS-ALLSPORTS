"""Fast legal-optimum solver for scenario lineups (DK classic, slot rosters).

The constraint matrix depends only on the board (who can fill which slot,
salaries, team caps), so it is built once; each simulated slate only changes
the objective. scipy's HiGHS MILP then solves a slate in ~0.1-0.2s, which is
what lets a publish run solve thousands of slates instead of 600.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix


def _elig(p: dict, sport: str) -> list[str]:
    if sport == "nba":
        return list(p.get("elig") or [p.get("pos")])
    pos = p.get("pos")
    return ["G"] if pos == "G" else [pos, "UTIL"]


class Solver:
    def __init__(self, players: list[dict], roster: dict, sport: str):
        slots = list(roster["slots"])
        n, S = len(players), len(slots)
        self.n, self.S, self.slots = n, S, slots
        ok = np.zeros((n, S), bool)
        for i, p in enumerate(players):
            if p.get("status") == "out":
                continue
            e = set(_elig(p, sport))
            for s, sl in enumerate(slots):
                ok[i, s] = sl in e
        self.var = np.argwhere(ok)                  # (player, slot) pairs
        V = len(self.var)
        rows, cols, lo, hi = [], [], [], []
        r = 0
        for s in range(S):                          # each slot filled once
            for v in np.where(self.var[:, 1] == s)[0]:
                rows.append(r); cols.append(v)
            lo.append(1); hi.append(1); r += 1
        for i in range(n):                          # each player at most once
            vs = np.where(self.var[:, 0] == i)[0]
            if len(vs) > 1:
                for v in vs:
                    rows.append(r); cols.append(v)
                lo.append(0); hi.append(1); r += 1
        data = [1.0] * len(rows)
        sal = np.array([float(players[i]["salary"]) for i in self.var[:, 0]])
        A = csr_matrix((data, (rows, cols)), shape=(r, V)).toarray()
        A = np.vstack([A, sal[None, :]])
        lo.append(0); hi.append(float(roster.get("salary_cap") or 50000))
        if sport == "nhl":                          # at most max_per_team - 1 skaters a team
            cap = int(roster.get("max_per_team") or 6) - 1
            teams = sorted({p["team"] for p in players})
            for t in teams:
                row = np.array([1.0 if players[i]["team"] == t and players[i].get("pos") != "G" else 0.0
                                for i in self.var[:, 0]])
                A = np.vstack([A, row]); lo.append(0); hi.append(cap)
        self.A, self.lo, self.hi = A, np.array(lo, float), np.array(hi, float)

    def solve(self, score: np.ndarray, force: tuple = ()) -> list[int] | None:
        A, lo, hi = self.A, self.lo, self.hi
        for grp, k in force:
            row = np.isin(self.var[:, 0], list(grp)).astype(float)
            A = np.vstack([A, row]); lo = np.append(lo, k); hi = np.append(hi, len(grp))
        c = -np.asarray(score, float)[self.var[:, 0]]
        res = milp(c, constraints=LinearConstraint(A, lo, hi),
                   integrality=np.ones(len(c)), bounds=Bounds(0, 1),
                   options={"time_limit": 5})
        if res.x is None:
            return None
        x = res.x > 0.5
        picked = self.var[x]
        order = sorted(picked.tolist(), key=lambda ps: ps[1])
        return [int(i) for i, _ in order]           # players in slot order
