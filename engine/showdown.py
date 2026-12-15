"""DraftKings Showdown (Captain mode) boards: one game, CPT + 5 FLEX/UTIL.

Players' projections come from the freshest classic board of the same sport
that has the game on it (the NFL "Thu-Mon" board covers every game of the
week; NBA classic boards cover the night). The showdown board itself - who
is on it, CPT and FLEX salaries, upload ids - is DraftKings' DKSalaries.csv
for the draft group, whose "Roster Position" column says CPT or FLEX/UTIL.

The lineup pool is simulation-built:
  * each simulated game draws every player's points from his quantile grid
    (or a normal around his median and ceiling), correlated through a team
    factor and a game factor (and a defense moving against the opposing
    offense);
  * the best legal lineup of each simulated game is solved exactly (HiGHS
    MILP: one CPT at 1.5x salary and points, five FLEX, cap, both teams);
  * every pool lineup is then scored in every simulated game: top1 = % of
    games it lands in the pool's top 1%, cash = % in the top half, and the
    pool is ordered by top1 for tournaments.

Ownership is a showdown estimate (no showdown contest exports to fit it on
yet): FLEX ownership sums to 500%, CPT to 100%, both concentrated on
projection and value the way showdown fields play.
"""
from __future__ import annotations

import io
import logging
import math
import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.special import ndtr

log = logging.getLogger("showdown")

CAP = 50_000
N_SIMS = 1500
POOL_MAX = 400
FLEX_LABEL = {"nba": "UTIL", "nfl": "FLEX", "nhl": "UTIL"}
DEF_POS = {"DST", "K", "G"}
CORR = {  # team factor, game factor
    "nfl": (0.35, 0.20),
    "nba": (0.15, 0.25),
    "nhl": (0.30, 0.15),
}


def norm(s: str) -> str:
    s = re.sub(r"[^a-z ]", "", str(s).lower().replace("-", " "))
    return re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s).split() and " ".join(
        w for w in s.split() if w not in ("jr", "sr", "ii", "iii", "iv"))


def parse_salaries(csv_bytes: bytes) -> pd.DataFrame:
    """DKSalaries.csv of a showdown draft group -> one row per player with
    CPT and FLEX salary and upload id. Raises if it is not a showdown file."""
    df = pd.read_csv(io.BytesIO(csv_bytes), dtype=str)
    need = {"Name", "ID", "Roster Position", "Salary", "TeamAbbrev", "Game Info"}
    if not need <= set(df.columns):
        raise ValueError(f"not a DKSalaries file: {sorted(df.columns)[:8]}")
    df["slot"] = df["Roster Position"].str.upper().str.strip()
    if not (df["slot"] == "CPT").any():
        raise ValueError("no CPT rows - not a showdown board")
    df["salary"] = pd.to_numeric(df["Salary"], errors="coerce")
    df["team"] = df["TeamAbbrev"].str.upper().str.strip()
    df["pos"] = df.get("Position", df["slot"]).astype(str).str.upper().str.strip()
    df["avg"] = pd.to_numeric(df.get("AvgPointsPerGame"), errors="coerce")
    game = df["Game Info"].astype(str).str.extract(r"^(\w+)@(\w+)")
    teams = sorted(set(df["team"]))
    rows = {}
    for r in df.itertuples():
        k = (norm(r.Name), r.team)
        d = rows.setdefault(k, {"name": r.Name, "team": r.team, "pos": r.pos, "avg": r.avg})
        if r.slot == "CPT":
            d["cpt_salary"], d["cpt_did"] = int(r.salary), str(r.ID)
        else:
            d["salary"], d["did"], d["flex_slot"] = int(r.salary), str(r.ID), r.slot
    out = pd.DataFrame([v for v in rows.values() if "salary" in v and "cpt_did" in v])
    if len(teams) == 2:
        out["opp"] = out["team"].map({teams[0]: teams[1], teams[1]: teams[0]})
    else:
        out["opp"] = ""
    aw, hm = game.iloc[0, 0], game.iloc[0, 1]
    out["game"] = f"{aw}@{hm}" if isinstance(aw, str) else "@".join(teams)
    return out


def attach_projections(sd: pd.DataFrame, classic: list[dict]) -> tuple[list[dict], int]:
    """Showdown rows + classic-board players (newest board first) -> player
    dicts with projections. Returns (players, matched count)."""
    idx = {}
    for p in classic:
        idx.setdefault((norm(p["name"]), str(p.get("team", "")).upper()), p)
        idx.setdefault((norm(p["name"]), ""), p)
    players, hit = [], 0
    for r in sd.itertuples():
        c = idx.get((norm(r.name), r.team)) or idx.get((norm(r.name), ""))
        if c is not None and str(c.get("team", "")).upper() not in ("", r.team):
            c = None
        if c is not None:
            hit += 1
        proj = float(c.get("proj") or 0) if c else 0.0
        med = float(c.get("med") or proj) if c else 0.0
        out = (c is None) or c.get("status") == "out" or proj <= 0
        players.append({
            "name": r.name, "team": r.team, "opp": r.opp, "pos": r.pos,
            "game": r.game, "start": c.get("start") if c else None,
            "salary": int(r.salary), "cpt_salary": int(r.cpt_salary),
            "did": r.did, "cpt_did": r.cpt_did, "flex_slot": r.flex_slot,
            "proj": 0.0 if out else round(proj, 2), "med": 0.0 if out else round(med, 2),
            "ceil": 0.0 if out else round(float(c.get("ceil") or med * 1.6), 2),
            "q": None if out else c.get("q"), "pp": 0.0 if out else float(c.get("pp", 1.0) or 1.0),
            "status": "out" if out else "clear",
            "news": (c or {}).get("news") or (None if c else "not on any classic board - not projected"),
            "dkppg": None if pd.isna(r.avg) else round(float(r.avg), 1),
        })
    return players, hit


def _ownership(players: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    proj = np.array([p["proj"] for p in players], float)
    sal = np.array([p["salary"] for p in players], float)
    live = proj > 0
    val = np.where(live, proj / np.maximum(sal, 1000) * 1000, 0)
    c = np.where(live, proj ** 3.0, 0)
    cpt = _alloc(c, 1.0, np.full(len(c), 0.75))
    s = np.where(live, proj ** 1.6 * np.maximum(val, 0.1) ** 1.0, 0)
    # a player is in at most every lineup: CPT + FLEX <= 100%
    flex = _alloc(s, 5.0, np.clip(0.97 - cpt, 0.0, 0.95))
    return flex, cpt


def _alloc(score: np.ndarray, total: float, cap: np.ndarray) -> np.ndarray:
    w = score / score.sum() * total if score.sum() > 0 else score.astype(float)
    for _ in range(50):                       # nobody over his cap; spread the rest
        over = w > cap + 1e-12
        if not over.any():
            break
        extra = (w[over] - cap[over]).sum()
        w[over] = cap[over]
        room = (~over) & (w > 0) & (w < cap)
        if not room.any():
            break
        w[room] += extra * w[room] / w[room].sum()
    return w


def _draws(players: list[dict], quantiles: list[float] | None, sport: str,
           n: int, rng: np.random.Generator) -> np.ndarray:
    """(n_sims, n_players) simulated DK points, correlated within the game."""
    k = len(players)
    a_t, a_g = CORR.get(sport, (0.25, 0.2))
    teams = sorted({p["team"] for p in players})
    ti = {t: i for i, t in enumerate(teams)}
    zt = rng.standard_normal((n, max(len(teams), 1)))
    zg = rng.standard_normal((n, 1))
    e = rng.standard_normal((n, k))
    resid = math.sqrt(max(1 - a_t ** 2 - a_g ** 2, 0.05))
    out = np.zeros((n, k))
    for j, p in enumerate(players):
        if p["status"] == "out" or p["proj"] <= 0:
            continue
        t = ti.get(p["team"], 0)
        if p["pos"] in DEF_POS and p.get("opp") in ti:
            z = -a_t * zt[:, ti[p["opp"]]] + resid * e[:, j]     # a defense moves against their offense
        else:
            z = a_t * zt[:, t] + a_g * zg[:, 0] + resid * e[:, j]
        q = p.get("q")
        if q and quantiles and len(q) == len(quantiles):
            u = ndtr(z)
            xs = [0.0] + list(quantiles) + [1.0]
            ys = [min(q[0], 0.0)] + list(q) + [q[-1] + 1.5 * (q[-1] - q[-2] if len(q) > 1 else q[-1])]
            out[:, j] = np.interp(u, xs, ys)
        else:
            med, ceil = p["med"] or p["proj"], max(p["ceil"], p["proj"] * 1.2)
            sd = max((ceil - med) / 1.2816, 0.25 * med, 1.0)
            out[:, j] = np.maximum(med + sd * z, 0.0)
        out[:, j] *= (np.random.default_rng(j).random(n) < p["pp"]) if p["pp"] < 1 else 1.0
    return out


class _Solver:
    """Best showdown lineup for a points vector: x = [cpt_0..cpt_k, flex_0..flex_k]."""

    def __init__(self, players: list[dict]):
        k = len(players)
        self.k = k
        live = np.array([p["status"] != "out" and p["proj"] > 0 for p in players])
        sal_c = np.array([p["cpt_salary"] for p in players], float)
        sal_f = np.array([p["salary"] for p in players], float)
        teams = sorted({p["team"] for p in players})
        A, lo, hi = [], [], []
        A.append(np.r_[np.ones(k), np.zeros(k)]); lo.append(1); hi.append(1)
        A.append(np.r_[np.zeros(k), np.ones(k)]); lo.append(5); hi.append(5)
        A.append(np.r_[sal_c, sal_f]); lo.append(0); hi.append(CAP)
        for t in teams:                                   # both teams represented
            m = np.array([p["team"] == t for p in players], float)
            A.append(np.r_[m, m]); lo.append(1); hi.append(5)
        same = np.zeros((k, 2 * k))
        same[np.arange(k), np.arange(k)] = 1
        same[np.arange(k), k + np.arange(k)] = 1
        self.cons = [LinearConstraint(np.array(A), lo, hi), LinearConstraint(same, 0, 1)]
        ub = np.r_[live, live].astype(float)
        self.bounds = Bounds(np.zeros(2 * k), ub)

    def solve(self, pts: np.ndarray) -> tuple[int, tuple] | None:
        c = -np.r_[1.5 * pts, pts]
        r = milp(c, constraints=self.cons, bounds=self.bounds, integrality=np.ones(2 * self.k))
        if r.x is None:
            return None
        x = np.round(r.x).astype(int)
        cpt = int(np.flatnonzero(x[:self.k])[0])
        flex = tuple(sorted(int(i) for i in np.flatnonzero(x[self.k:])))
        return cpt, flex


def build(players: list[dict], sport: str, quantiles: list[float] | None = None,
          n_sims: int = N_SIMS, seed: int = 7) -> tuple[list[dict], list[dict]]:
    """Returns (page players: CPT rows then FLEX rows, lineups)."""
    rng = np.random.default_rng(seed)
    k = len(players)
    pts = _draws(players, quantiles, sport, n_sims, rng)
    sv = _Solver(players)
    seen = {}
    proj = np.array([p["proj"] for p in players], float)
    base = sv.solve(proj)
    if base:
        seen[base] = 0
    for s in range(n_sims):
        lu = sv.solve(pts[s])
        if lu:
            seen[lu] = seen.get(lu, 0) + 1
        if len(seen) >= POOL_MAX:
            break
    pool = list(seen)
    if not pool:
        return [], []
    # score every pool lineup in every simulated game
    C = np.zeros((len(pool), k)); Fm = np.zeros((len(pool), k))
    for li, (c, fl) in enumerate(pool):
        C[li, c] = 1.0
        Fm[li, list(fl)] = 1.0
    S = 1.5 * C @ pts.T + Fm @ pts.T                     # (lineups, sims)
    rank = (-S).argsort(axis=0).argsort(axis=0)          # 0 = best in that sim
    top1 = (rank < max(1, int(0.01 * len(pool)))).mean(axis=1) * 100
    cash = (rank < len(pool) / 2).mean(axis=1) * 100
    flex_own, cpt_own = _ownership(players)
    ceil = np.array([p["ceil"] for p in players], float)
    # page rows: CPT rows 0..k-1, FLEX rows k..2k-1
    flex_slot = players[0].get("flex_slot") or FLEX_LABEL.get(sport, "FLEX")
    page = []
    for p, o in zip(players, cpt_own):
        page.append({**{x: p[x] for x in ("name", "team", "opp", "game", "start", "status", "news", "dkppg", "pp")},
                     "pos": "CPT", "elig": ["CPT"], "salary": p["cpt_salary"], "did": p["cpt_did"],
                     "proj": round(1.5 * p["proj"], 2), "med": round(1.5 * p["med"], 2),
                     "mean": round(1.5 * p["proj"], 2), "ceil": round(1.5 * p["ceil"], 2),
                     "own": round(float(o), 5), "role": p["pos"]})
    for p, o in zip(players, flex_own):
        page.append({**{x: p[x] for x in ("name", "team", "opp", "game", "start", "status", "news", "dkppg", "pp")},
                     "pos": flex_slot, "elig": [flex_slot], "salary": p["salary"], "did": p["did"],
                     "proj": p["proj"], "med": p["med"], "mean": p["proj"], "ceil": p["ceil"],
                     "own": round(float(o), 5), "role": p["pos"]})
    lineups = []
    order = np.lexsort((-np.array([1.5 * proj[c] + proj[list(f)].sum() for c, f in pool]), -top1))
    for rk, li in enumerate(order):
        c, fl = pool[li]
        idx = [c] + [k + i for i in fl]
        lineups.append({
            "p": idx, "s": ["CPT"] + [flex_slot] * 5,
            "proj": round(float(1.5 * proj[c] + proj[list(fl)].sum()), 2),
            "ceil": round(float(1.5 * ceil[c] + ceil[list(fl)].sum()), 1),
            "sal": int(players[c]["cpt_salary"] + sum(players[i]["salary"] for i in fl)),
            "own": round(float(100 * (cpt_own[c] + flex_own[list(fl)].sum())), 1),
            "top1": round(float(top1[li]), 2), "cash": round(float(cash[li]), 1),
            "port": rk, "src": "showdown-sim", "opt_n": int(seen[pool[li]]),
        })
    return page, lineups


def payload(sport: str, dg: int, starts, label: str, players: list[dict],
            quantiles: list[float] | None = None) -> dict | None:
    live = [p for p in players if p["status"] != "out" and p["proj"] > 0]
    if len({p["team"] for p in live}) < 2 or len(live) < 8:
        log.warning("showdown %s: only %d projected players - skipped", dg, len(live))
        return None
    page, lineups = build(players, sport, quantiles)
    if not lineups:
        return None
    flex_slot = players[0].get("flex_slot") or FLEX_LABEL.get(sport, "FLEX")
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sport": sport, "site": "dk", "kind": "showdown", "draft_group": int(dg),
        "label": label,
        "locks": pd.Timestamp(starts).isoformat() if starts is not None else None,
        "field_size": 50_000,
        "roster": {"slots": ["CPT"] + [flex_slot] * 5, "flex_positions": [flex_slot],
                   "salary_cap": CAP, "min_games": 1, "min_teams": 2},
        "players": page, "lineups": lineups,
        "showdown": {"sims": N_SIMS, "pool": len(lineups),
                     "note": "Captain scores 1.5x. Projections from this week's classic board; "
                             "showdown ownership is an estimate."},
    }
