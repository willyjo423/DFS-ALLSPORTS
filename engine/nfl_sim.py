"""Contest simulation for DraftKings NFL classic
(QB RB RB WR WR WR TE FLEX DST).

Correlations are pairwise, measured on 2024-2026 walk-forward residuals
(actual minus projection, players projected 5+), and assembled into one
matrix per slate (a Gaussian copula; each player's own spread comes from his
published quantiles):

  same team        QB-WR +0.36  QB-TE +0.27  QB-RB +0.07  WR-WR +0.04
                   RB-RB -0.04  DST-own QB -0.10
  across the game  QB-QB +0.22  WR-WR +0.14  QB-WR +0.13
                   DST v their QB -0.37, RB -0.24, WR -0.16; DST-DST -0.26

A factor model cannot hold these: receivers on opposite sides of a game move
together MORE than teammates do, because teammates split the same targets.

The field: sharp entries that stack a QB with two pass catchers and often
bring one back, and casual entries drawn by ownership alone.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy.special import ndtr

from engine.nhl_sim import _inverse_cdf

log = logging.getLogger("nfl_sim")

OWN = {("QB", "WR"): 0.36, ("QB", "TE"): 0.27, ("QB", "RB"): 0.07,
       ("WR", "WR"): 0.04, ("WR", "TE"): 0.04, ("TE", "TE"): 0.0,
       ("RB", "WR"): 0.03, ("RB", "TE"): 0.03, ("RB", "RB"): -0.04,
       ("QB", "QB"): 0.0, ("DST", "QB"): -0.10, ("DST", "RB"): 0.04,
       ("DST", "WR"): -0.03, ("DST", "TE"): -0.03}
OPP = {("QB", "QB"): 0.22, ("QB", "WR"): 0.13, ("QB", "TE"): 0.10,
       ("QB", "RB"): 0.04, ("WR", "WR"): 0.14, ("WR", "TE"): 0.10,
       ("TE", "TE"): 0.07, ("RB", "WR"): 0.05, ("RB", "TE"): 0.04,
       ("RB", "RB"): 0.02, ("DST", "QB"): -0.37, ("DST", "RB"): -0.24,
       ("DST", "WR"): -0.16, ("DST", "TE"): -0.14, ("DST", "DST"): -0.26}
MIN_PROJ_CORR = 3.0       # deep backups are simulated independently
FIELD_MIX = ((0.92, 3.0, True), (0.80, 0.0, False))
SLOTS = {"QB": 1, "RB": 2, "WR": 3, "TE": 1, "DST": 1}


def _pair(table, a, b):
    return table.get((a, b), table.get((b, a), 0.0))


def correlation(players: list[dict]) -> np.ndarray:
    n = len(players)
    pos = [str(p["pos"]) for p in players]
    team = [str(p.get("team")) for p in players]
    opp = [str(p.get("opp")) for p in players]
    live = np.array([(p.get("proj") or p.get("med") or 0) >= MIN_PROJ_CORR
                     or str(p["pos"]) == "DST" for p in players])
    C = np.eye(n)
    for i in range(n):
        if not live[i]:
            continue
        for j in range(i + 1, n):
            if not live[j]:
                continue
            if team[i] == team[j]:
                c = _pair(OWN, pos[i], pos[j])
            elif opp[i] == team[j]:
                c = _pair(OPP, pos[i], pos[j])
            else:
                continue
            C[i, j] = C[j, i] = c
    # Nearest correlation matrix by eigenvalue clipping (pairwise values are
    # each measured on their own and need not be jointly consistent).
    w, V = np.linalg.eigh(C)
    if w.min() < 1e-6:
        C = (V * np.maximum(w, 1e-6)) @ V.T
        d = np.sqrt(np.diag(C))
        C = C / np.outer(d, d)
    return C


def simulate_scores(payload: dict, sims: int, rng) -> np.ndarray:
    players = payload["players"]
    qs = payload.get("quantiles") or [0.1, 0.25, 0.5, 0.75, 0.9, 0.97]
    n = len(players)
    L = np.linalg.cholesky(correlation(players) + 1e-9 * np.eye(n))
    Z = rng.standard_normal((sims, n)) @ L.T
    U = ndtr(Z)
    out = np.zeros((sims, n))
    for i, p in enumerate(players):
        if p.get("status") == "out":
            continue
        q = p.get("q") or [p.get("med") or 0.0] * len(qs)
        x = _inverse_cdf(qs, q, U[:, i])
        pp = float(p.get("pp") or 1.0)
        target = (p.get("proj") or p.get("med") or 0.0) / (pp if 0 < pp < 1 else 1.0)
        m = float(np.mean(x))
        if m > 0 and target > 0:
            x = x * (target / m)
        out[:, i] = np.where(rng.random(sims) < pp, x, 0.0) if pp < 1 else x
    return out


def build_field(payload: dict, size: int, rng, floor: float, value_power: float,
                stack: bool, best: float, tries: int = 40) -> np.ndarray:
    players = payload["players"]
    cap = payload["roster"].get("salary_cap", 50_000)
    n = len(players)
    own = np.array([max(p.get("own") or 0.0, 0.0) for p in players])
    sal = np.array([p.get("salary") or 0 for p in players], float)
    proj = np.array([p.get("proj") or p.get("med") or 0.0 for p in players])
    pos = [str(p["pos"]) for p in players]
    team = [p["team"] for p in players]
    opp = [p.get("opp") for p in players]
    ok = np.array([p.get("status") != "out" and (p.get("own") or 0) > 0.001 for p in players])
    w = own * ((proj / np.maximum(sal, 1) * 1000 / 3.0) ** value_power if value_power else 1)
    idx = {s: np.array([i for i in range(n) if ok[i] and pos[i] == s]) for s in SLOTS}
    if any(not len(idx[s]) for s in SLOTS):
        return np.zeros((0, 9), dtype=int)
    out, att = [], 0
    while len(out) < size and att < size * tries:
        att += 1
        need = dict(SLOTS)
        qw = w[idx["QB"]] + 1e-9
        q = int(rng.choice(idx["QB"], p=qw / qw.sum()))
        chosen = [q]
        need["QB"] = 0
        if stack:
            mates = np.array([i for i in np.concatenate([idx["WR"], idx["TE"]])
                              if team[i] == team[q]])
            if len(mates) >= 2:
                mw = w[mates] + 1e-9
                for i in rng.choice(mates, size=2, replace=False, p=mw / mw.sum()):
                    chosen.append(int(i))
                    need[pos[i]] -= 1
            back = np.array([i for i in np.concatenate([idx["WR"], idx["TE"], idx["RB"]])
                             if team[i] == opp[q] and i not in chosen])
            if len(back) and rng.random() < 0.6:
                bw = w[back] + 1e-9
                i = int(rng.choice(back, p=bw / bw.sum()))
                if need[pos[i]] > 0:
                    chosen.append(i)
                    need[pos[i]] -= 1
        bad = False
        for s in ("RB", "WR", "TE", "DST"):
            while need[s] > 0:
                cand = idx[s][~np.isin(idx[s], chosen)]
                if not len(cand):
                    bad = True
                    break
                cw = w[cand] + 1e-9
                chosen.append(int(rng.choice(cand, p=cw / cw.sum())))
                need[s] -= 1
            if bad:
                break
        if bad:
            continue
        flex = np.concatenate([idx["RB"], idx["WR"], idx["TE"]])
        flex = flex[~np.isin(flex, chosen)]
        if not len(flex):
            continue
        fw = w[flex] + 1e-9
        chosen.append(int(rng.choice(flex, p=fw / fw.sum())))
        spent = sal[chosen].sum()
        if (len(set(chosen)) == 9 and 0.94 * cap <= spent <= cap
                and proj[chosen].sum() >= floor * best):
            out.append(chosen)
    return np.array(out, dtype=int).reshape(-1, 9)


def rank_pool(payload: dict, sims: int = 20000, field: int = 5000, seed: int = 13):
    pool = payload.get("lineups") or []
    if not pool or not payload.get("players"):
        return None
    rng = np.random.default_rng(seed)
    S = simulate_scores(payload, sims, rng)
    best = max(L["proj"] for L in pool)
    parts = [build_field(payload, field // len(FIELD_MIX), rng, fl, vp, st, best)
             for fl, vp, st in FIELD_MIX]
    parts = [x for x in parts if len(x)]
    if not parts or sum(len(x) for x in parts) < 300:
        log.warning("nfl sim: field too small; lineups left unranked")
        return None
    Fd = np.vstack(parts)
    q99, q999, q90, q55 = (np.empty(sims) for _ in range(4))
    for a in range(0, sims, 250):
        fs = S[a:a + 250][:, Fd].sum(axis=2)
        q99[a:a + 250] = np.quantile(fs, 0.99, axis=1)
        q999[a:a + 250] = np.quantile(fs, 0.999, axis=1)
        q90[a:a + 250] = np.quantile(fs, 0.90, axis=1)
        q55[a:a + 250] = np.quantile(fs, 0.55, axis=1)
    ls = S[:, np.array([L["p"] for L in pool])].sum(axis=2)
    for k, L in enumerate(pool):
        L["top1"] = round(float((ls[:, k] > q99).mean() * 100), 2)
        L["top01"] = round(float((ls[:, k] > q999).mean() * 100), 3)
        L["top10"] = round(float((ls[:, k] > q90).mean() * 100), 1)
        L["cash"] = round(float((ls[:, k] > q55).mean() * 100), 1)
    payload["sim"] = {"sims": sims, "field": int(len(Fd))}
    from engine import portfolio as PF
    PF.assign(pool, ls, q999, q99)
    top = max(pool, key=lambda L: L["top1"])
    log.info("nfl sim: %d sims x %d field lineups; best top-1%% %.2f%% (%s)",
             sims, len(Fd), top["top1"], top["src"])
    return {"S": S, "Fd": Fd, "ls": ls}
