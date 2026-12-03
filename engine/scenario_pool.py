"""Scenario lineups: the best lineup in each of N simulated versions of the slate.

Why (study_optimal.py, 2026-11-22): on most nights the hindsight-best lineup
was mostly made of players already somewhere in our pool, but the pool never
put them together. NBA: the pool's players could make 95% of the optimal
score, the pool's best lineup made 82%. CFB: 90% vs 63%. The projection and
ceiling families all chase one number per player, so they keep rebuilding
the same core and the combinations that win a night (two cheap players
booming together, a game shooting out) are never built.

So: draw N slates from the sim (with its correlations - stacks, games, the
'model was right about this team' scenario), solve the legal optimum of each
with the sport's own pool builder and roster rules, and add the distinct
results to the pool. The normal top-1% / ROI ranking then decides whether
any of them is worth playing.

2026-12-02, first-place replay (13 NBA nights 11/18-12/01, 16 NHL slates
11/17-11/30, scored on final results against a simulated field): adding 600
scenario lineups made the pool hold a lineup that beat 99.9% of the field on
77% of NBA nights (46% without) and 81% of NHL slates (56% without). So they
are on by default for both sports, 600 per board.
"""
from __future__ import annotations

import copy
import logging
import math
import time

import numpy as np

log = logging.getLogger("scenario_pool")
N_SCENARIOS = 600     # simulated slates solved per board (time budget permitting)
KEEP = 150            # scenario lineups kept after the contest sim ranks them
# Sports where scenario lineups only appear on request (the SCENARIO-only
# box): 189 historical NBA nights, they lowered tournament ROI under the
# ROI and top-1% sorts without adding top-1% finishes (2026-11-23).
OPT_IN: set = set()   # 2026-12-02: back on for NBA (first-place replay, see below)
# Sports kept on the first version (60 slates, every optimum kept): NHL's
# 54-night backtest went from 37% to 22% 20-entry top-1% nights under v2.
V1_SPORTS = {"nhl"}
V1_N = 600            # slates solved in v1 mode (60 until 2026-12-02)
MODE = "v2"           # "v1" = 60 slates, every distinct optimum kept (2026-11-22)
MAX_SECONDS = 240     # per slate, so a publish run never times out on them
# NBA, 2026-12-03: 3,000 slates with the fast solver (engine/fast_opt.py) on
# every core. Replay on George's 8 real DK contests (6 nights, 11/20-12/01),
# same field, 600 vs 3,000 scenario lineups: the pool reached the real
# winner's score on 3 of 7 nights instead of 1; the 20-lineup first-place set
# went from 81st to 4th of 583 on 12/01 and was never worse; the 150 set won
# both 11/30 contests (was 3rd and 1st) and went 149th -> 89th of 14,151 on
# 11/20. Fewer slates are solved if the time budget runs out.
NBA_FAST_N = 0       # off: 2026-12-03 CI run passed 60 min (see below); 3000 when fixed
NBA_FAST_SECONDS = 540


def draws(sport: str, payload: dict, n: int, rng) -> np.ndarray:
    if sport == "nba":
        from engine import nba_sim as SIM
        return SIM.simulate_scores(payload["players"], n, rng)
    SIM = __import__(f"engine.{sport}_sim", fromlist=["x"])
    return SIM.simulate_scores(payload, n, rng)


_SV = None


def _init(players, roster, sport):
    global _SV
    from engine.fast_opt import Solver
    _SV = Solver(players, roster, sport)


def _solve_chunk(rows):
    return [_SV.solve(r) for r in rows]


def _fast_optima(payload: dict, sport: str, S: np.ndarray, max_seconds: float) -> list:
    """Each simulated slate's legal optimum, on every core, within the budget."""
    import os
    from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
    workers = max(1, (os.cpu_count() or 2))
    chunks = [S[i:i + 50] for i in range(0, len(S), 50)]
    out, t0 = [], time.time()
    with ProcessPoolExecutor(workers, initializer=_init,
                             initargs=(payload["players"], payload["roster"], sport)) as ex:
        todo = {ex.submit(_solve_chunk, c) for c in chunks[:workers * 2]}
        nxt = workers * 2
        while todo:
            done, todo = wait(todo, return_when=FIRST_COMPLETED)
            for f in done:
                try:
                    out.extend(f.result())
                except Exception as exc:                       # noqa: BLE001
                    log.debug("scenario chunk failed: %s", exc)
            if nxt < len(chunks) and time.time() - t0 < max_seconds:
                todo.add(ex.submit(_solve_chunk, chunks[nxt])); nxt += 1
    log.info("fast scenario solver: %d of %d slates in %.0fs on %d cores",
             len(out), len(S), time.time() - t0, workers)
    return out


def add(payload: dict, sport: str, n: int = N_SCENARIOS, seed: int = 5,
        max_seconds: float | None = None) -> int:
    pool = payload.get("lineups")
    if not pool:
        return 0
    if sport == "nba" and NBA_FAST_N:
        return _add_fast(payload, sport, NBA_FAST_N, seed, NBA_FAST_SECONDS)
    players, roster = payload["players"], payload["roster"]
    if MODE == "v1" or sport in V1_SPORTS:
        n = V1_N
    rng = np.random.default_rng(seed)
    S = draws(sport, payload, n, rng)
    have = {tuple(sorted(L["p"])) for L in pool}
    freq: dict = {}
    pcount = np.zeros(len(players))
    solved = 0
    proj = np.array([float(p.get("proj") or p.get("med") or 0) for p in players])
    ceil = np.array([float(p.get("ceil") or p.get("proj") or 0) * min(float(p.get("pp") or 1.0), 1.0)
                     for p in players])
    own = np.clip(np.array([float(p.get("own") or 0) for p in players]), 0, 1)
    size = len(roster["slots"])
    fs = int(payload.get("field_size") or 100_000)
    added = 0
    t0 = time.time()
    for k in range(len(S)):
        if max_seconds and time.time() - t0 > max_seconds:
            break
        pl = copy.deepcopy(players)
        for i, p in enumerate(pl):
            v = max(float(S[k, i]), 0.0)
            p["med"] = p["proj"] = p["mean"] = p["ceil"] = v if v > 0 else 0.0
        try:
            if sport == "nba":
                from engine import nba_pool as NP
                got = NP.build(pl, fs, per_objective=1, lambdas=(0.0,), bases=("median",))
            else:
                from engine import lineup_pool as LP
                got = LP.build(pl, roster, fs, lambdas=(0.0,), per_objective=1, stacks=False)
        except Exception as exc:                               # noqa: BLE001
            log.debug("scenario %d failed: %s", k, exc)
            continue
        L = next((x for x in got if len(x["p"]) == size and len(set(x["p"])) == size), None)
        if not L:
            continue
        key = tuple(sorted(L["p"]))
        solved += 1
        pcount[list(L["p"])] += 1
        freq[key] = freq.get(key, 0) + 1
        if key in have:
            for x in pool:
                if x.get("src") == "scenario" and tuple(sorted(x["p"])) == key:
                    x["freq"] = freq[key]
            continue
        have.add(key)
        idx = list(L["p"])
        o = own[idx]
        new = {"p": idx, "proj": round(float(proj[idx].sum()), 2),
               "ceil": round(float(ceil[idx].sum()), 2),
               "sal": int(sum(players[i]["salary"] for i in idx)),
               "own": round(float(100 * o.sum()), 1),
               "dup": round(float(fs * math.prod(max(x, 1e-4) for x in o)), 4),
               "src": "scenario", "freq": 1}
        if sport in OPT_IN:
            new["optin"] = True
        if "s" in L:
            new["s"] = L["s"]
        pool.append(new)
        added += 1
    # each player's share of the simulated slates' best lineups ("optimal %")
    if solved:
        for i, p in enumerate(players):
            p["sopt"] = round(float(100 * pcount[i] / solved), 1)
        payload["scenarios"] = {"solved": solved}
    log.info("scenario lineups: %d distinct from %d solved slates", added, solved)
    return added


def _add_fast(payload: dict, sport: str, n: int, seed: int, max_seconds: float) -> int:
    pool = payload["lineups"]
    players, roster = payload["players"], payload["roster"]
    S = draws(sport, payload, n, np.random.default_rng(seed))
    got = _fast_optima(payload, sport, S, max_seconds)
    have = {tuple(sorted(L["p"])) for L in pool}
    proj = np.array([float(p.get("proj") or p.get("med") or 0) for p in players])
    ceil = np.array([float(p.get("ceil") or p.get("proj") or 0) * min(float(p.get("pp") or 1.0), 1.0)
                     for p in players])
    own = np.clip(np.array([float(p.get("own") or 0) for p in players]), 0, 1)
    fs = int(payload.get("field_size") or 100_000)
    pcount = np.zeros(len(players)); freq: dict = {}; added = solved = 0
    for idx in got:
        if not idx or len(idx) != len(roster["slots"]) or len(set(idx)) != len(idx):
            continue
        solved += 1
        pcount[idx] += 1
        key = tuple(sorted(idx))
        freq[key] = freq.get(key, 0) + 1
        if key in have:
            continue
        have.add(key)
        o = own[idx]
        pool.append({"p": list(idx), "proj": round(float(proj[idx].sum()), 2),
                     "ceil": round(float(ceil[idx].sum()), 2),
                     "sal": int(sum(players[i]["salary"] for i in idx)),
                     "own": round(float(100 * o.sum()), 1),
                     "dup": round(float(fs * math.prod(max(x, 1e-4) for x in o)), 4),
                     "src": "scenario", "freq": 1, "s": list(roster["slots"])})
        added += 1
    for L in pool:
        if L.get("src") == "scenario":
            L["freq"] = freq.get(tuple(sorted(L["p"])), L.get("freq", 1))
    if solved:
        for i, p in enumerate(players):
            p["sopt"] = round(float(100 * pcount[i] / solved), 1)
        payload["scenarios"] = {"solved": solved}
    log.info("scenario lineups: %d distinct from %d solved slates", added, solved)
    return added


def trim(payload: dict, keep: int = KEEP) -> int:
    """After the contest sim: keep the scenario lineups that rank in the top
    `keep` by large-tournament ROI or by top-1% rate, that the portfolio
    picked, or that were the best lineup in 2+ simulated slates."""
    if MODE == "v1" or payload.get("sport") in V1_SPORTS:
        return 0
    pool = payload.get("lineups") or []
    sc = [L for L in pool if L.get("src") == "scenario"]
    if len(sc) <= keep:
        return 0
    roi = lambda L: ((L.get("roit") or {}).get("large", L.get("roi")) or -1e9)
    ok = {id(L) for L in sorted(sc, key=lambda L: -roi(L))[:keep]}
    ok |= {id(L) for L in sorted(sc, key=lambda L: -(L.get("top1") or 0))[:keep]}
    ok |= {id(L) for L in sc if "port" in L or (L.get("freq") or 1) >= 2}
    before = len(pool)
    payload["lineups"] = [L for L in pool if L.get("src") != "scenario" or id(L) in ok]
    return before - len(payload["lineups"])


def safe_add(payload: dict, sport: str, log_=None) -> None:
    """For the publishers: scenario lineups, never at the cost of the slate."""
    try:
        k = add(payload, sport, N_SCENARIOS, max_seconds=MAX_SECONDS)
        (log_ or log).info("scenario lineups: %d added", k)
    except Exception as exc:                                   # noqa: BLE001
        (log_ or log).warning("scenario lineups failed (%s)", str(exc)[:80])


def safe_trim(payload: dict, log_=None) -> None:
    try:
        k = trim(payload)
        if k:
            (log_ or log).info("scenario lineups: %d trimmed after ranking", k)
    except Exception as exc:                                   # noqa: BLE001
        (log_ or log).warning("scenario trim failed (%s)", str(exc)[:80])
