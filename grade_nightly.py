"""Grade last night's NBA and NHL boards against the box scores.

    python grade_nightly.py                 # yesterday (Eastern)
    python grade_nightly.py --date 2026-11-18

For each sport, the main slate's lock-time board (the last version written,
which docs/data/archive keeps) is scored against final box scores:

  players  - how far off our final projection, the model alone and the props
             alone were, and the regression of (actual - model) on
             (props - model): the weight the props deserved that night.
  minutes  - NBA only: how far off the minutes were.
  lineups  - our pool's average and best, the top 5 by Cash and by Top 1%,
             and the best legal lineup in hindsight.

Each night is written to docs/data/grades/<sport>/<date>.json, and
docs/data/grades/<sport>/summary.json pools every night graded so far. The
props blend reads its weight from that summary once there are enough nights
(see props_weight.py), so the model tunes itself.
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import time
import unicodedata
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

log = logging.getLogger("grade_nightly")
HERE = Path(__file__).resolve().parent
DATA = HERE / "docs" / "data"
OUT = DATA / "grades"
ET = timezone(timedelta(hours=-5))


def key(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    for junk in (".", " jr", " sr", " iii", " ii", " iv", "'"):
        s = s.replace(junk, "")
    return " ".join(s.split())


# ------------------------------------------------------------------ boards
def lock_board(sport: str, day: str) -> dict | None:
    """The biggest slate of the night, as last written before lock."""
    seen = {}
    d0 = date.fromisoformat(day)
    for folder in (d0, d0 + timedelta(days=1)):
        for f in (DATA / "archive" / folder.isoformat()).glob(f"{sport}_dk_classic_*.json"):
            seen[f.name] = f
    for f in DATA.glob(f"{sport}_dk_classic_*.json"):
        seen.setdefault(f.name, f)
    best = None
    for f in seen.values():
        try:
            b = json.loads(f.read_text())
        except Exception:                                      # noqa: BLE001
            continue
        locks = b.get("locks")
        if not locks:
            continue
        try:
            on = datetime.fromisoformat(locks).astimezone(ET).date().isoformat()
        except ValueError:
            continue
        if on != day or not b.get("lineups"):
            continue
        if best is None or len(b["players"]) > len(best["players"]):
            best = b
    return best


# ----------------------------------------------------------------- actuals
def nba_actuals(day: str) -> dict:
    import nba_fetch as F
    import pandas as pd
    rows = []
    for g in F.games_on(date.fromisoformat(day)):
        rows += F.parse(F._get(F.SUMMARY, event=g["id"]), g["id"], g["date"])
        time.sleep(0.4)
    if not rows:
        return {}
    df = pd.DataFrame(rows)
    df["dk"] = F.dk_points(df)
    return {key(r.name): {"dk": float(r.dk), "min": float(r.min or 0) if r.played else 0.0,
                          "team": F.canon(r.team)} for r in df.itertuples()}


def nhl_actuals(day: str) -> dict:
    import requests
    ua = {"User-Agent": "Mozilla/5.0"}
    sc = requests.get(f"https://api-web.nhle.com/v1/score/{day}", headers=ua, timeout=30).json()
    out = {}
    for g in sc.get("games", []):
        if g.get("gameState") not in ("OFF", "FINAL"):
            continue
        b = requests.get(f"https://api-web.nhle.com/v1/gamecenter/{g['id']}/boxscore",
                         headers=ua, timeout=30).json()
        for side in ("awayTeam", "homeTeam"):
            team = b[side]["abbrev"]
            st = b["playerByGameStats"][side]
            for grp in ("forwards", "defense"):
                for p in st.get(grp, []):
                    gl, a, s, bl = (p.get("goals", 0), p.get("assists", 0),
                                    p.get("sog", 0), p.get("blockedShots", 0))
                    sh = p.get("shPoints", 0) or 0
                    dk = (8.5 * gl + 5 * a + 1.5 * s + 1.3 * bl + 2 * sh
                          + 3 * (gl >= 3) + 3 * (s >= 5) + 3 * (bl >= 3) + 3 * (gl + a >= 3))
                    out[_nhl_key(p, team)] = {"dk": dk, "team": team,
                                              "toi": _mins(p.get("toi"))}
            for p in st.get("goalies", []):
                dec = p.get("decision")
                sv, ga = p.get("saves") or 0, p.get("goalsAgainst") or 0
                started = (bool(p.get("starter")) if "starter" in p
                           else _mins(p.get("toi")) >= 30)
                if not dec and not sv:
                    out[_nhl_key(p, team)] = {"dk": 0.0, "team": team, "started": started}
                    continue
                dk = (0.7 * sv - 3.5 * ga + 6 * (dec == "W") + 2 * (dec == "O")
                      + 4 * (ga == 0 and dec == "W") + 3 * (sv >= 35))
                out[_nhl_key(p, team)] = {"dk": dk, "team": team, "started": started}
        time.sleep(0.3)
    return out


def _mins(mmss) -> float:
    try:
        m, s = str(mmss).split(":")
        return int(m) + int(s) / 60
    except (ValueError, AttributeError):
        return 0.0


def _nhl_key(p, team):
    nm = (p.get("name") or {}).get("default", "")       # "J. Hughes"
    first, _, last = nm.partition(". ")
    return f"{team}|{first[:1].lower()}|{key(last or nm)}"


def _loose(s: str) -> str:
    """German-style transliterations folded: Stuetzle = Stutzle (Stützle)."""
    for a, b in (("ue", "u"), ("oe", "o"), ("ae", "a")):
        s = s.replace(a, b)
    return s.replace("-", " ").replace(" ", "")


def match(sport: str, p: dict, act: dict):
    if sport == "nba":
        hit = act.get(key(p["name"]))
        if hit is None:
            want = _loose(key(p["name"]))
            hits = [v for k, v in act.items() if _loose(k) == want]
            hit = hits[0] if len(hits) == 1 else None
        if hit is None:
            # Same team, same surname, first names where one starts the other:
            # DraftKings "Alexandre Sarr" is the box score's "Alex Sarr"
            # (55.5 pts on 2026-12-26, graded 0 before this).
            f0, _, l0 = key(p["name"]).partition(" ")
            hits = [v for k, v in act.items()
                    if str(v.get("team", "")).upper() == str(p.get("team", "")).upper()
                    and k.partition(" ")[2] == l0
                    and (k.partition(" ")[0].startswith(f0) or f0.startswith(k.partition(" ")[0]))]
            hit = hits[0] if len(hits) == 1 else None
        return hit
    first, _, last = p["name"].partition(" ")
    hit = act.get(f"{p['team']}|{first[:1].lower()}|{key(last)}")
    if hit is None:                     # same team and initial, loose surname
        want = (f"{p['team']}|{first[:1].lower()}|", _loose(key(last)))
        hits = [v for k, v in act.items() if k.startswith(want[0])
                and (_loose(k[len(want[0]):]) == want[1]
                     or _loose(k[len(want[0]):]).endswith(want[1])
                     or want[1].endswith(_loose(k[len(want[0]):])))]
        hit = hits[0] if len(hits) == 1 else None
    return hit


# ------------------------------------------------------------------- grade
def grade(sport: str, day: str) -> dict | None:
    board = lock_board(sport, day)
    if not board:
        log.info("%s %s: no locked board found", sport, day)
        return None
    act = nba_actuals(day) if sport == "nba" else nhl_actuals(day)
    if not act:
        log.info("%s %s: no final box scores", sport, day)
        return None
    P = board["players"]
    teams_in = {v.get("team") for v in act.values()}
    for p in P:
        # A team whose game is missing from the box scores (postponed, not
        # final) says nothing about its players: never call them scratched.
        p["_team_in"] = p.get("team") in teams_in
        a = match(sport, p, act)
        p["_act"] = float(a["dk"]) if a else 0.0
        p["_found"] = a is not None
        p["_min"] = (a or {}).get("min")
        p["_toi"] = (a or {}).get("toi")
        p["_started"] = (a or {}).get("started")
    played = [p for p in P if p["_found"] and p.get("status") != "out"
              and (sport != "nba" or (p["_min"] or 0) > 0)]

    def mae(rows, k):
        v = [abs(p["_act"] - float(p[k])) for p in rows if p.get(k) is not None]
        return round(float(np.mean(v)), 3) if v else None

    out = {"sport": sport, "date": day, "slate": board.get("label"),
           "draft_group": board.get("draft_group"), "players": len(P),
           "graded": len(played), "mae_final": mae(played, "proj")}
    # REPORT CARD (shown on the page). The bar a projection has to clear is
    # each player's season DK average: if we cannot beat that, the model adds
    # nothing. Graded on the same players; NBA players with 0 minutes count
    # as late scratches below, not here.
    base = [p for p in played if p.get("dkppg") is not None and p.get("proj") is not None]
    if base:
        out["mae_ours"] = mae(base, "proj")
        out["mae_season_avg"] = mae(base, "dkppg")
        out["n_card"] = len(base)
    chalk = [p for p in P if p["_found"] and p.get("status") != "out" and float(p.get("own") or 0) >= 0.30]
    if chalk:
        out["chalk"] = {"n": len(chalk),
                        "bias": round(float(np.mean([p["_act"] - float(p["proj"]) for p in chalk])), 2)}
    pr = [p for p in played if p.get("props") is not None and p.get("model")]
    if pr:
        m = np.array([float(p["model"]) for p in pr])
        k = np.array([float(p["props"]) for p in pr])
        y = np.array([p["_act"] for p in pr])
        x, z = k - m, y - m
        out["props"] = {"n": len(pr), "mae_model": round(float(np.abs(y - m).mean()), 3),
                        "mae_props": round(float(np.abs(y - k).mean()), 3),
                        "mae_final": mae(pr, "proj"),
                        "sxy": float(x @ z), "sxx": float(x @ x),
                        "weight": round(float(x @ z / (x @ x)), 3) if x @ x > 0 else None}
    if sport == "nba":
        mm = [(p["min"], p["_min"]) for p in played if p.get("min")]
        if mm:
            a = np.array(mm, float)
            out["minutes"] = {"n": len(a), "mae": round(float(np.abs(a[:, 1] - a[:, 0]).mean()), 2),
                              "bias": round(float((a[:, 1] - a[:, 0]).mean()), 2)}
    late = [p["name"] for p in P if p["_found"] and sport == "nba" and not p["_min"]
            and p.get("status") != "out" and float(p.get("proj") or 0) > 10]
    if late:
        out["late_scratches"] = late
    L = board["lineups"]
    for x in L:
        x["_act"] = sum(P[i]["_act"] for i in x["p"])
    acts = np.array([x["_act"] for x in L])
    out["pool"] = {"n": len(L), "avg": round(float(acts.mean()), 1),
                   "best": round(float(acts.max()), 1)}
    for sort in ("cash", "top1"):
        if any(sort in x for x in L):
            top = sorted(L, key=lambda x: -x.get(sort, 0))[:5]
            out["pool"][f"top5_{sort}"] = [round(x["_act"], 1) for x in top]
    try:
        Q = copy.deepcopy(P)
        for q in Q:
            q["proj"] = q["med"] = q["mean"] = q["ceil"] = q["_act"]
            q["pp"] = 1.0
            q["status"] = "clear" if q["_found"] else "out"
        if sport == "nba":
            from engine import nba_pool as POOL
            o = POOL.optimal_lineup(Q)
        else:
            from engine import lineup_pool as LP
            o = LP.optimal_lineup(Q, board["roster"])
        if o:
            out["pool"]["hindsight"] = round(sum(Q[i]["_act"] for i in o), 1)
            out["hindsight_lineup"] = [P[i]["name"] for i in o]
    except Exception as exc:                                   # noqa: BLE001
        log.warning("hindsight optimal failed: %s", exc)
    # model vs ladder ceilings, for engine/ladder_ceiling's weight
    cr = [[float(p["ceil_model"]), float(p["ceil_props"]), p["_act"]] for p in played
          if p.get("ceil_model") is not None and p.get("ceil_props") is not None]
    if cr:
        out["ceil_rows"] = cr
    try:
        import role_audit as RA
        out["role_misses"] = RA.audit(sport, board)
    except Exception as exc:                                   # noqa: BLE001
        log.warning("role audit failed: %s", exc)
    miss = sorted(played, key=lambda p: p["_act"] - float(p.get("proj") or 0))
    out["biggest_unders"] = [(p["name"], round(float(p["proj"]), 1), p["_act"]) for p in miss[:5]]
    out["biggest_overs"] = [(p["name"], round(float(p["proj"]), 1), p["_act"]) for p in miss[-5:][::-1]]
    return out


def summarise(sport: str) -> dict:
    nights = []
    for f in sorted((OUT / sport).glob("20*.json")):
        try:
            nights.append(json.loads(f.read_text()))
        except Exception:                                      # noqa: BLE001
            continue
    pr = [n["props"] for n in nights if n.get("props")]
    sxy, sxx = sum(p["sxy"] for p in pr), sum(p["sxx"] for p in pr)
    s = {"sport": sport, "nights": len(nights), "props_nights": len(pr),
         "props_players": sum(p["n"] for p in pr),
         "props_weight": round(sxy / sxx, 3) if sxx > 0 else None,
         "mae_model": _avg(pr, "mae_model"), "mae_props": _avg(pr, "mae_props"),
         "mae_final": _avg(pr, "mae_final"),
         "pool_avg": _avg([n["pool"] for n in nights if n.get("pool")], "avg"),
         "card": card(nights),
         "updated": datetime.now(timezone.utc).isoformat(timespec="minutes")}
    s["ceiling"] = tune_ceiling(sport, [r for n in nights for r in n.get("ceil_rows", [])])
    (OUT / sport / "summary.json").write_text(json.dumps(s, indent=1))
    return s


CEIL_LEVEL = {"nhl": 0.97, "nba": 0.90}     # what each board's `ceil` is
CEIL_MIN_ROWS = 300


def tune_ceiling(sport: str, rows: list) -> dict | None:
    """The share of the books' ladder ceiling (vs the model's) whose ceilings
    are beaten at the rate they should be, written to data/ceiling_weight.json
    once there are enough graded players."""
    if not rows or sport not in CEIL_LEVEL:
        return None
    a = np.array(rows, float)
    want = 1 - CEIL_LEVEL[sport]
    rate = lambda w: float((a[:, 2] > (1 - w) * a[:, 0] + w * a[:, 1]).mean())
    grid = [round(x, 1) for x in np.arange(0, 1.01, 0.1)]
    best = min(grid, key=lambda w: abs(rate(w) - want))
    out = {"n": len(a), "target": want, "model_rate": round(rate(0.0), 4),
           "props_rate": round(rate(1.0), 4), "best_w": best}
    if len(a) >= CEIL_MIN_ROWS:
        from engine import ladder_ceiling as LC
        try:
            cfg = json.loads(LC.PATH.read_text())
        except Exception:                                      # noqa: BLE001
            cfg = {}
        cfg.setdefault(sport, {})["w"] = best
        cfg[sport]["n"] = len(a)
        LC.PATH.write_text(json.dumps(cfg, indent=1))
        out["applied"] = True
    return out


def card(nights: list, last: int = 7) -> dict | None:
    """The page's report card: the last `last` graded nights, weighted by
    players. Ours vs season averages, how the chalk did, late scratches."""
    ns = [n for n in sorted(nights, key=lambda n: n["date"]) if n.get("mae_ours") is not None][-last:]
    if not ns:
        return None
    w = np.array([n["n_card"] for n in ns], float)
    ours = float(np.average([n["mae_ours"] for n in ns], weights=w))
    base = float(np.average([n["mae_season_avg"] for n in ns], weights=w))
    ch = [n["chalk"] for n in ns if n.get("chalk")]
    return {"nights": len(ns), "from": ns[0]["date"], "to": ns[-1]["date"],
            "players": int(w.sum()), "mae_ours": round(ours, 2), "mae_season_avg": round(base, 2),
            "better_pct": round(100 * (base - ours) / base, 1) if base else None,
            "chalk_n": sum(c["n"] for c in ch),
            "chalk_bias": (round(float(np.average([c["bias"] for c in ch], weights=[c["n"] for c in ch])), 2)
                           if ch else None),
            "late_scratches": sum(len(n.get("late_scratches") or []) for n in ns),
            "worst": [x for n in ns[-1:] for x in (n.get("biggest_overs") or [])[:3]]}


def _avg(rows, k):
    v = [r[k] for r in rows if r.get(k) is not None]
    return round(float(np.mean(v)), 3) if v else None


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--date")
    ap.add_argument("--sport", choices=("nba", "nhl"))
    a = ap.parse_args(argv)
    day = a.date or (datetime.now(ET).date() - timedelta(days=1)).isoformat()
    for sport in ([a.sport] if a.sport else ["nba", "nhl"]):
        try:
            g = grade(sport, day)
        except Exception as exc:                               # noqa: BLE001
            log.exception("%s %s: grading failed (%s)", sport, day, exc)
            continue
        if not g:
            continue
        (OUT / sport).mkdir(parents=True, exist_ok=True)
        (OUT / sport / f"{day}.json").write_text(json.dumps(g, indent=1))
        s = summarise(sport)
        pr = g.get("props") or {}
        print(f"### {sport.upper()} {day} - {g['slate']}")
        print(f"- pool avg {g['pool']['avg']}, best {g['pool']['best']}, "
              f"hindsight {g['pool'].get('hindsight')}; top-5 cash {g['pool'].get('top5_cash')}, "
              f"top-5 top-1% {g['pool'].get('top5_top1')}")
        if pr:
            print(f"- props: {pr['n']} players, MAE model {pr['mae_model']} / props "
                  f"{pr['mae_props']} / final {pr['mae_final']}, weight tonight {pr['weight']}")
        if g.get("minutes"):
            print(f"- minutes MAE {g['minutes']['mae']} (bias {g['minutes']['bias']:+})")
        if "role_misses" in g:
            import role_audit as RA
            rs = RA.update_running(OUT / f"role_audit_{sport}.json", day, g["role_misses"])
            print("\n".join(RA.report(sport, day, g["role_misses"], rs)))
        print(f"- running: {s['props_nights']} nights, props weight {s['props_weight']} "
              f"over {s['props_players']} players")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
