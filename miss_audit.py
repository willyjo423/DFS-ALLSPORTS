"""Morning review: what last night's boards got badly wrong, every sport.

Each mistake that cost a slate had a shape that is easy to look for once the
box scores are in, and none of them was being looked for:

* status   - marked OUT, played and scored. 2026-12-07 Stephen Curry (57.5)
             out because Seth Curry was; 2026-12-18 Donovan Mitchell (36.75)
             out because Davion Mitchell was.
* nomatch  - priced and projected to play, but no box-score line matched his
             name. 2026-12-26 Alexandre Sarr ("Alex Sarr" in the box score)
             graded 0 after scoring 55.5; every backtest that night was wrong.
* boom     - one of the night's top scores, and in few of our lineups.
             2026-12-26 Samaje Perine (34.6, starter out, projected 9.2);
             2026-12-25 Pat Bryant (31.1). Each comes with the likely reason:
             a teammate out, projected under his own average, or simply a big
             game the projection had no way to see.

Writes docs/data/grades/misses/<sport>/<day>.json and the newest of each sport
to docs/data/grades/misses/latest.json, which the page shows; prints markdown
for the workflow summary. Nothing here changes a projection.

    python miss_audit.py                 # yesterday (Eastern), every sport
    python miss_audit.py --date 2026-12-26 --sport nfl
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

log = logging.getLogger("miss_audit")
ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "docs" / "data"
OUT = DATA / "grades" / "misses"

# What counts as "played and scored", and as a miss worth a line, per sport.
# A big score is a miss when he is not in the Single entry pick and either in
# under BOOM_SHARE of the pool, or one of the night's top 3 (Perine 12-26: top
# scorer, in 39% of the pool, not in the pick).
PLAYED = {"nba": 15.0, "nhl": 8.0, "nfl": 8.0}     # out but scored at least this
EXPECT = {"nba": 18.0, "nhl": 9.0, "nfl": 9.0}     # projected this much: should have a box line
BOOM_GAP = {"nba": 15.0, "nhl": 14.0, "nfl": 12.0}  # beat his projection by this much
BOOM_TOP = {"nba": 10, "nhl": 5, "nfl": 10}         # and among the night's top-N scores
# (NHL 5: at 10 it listed ~14 a night over 82 nights, nearly all one-goal variance)
BOOM_SHARE = 0.15                                   # and in under this share of the pool


# ------------------------------------------------------------------ boards
def boards(sport: str, day: str) -> list[dict]:
    """Every classic board that locked on `day` (Eastern), as last written."""
    seen: dict[str, Path] = {}
    d0 = date.fromisoformat(day)
    for folder in (d0, d0 + timedelta(days=1)):
        for f in (DATA / "archive" / folder.isoformat()).glob(f"{sport}_dk_classic_*.json"):
            seen[f.name] = f
    for f in DATA.glob(f"{sport}_dk_classic_*.json"):
        seen.setdefault(f.name, f)
    out = []
    for f in seen.values():
        try:
            b = json.loads(f.read_text())
            on = datetime.fromisoformat(b["locks"]).astimezone(ET).date().isoformat()
        except Exception:                                      # noqa: BLE001
            continue
        if on == day and b.get("players"):
            b.setdefault("sport", sport)
            out.append(b)
    return sorted(out, key=lambda b: -len(b["players"]))


# ----------------------------------------------------------------- actuals
_norm = lambda s: re.sub(r"[^a-z]", "", re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", str(s).lower()))  # noqa: E731
ESPN_NFL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/"
ESPN_TEAM = {"WSH": "WAS", "LAR": "LA", "JAC": "JAX"}


def _pa(p):
    return 10 if p == 0 else 7 if p <= 6 else 4 if p <= 13 else 1 if p <= 20 else 0 if p <= 27 else -1 if p <= 34 else -4


def nfl_actuals(day: str) -> dict:
    """{"TEAM|name": DK points} from ESPN box scores, plus "TEAM|DST"."""
    import requests
    get = lambda u, **kw: requests.get(u, params=kw, timeout=30).json()  # noqa: E731
    sb = get(ESPN_NFL + "scoreboard", dates=day.replace("-", ""))
    out: dict = {}
    for e in sb.get("events", []):
        if not e["status"]["type"].get("completed"):
            continue
        j = get(ESPN_NFL + "summary", event=e["id"])
        comps = j["header"]["competitions"][0]["competitors"]
        score = {ESPN_TEAM.get(c["team"]["abbreviation"], c["team"]["abbreviation"]): int(c.get("score") or 0)
                 for c in comps}
        dst = {t: 0.0 for t in score}
        for t in j["boxscore"].get("players", []):
            ab = ESPN_TEAM.get(t["team"]["abbreviation"], t["team"]["abbreviation"])
            for cat in t["statistics"]:
                keys, nm = cat["keys"], cat["name"]
                for a in cat["athletes"]:
                    st = dict(zip(keys, a["stats"]))

                    def f(k):
                        v = str(st.get(k, "0")).split("/")[0]
                        try:
                            return float(v)
                        except ValueError:
                            return 0.0
                    k = f"{ab}|{_norm(a['athlete']['displayName'])}"
                    v = out.get(k, 0.0)
                    if nm == "passing":
                        y = f("passingYards"); v += .04 * y + 4 * f("passingTouchdowns") - f("interceptions") + 3 * (y >= 300)
                    elif nm == "rushing":
                        y = f("rushingYards"); v += .1 * y + 6 * f("rushingTouchdowns") + 3 * (y >= 100)
                    elif nm == "receiving":
                        y = f("receivingYards"); v += f("receptions") + .1 * y + 6 * f("receivingTouchdowns") + 3 * (y >= 100)
                    elif nm == "fumbles":
                        v -= f("fumblesLost")
                    elif nm in ("kickReturns", "puntReturns"):
                        v += 6 * f(nm[:-1] + "Touchdowns")
                    elif nm == "defensive":
                        dst[ab] += f("sacks") + 6 * f("defensiveTouchdowns")
                    elif nm == "interceptions":
                        dst[ab] += 2 * f("interceptions") + 6 * f("interceptionTouchdowns")
                    out[k] = v
        for ab in score:
            opp = [x for x in score if x != ab][0]
            out[f"{ab}|DST"] = dst[ab] + _pa(score[opp])
    return out


def actuals(sport: str, day: str) -> dict:
    if sport == "nfl":
        path = ROOT / "data" / "actuals" / "nfl" / f"{day}.json"
        if path.exists():
            return json.loads(path.read_text())
        act = nfl_actuals(day)
        if act and day < datetime.now(ET).date().isoformat():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(act))
        return act
    import backtest as B
    return B.actuals(sport, day)


def score_of(sport: str, p: dict, act: dict):
    """(points, played) for one board player, or None when no line matched."""
    if sport == "nfl":
        k = f"{p['team']}|DST" if p.get("pos") == "DST" else f"{p['team']}|{_norm(p['name'])}"
        if k in act:
            return float(act[k]), True
        return None
    import grade_nightly as G
    hit = G.match(sport, p, act)
    if hit is None:
        return None
    pts = float(hit.get("dk") or 0)
    played = (hit.get("min") or 0) > 0 if sport == "nba" else (hit.get("toi") or 0) > 0 or bool(hit.get("started")) or pts != 0
    return pts, played


def teams_played(sport: str, act: dict) -> set:
    if sport == "nfl":
        return {k.split("|")[0] for k in act}
    return {str(v.get("team", "")).upper() for v in act.values() if isinstance(v, dict)}


# ------------------------------------------------------------------- audit
def se_pick(sport: str, b: dict) -> list[int]:
    """The Single entry lineup the page builds by default: highest projection
    among lineups with no OUT player, meeting the last-game rule (docs/index.html
    lateSet / lateMin: NBA 2, NHL 1, NFL the most up to 3 that keeps the QB)."""
    P, L = b["players"], b.get("lineups") or []
    ok = sorted((lu for lu in L if not any(P[i].get("status") == "out" for i in lu["p"])),
                key=lambda lu: -(lu.get("proj") or 0))
    if not ok:
        return []
    st = [datetime.fromisoformat(p["start"]).timestamp() if p.get("start") else None for p in P]
    have = [x for x in st if x is not None]
    late = None
    if len(set(have)) >= 2:
        last = max(have)
        late = [x is not None and x >= last - 300 for x in st]
    if not late:
        return ok[0]["p"]
    nl = lambda lu: sum(late[i] for i in lu["p"])          # noqa: E731
    if sport == "nfl":
        qb = lambda lu: next((i for i in lu["p"] if P[i].get("pos") == "QB"), None)  # noqa: E731
        k = 0 if qb(ok[0]) is not None else 2        # page: no QB -> 2
        for kk in ((3, 2, 1) if qb(ok[0]) is not None else ()):
            top = next((lu for lu in ok if nl(lu) >= kk), None)
            if top and qb(top) == qb(ok[0]):
                k = kk
                break
    else:
        k = {"nhl": 1}.get(sport, 2)
    return next((lu for lu in ok if nl(lu) >= k), ok[0])["p"]


def audit_board(sport: str, b: dict, act: dict) -> dict:
    P, L = b["players"], b.get("lineups") or []
    played_teams = teams_played(sport, act)
    canon = (lambda t: t)
    if sport == "nba":
        import nba_fetch as F
        canon = F.canon
    cnt = [0] * len(P)
    for lu in L:
        for i in lu.get("p", []):
            cnt[i] += 1
    top_lu = se_pick(sport, b)
    pts = {}
    findings = []
    for i, p in enumerate(P):
        r = score_of(sport, p, act)
        if r is not None:
            pts[i] = r
    for i, p in enumerate(P):
        out = p.get("status") == "out"
        team_in = str(canon(p.get("team", ""))).upper() in played_teams
        if i in pts:
            a, played = pts[i]
            if out and played and a >= PLAYED[sport]:
                findings.append({"kind": "status", "name": p["name"], "team": p["team"], "actual": round(a, 1),
                                 "note": str(p.get("news") or "")[:80],
                                 "msg": f"marked OUT ({str(p.get('news') or 'no reason')[:60]}) but played and scored {a:.1f}"})
        elif team_in and not out and (p.get("proj") or 0) >= EXPECT[sport]:
            findings.append({"kind": "nomatch", "name": p["name"], "team": p["team"], "proj": round(p["proj"], 1),
                             "msg": f"projected {p['proj']:.1f} but no box-score line matched his name - a name "
                                    "mismatch (grading and history) or a late scratch; check which"})
    scored = sorted(((a, i) for i, (a, _) in pts.items()), reverse=True)
    top = {i for _, i in scored[:BOOM_TOP[sport]]}
    outs = [p for p in P if p.get("status") == "out" and (p.get("dkppg") or p.get("avg") or 0) > 0]
    for a, i in scored[:BOOM_TOP[sport]]:
        p = P[i]
        proj = p.get("proj") or 0
        share = cnt[i] / len(L) if L else 0
        # Missed = not in the Single entry pick and in few of the pool's
        # lineups, or not in the pick at all when he was the night's best.
        if a - proj < BOOM_GAP[sport] or p.get("status") == "out" or i in top_lu:
            continue
        if share >= BOOM_SHARE and a < scored[min(2, len(scored) - 1)][0]:
            continue
        why = []
        mates = [o for o in outs if o["team"] == p["team"] and o["name"] != p["name"]
                 and (o.get("dkppg") or o.get("avg") or 0) >= proj * 0.8
                 and (sport != "nhl" or (o.get("pos") == "G") == (p.get("pos") == "G"))
                 and (sport != "nfl" or o.get("pos") == p.get("pos")
                      or (o.get("pos") in ("WR", "TE") and p.get("pos") in ("WR", "TE")))]
        if mates:
            m = max(mates, key=lambda o: o.get("dkppg") or o.get("avg") or 0)
            same = " at his position" if m.get("pos") == p.get("pos") else ""
            why.append(f"{m['name']}{same} was out ({(m.get('dkppg') or m.get('avg') or 0):.1f} avg) and the "
                       "projection did not move enough")
        avg = p.get("dkppg") or p.get("avg")
        if avg and proj < 0.8 * avg:
            why.append(f"projected under his own {avg:.1f} average")
        if p.get("status") == "out":
            why.append("marked OUT")
        if not why:
            why.append("a big game the projection had no sign of")
        findings.append({"kind": "boom", "name": p["name"], "team": p["team"], "actual": round(a, 1),
                         "proj": round(proj, 1), "own": round(100 * (p.get("own") or 0), 1),
                         "in": cnt[i], "of": len(L),
                         "msg": f"scored {a:.1f} on a {proj:.1f} projection, in {cnt[i]} of {len(L)} lineups"
                                f", not in the Single entry pick - " + "; ".join(why)})
    matched = sum(1 for i, p in enumerate(P) if i in pts)
    return {"label": b.get("label", ""), "draft_group": b.get("draft_group"), "locks": b.get("locks"),
            "matched": matched, "priced": len(P), "findings": findings, "top_ids": sorted(top)}


def audit(sport: str, day: str) -> dict | None:
    bs = boards(sport, day)
    if not bs:
        return None
    act = actuals(sport, day)
    if not act:
        log.warning("%s %s: no box scores yet", sport, day)
        return None
    res = {"sport": sport, "day": day, "boards": []}
    seen = set()
    for b in bs:
        r = audit_board(sport, b, act)
        # The same player on several boards is one finding, on the biggest board.
        r["findings"] = [f for f in r["findings"] if (f["kind"], f["name"]) not in seen]
        seen |= {(f["kind"], f["name"]) for f in r["findings"]}
        res["boards"].append(r)
    res["counts"] = {k: sum(f["kind"] == k for r in res["boards"] for f in r["findings"])
                     for k in ("status", "nomatch", "boom")}
    return res


def markdown(r: dict) -> str:
    c = r["counts"]
    lines = [f"### Misses {r['sport'].upper()} {r['day']}: {c['status']} wrong OUT, "
             f"{c['nomatch']} unmatched names, {c['boom']} big scores we missed"]
    for b in r["boards"]:
        for f in b["findings"]:
            lines.append(f"- [{f['kind']}] **{f['name']}** ({f['team']}, {b['label'][:40]}): {f['msg']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--date")
    ap.add_argument("--sport", choices=("nba", "nhl", "nfl"))
    a = ap.parse_args(argv)
    day = a.date or (datetime.now(ET).date() - timedelta(days=1)).isoformat()
    latest_path = OUT / "latest.json"
    try:
        latest = json.loads(latest_path.read_text())
    except Exception:                                          # noqa: BLE001
        latest = {}
    for sport in ([a.sport] if a.sport else ["nba", "nhl", "nfl"]):
        try:
            r = audit(sport, day)
        except Exception as exc:                               # noqa: BLE001
            log.exception("%s %s: audit failed (%s)", sport, day, exc)
            continue
        if not r:
            continue
        (OUT / sport).mkdir(parents=True, exist_ok=True)
        (OUT / sport / f"{day}.json").write_text(json.dumps(r, indent=1))
        if day >= (latest.get(sport) or {}).get("day", ""):
            latest[sport] = r
        print(markdown(r))
    OUT.mkdir(parents=True, exist_ok=True)
    latest_path.write_text(json.dumps(latest, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
