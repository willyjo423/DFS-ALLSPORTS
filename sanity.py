"""Pre-lock sanity checks, run on every board just before it is written.

Each of the last few bad nights had a warning sign that was visible on the
board and that nobody was looking for:

* 2026-11-18/20, NBA: Chaney Johnson carried Cameron Johnson's props (19.4
  against a model of about 8), was 32% owned in our own estimate and sat in 6
  of the top 13 lineups. He did not play. Props more than double the model
  is rare, and when it happens it is either a real role change or bad data.
* 2026-11-20, NBA: Ajay Mitchell was in 95 of 120 lineups and scored 17
  against 37.6. One player in most of the pool means one bust sinks it.
* 2026-11-20, CFB: Air Force (-22.5) were 63% Medders; starters sat in a 52-3.

The checks do not change any projection. They put a warning box above the
lineups and a CHECK tag on the player, so the five minutes before lock go to
the two or three names that actually need a look.
"""
from __future__ import annotations

import math

GAP_RATIO = 2.0          # props vs model, either direction
POOL_SHARE = 0.70        # share of the lineup pool one player is in
CHALK_OWN = 0.25
NBA_MIN_MINUTES = 20.0
CFB_BLOWOUT = 0.08
TOP_N = 13               # the lineups anyone actually plays
CHEAP_SHARE = 0.09       # salary at or under 9% of the cap ($4,500 of $50K) is "cheap"
CHEAP_OWN = 0.40         # projected ownership a cheap player almost never really gets
OWN_CEILING = 0.90       # any player this high is the ownership model maxing out


def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _is_chalk(p) -> bool:
    own = _num(p.get("own")) or 0.0
    return bool(p.get("chalk")) or own >= CHALK_OWN


def check(payload: dict, today: str | None = None) -> list[dict]:
    sport = payload.get("sport", "")
    players = payload.get("players") or []
    lineups = payload.get("lineups") or []
    out: list[dict] = []

    counts = [0] * len(players)
    top = [0] * len(players)
    for i, lu in enumerate(lineups):
        for j in lu.get("p", []):
            if 0 <= j < len(players):
                counts[j] += 1
                if i < TOP_N:
                    top[j] += 1

    def add(j, kind, msg):
        out.append({"i": j, "name": players[j]["name"], "kind": kind,
                    "msg": msg, "top": top[j]})

    cap = _num((payload.get("roster") or {}).get("salary_cap")) or 50_000
    n_teams = len({p.get("team") for p in players if p.get("team")})
    for j, p in enumerate(players):
        used = counts[j] > 0
        # 2026-12-14, NBA 8pm: Cormac Ryan, $3,000 two-way player, projected
        # 23.7 minutes off last April's tank games and 95% owned (0.28% real),
        # in 80 of 337 lineups. Real fields almost never put 40% on a cheap
        # player; when the model does, the projection behind it is the suspect.
        # Short slates (under 3 games) and defenses concentrate for real.
        own, sal = _num(p.get("own")) or 0.0, _num(p.get("salary")) or 0.0
        if p.get("status") != "out":
            if (sal and sal <= CHEAP_SHARE * cap and own >= CHEAP_OWN and n_teams >= 6
                    and p.get("pos") not in ("DST", "G")):
                add(j, "own", f"projected {100 * own:.0f}% owned at ${sal:,.0f} — real fields almost never "
                    "do this; his projection is probably wrong. Check his role before playing him")
            elif own >= OWN_CEILING and n_teams >= 6:
                add(j, "own", f"projected {100 * own:.0f}% owned — the ownership estimate is at its ceiling; "
                    "real ownership will be lower, so don't read leverage off this number")
        model, props = _num(p.get("model")), _num(p.get("props"))
        # A tiny props number is the loudest warning there is (the books
        # price him as barely playing), so it must not be filtered out:
        # J.K. Dobbins, 2026-11-23, props 0.7 vs model 7.5, in 15 lineups, no flag.
        if model is not None and props is not None and max(model, props) > 3:
            r = max(props, 0.1) / max(model, 0.1)
            if (r >= GAP_RATIO or r <= 1 / GAP_RATIO) and (used or _is_chalk(p)):
                add(j, "gap", f"props {props:.1f} vs model {model:.1f} "
                    f"({r:.1f}x) — confirm he is playing and it is the right player")

        if lineups and counts[j] / len(lineups) > POOL_SHARE:
            add(j, "pool", f"in {counts[j]} of {len(lineups)} lineups — "
                "one bust sinks most of the pool; cap his exposure")

        if not _is_chalk(p) and not used:
            continue
        if p.get("status") not in (None, "clear") and used:
            add(j, "status", f"status {p.get('status')} but in lineups")
        if sport == "nba":
            mins = _num(p.get("min"))
            if mins is not None and mins < NBA_MIN_MINUTES and _is_chalk(p):
                add(j, "role", f"chalk on {mins:.0f} projected minutes — "
                    "check he is in the rotation tonight")
        elif sport == "nhl":
            if p.get("pos") == "G" and top[j] and str(p.get("gst") or "").lower() not in ("confirmed", "backup"):
                add(j, "goalie", "starter not confirmed — check before lock")
        elif sport == "cfb":
            blow = _num(p.get("blow"))
            if blow and blow >= CFB_BLOWOUT and _is_chalk(p):
                add(j, "blowout", f"big favourite (spread {p.get('spr')}): "
                    f"projection cut {100 * blow:.0f}% for sitting in a blowout")

    # Priced like a regular, but no stat history matched: almost always a
    # name the two feeds spell differently, and he is then projected off his
    # DraftKings average (or not at all). 2026-12-14/15 PJ Washington (DAL,
    # $5,500: DK "PJ", stats "P.J."), 2026-12-15 J.K. Dobbins (JAX, $4,600).
    def no_history(p):
        if sport == "nfl":
            return "no NFL history" in str(p.get("news") or "")
        if sport == "nba":
            return "min" in p and p.get("min") is None
        if sport == "nhl":
            return p.get("pos") != "G" and "gp30" in p and p.get("gp30") is None
        if sport == "cfb":
            return "gp" in p and not p.get("gp")
        return False
    floor = {"nba": 4500, "nfl": 4500, "nhl": 4000, "cfb": 6000}.get(sport)
    # Only when the history fields are filled for most of the board: an
    # empty column board-wide is a feed problem (the feed checks say so),
    # not one misspelled name.
    live = [p for p in players if p.get("status") != "out" and p.get("pos") not in ("DST", "G")]
    if floor and live and sum(map(no_history, live)) <= 0.2 * len(live):
        for j, p in enumerate(players):
            if (p.get("status") != "out" and p.get("pos") != "DST"
                    and (_num(p.get("salary")) or 0) >= floor and no_history(p)):
                add(j, "nohist", f"${_num(p.get('salary')):,.0f} but no stat history matched his name - "
                    "probably spelled differently in the stats feed, so his projection is only "
                    "DraftKings' average. Check him before playing or fading")

    # Starter out, fill-in under-projected (NFL/CFB). 2026-12-26: Chase Brown
    # (13.3 DK avg) was out and Samaje Perine, next up, was projected 9.2
    # with ~28% projected ownership; he scored 34.6. When a regular at a
    # position is ruled out, the healthy man at that position the field is
    # on most is his likely replacement; if we project him under 80% of
    # what the regular usually scores, say so on the board.
    if sport in ("nfl", "cfb"):
        # One man takes over a back's or a quarterback's role; receivers'
        # targets spread. Only where the field sees it too (12%+ projected
        # owned), so season-long absences and committee backs stay quiet.
        reg_min = {"QB": 14.0, "RB": 9.0}
        for (team, pos) in {(p.get("team"), p.get("pos")) for p in players if p.get("pos") in reg_min}:
            mates = [(j, p) for j, p in enumerate(players) if p.get("team") == team and p.get("pos") == pos]
            gone = [p for _, p in mates if p.get("status") == "out"
                    and (_num(p.get("dkppg")) or _num(p.get("avg")) or 0) >= reg_min[pos]]
            if not gone:
                continue
            g = max(gone, key=lambda p: _num(p.get("dkppg")) or _num(p.get("avg")) or 0)
            usual = _num(g.get("dkppg")) or _num(g.get("avg")) or 0
            live = [(j, p) for j, p in mates if p.get("status") != "out"]
            if not live:
                continue
            j, r = max(live, key=lambda x: (_num(x[1].get("own")) or 0, _num(x[1].get("salary")) or 0))
            proj = _num(r.get("proj")) or 0
            if proj < 0.8 * usual and (_num(r.get("own")) or 0) >= 0.12:
                add(j, "fillin", f"{g['name']} ({usual:.1f} DK avg) is out and {r['name']} looks next up, "
                    f"but is projected only {proj:.1f} ({100 * (_num(r.get('own')) or 0):.0f}% projected owned) - "
                    "check who takes the role before lock")

    # one row per player, the most important reason first
    order = {"own": 0, "fillin": 0, "nohist": 0, "gap": 1, "status": 2, "role": 3, "goalie": 4, "pool": 5, "blowout": 6}
    out.sort(key=lambda c: (order.get(c["kind"], 9), -c["top"]))
    return out


# ------------------------------------------------------------- legality
# 2026-11-22 had three bad lineups reach the page: Jordan Hudson (no role,
# NFL), and an NBA lineup holding Tre Jones twice after a line-level git merge
# spliced two pools. These checks run on every board before it is written:
# an illegal lineup, or one holding a player who cannot score, never publishes.
FLEX_SLOTS = {"UTIL", "FLEX", "SFLEX"}   # NBA G/F checked by eligibility instead


def _legal(L: dict, players: list, roster: dict) -> str | None:
    slots = list(roster.get("slots") or [])
    p = L.get("p")
    if not isinstance(p, list) or (slots and len(p) != len(slots)):
        return "wrong size"
    if len(set(p)) != len(p):
        return "player twice"
    if any(not isinstance(i, int) or i < 0 or i >= len(players) for i in p):
        return "unknown player"
    if len({players[i]["name"] for i in p}) != len(p):
        return "player twice"
    cap = roster.get("salary_cap")
    if cap and sum(int(players[i].get("salary") or 0) for i in p) > cap:
        return "over the cap"
    for i in p:
        q = players[i]
        if str(q.get("status") or "clear") == "out" or float(q.get("pp") if q.get("pp") is not None else 1) <= 0:
            return f"{q['name']} is out"
    s = L.get("s")
    if s and len(s) == len(p) and any(players[i].get("elig") for i in p):
        if any(players[i].get("elig") and sl not in players[i]["elig"] for i, sl in zip(p, s)):
            return "player in a slot he cannot fill"
    elif slots and not any(players[i].get("elig") for i in p):
        # position counts: every fixed slot filled, extras only where a flex allows
        need = {}
        for sl in slots:
            if sl not in FLEX_SLOTS:
                need[sl] = need.get(sl, 0) + 1
        have = {}
        for i in p:
            have[str(players[i].get("pos"))] = have.get(str(players[i].get("pos")), 0) + 1
        flex_pos = set(roster.get("flex_positions") or [])
        n_flex = sum(1 for sl in slots if sl in FLEX_SLOTS)
        extra = 0
        for pos, c in have.items():
            r = need.get(pos, 0)
            if c < r:
                return f"too few {pos}"
            if c > r:
                if pos not in flex_pos:
                    return f"too many {pos}"
                extra += c - r
        if any(have.get(pos, 0) < r for pos, r in need.items()):
            return "a slot left empty"
        if extra != n_flex:
            return "flex slots do not add up"
        for pos, m in (roster.get("max_position") or {}).items():
            if have.get(pos, 0) > m:
                return f"too many {pos}"
    return None


def enforce(payload: dict, log=None) -> dict:
    players = payload.get("players") or []
    roster = payload.get("roster") or {}
    keep, why = [], {}
    for L in payload.get("lineups") or []:
        r = _legal(L, players, roster) if isinstance(L, dict) else "not a lineup"
        if r:
            why[r] = why.get(r, 0) + 1
        else:
            keep.append(L)
    if why:
        payload["lineups"] = keep
        if log is not None:
            log.warning("lineup check dropped %d lineups from %s: %s", sum(why.values()),
                        payload.get("label", ""), why)
    # ownership estimates pinned at the cap: the estimate ran out of room
    own = [float(p.get("own") or 0) for p in players]
    top = max(own) if own else 0
    pinned = [p["name"] for p, o in zip(players, own) if top >= 0.5 and abs(o - top) < 1e-6]
    payload["integrity"] = {"dropped": sum(why.values()), "reasons": why,
                            "own_pinned": pinned if len(pinned) >= 3 else []}
    return payload


UNLIKELY_PP = 0.5        # under this chance to play is "probably not playing"
UNLIKELY_SHARE = 0.10    # most of the pool such lineups may take
TOP_CLEAR = 13           # and never inside the lineups anyone actually plays


def cap_unlikely(payload: dict, log=None) -> dict:
    """Lineups built on a player who probably will not play.

    The audit found a 25%-to-play skater (Hagel, 2026-11-17) in 115 of 258
    lineups: his conditional upside kept winning simulations he would not be
    in. Now: such lineups are marked `unl`, at most 10% of the pool keeps
    them (the best by top-1%), and the page and the settings optimiser sort
    them after every other lineup, so none reaches the first 13 picked.
    A confirmation flips his chance to play and the late-news rebuild
    brings him back in full."""
    P = payload.get("players") or []
    L = payload.get("lineups") or []
    if not L:
        return payload
    bad = {j for j, p in enumerate(P)
           if (_num(p.get("pp")) if p.get("pp") is not None else 1.0) < UNLIKELY_PP
           and str(p.get("status") or "clear").lower() != "out"}
    if not bad:
        return payload
    risky = [x for x in L if any(i in bad for i in x.get("p", []))]
    if not risky:
        return payload
    keep_n = int(UNLIKELY_SHARE * len(L))
    risky.sort(key=lambda x: -(_num(x.get("top1")) or 0))
    kept = set(map(id, risky[:keep_n]))
    out = []
    for x in L:
        if any(i in bad for i in x.get("p", [])):
            if id(x) not in kept:
                continue
            x["unl"] = True
        out.append(x)
    payload["lineups"] = out
    if log is not None:
        log.warning("unlikely players (%s): %d lineups used them, kept %d of %d",
                    ", ".join(P[j]["name"] for j in sorted(bad))[:200],
                    len(risky), min(keep_n, len(risky)), len(L))
    return payload


# How long before lock each feed should be posted. Earlier than this an empty
# feed is normal (props for Sunday's NFL slate go up through the week).
# Sports whose boards blend player props, and how close to lock the props
# feed must be answering. NFL has no props blend yet, so no props check.
PROPS_WINDOW_H = {"nba": 6, "nhl": 6, "cfb": 24}


def feeds(payload: dict, now=None) -> list[dict]:
    """Did each outside feed actually land on this board? Judged from the
    board itself, so it catches every way a feed can fail - an error, an
    empty answer, a changed page - not just the ones someone logged.
    [{"feed", "msg"}] for each feed that looks broken; empty when healthy."""
    from datetime import datetime, timezone
    sport = payload.get("sport", "")
    P = payload.get("players") or []
    now = now or datetime.now(timezone.utc)
    try:
        hrs = (datetime.fromisoformat(str(payload.get("locks"))) - now).total_seconds() / 3600
    except (TypeError, ValueError):
        hrs = None
    bad = []
    if hrs is None or hrs < -0.5:
        return bad                      # unknown lock, or already locked
    skill = [p for p in P if p.get("pos") not in ("DST", "K", "G")
             and str(p.get("status") or "clear").lower() != "out"]
    key = sorted(skill, key=lambda p: -(_num(p.get("proj")) or 0))[:40]
    if key and sport in PROPS_WINDOW_H and hrs <= PROPS_WINDOW_H[sport]:
        have = sum(p.get("props") is not None for p in key)
        if have < 0.25 * len(key):
            bad.append({"feed": "props", "msg": f"player props on only {have} of the top {len(key)} "
                        "players - the FanDuel/Bovada feed may have failed; projections are model-only"})
    if sport == "nhl":
        sk = [p for p in skill if (_num(p.get("toi")) or 0) >= 12]
        if sk and sum(bool(p.get("line")) for p in sk) < 0.5 * len(sk):
            bad.append({"feed": "lines", "msg": "forward lines and power-play units missing for most "
                        "skaters - stacks are built without them"})
        g = [p for p in P if p.get("pos") == "G"]
        if g and hrs <= 3 and not any((_num(p.get("pp")) or 0) >= 0.85 for p in g):
            bad.append({"feed": "goalies", "msg": "no starting goalie confirmed or likely for any "
                        "team - the Daily Faceoff feed may have failed"})
    if sport == "nba" and hrs <= 3 and P:
        if not any("starting" in str(p.get("news") or "") for p in P):
            bad.append({"feed": "lineups", "msg": "no NBA starting lineups on the board - the NBA "
                        "lineups feed may have failed; starters and minutes are last game's"})
    return bad


def mark_stale(sport: str, dg, why: str, log=None) -> None:
    """A rebuild that failed leaves the previous board on the page with no
    sign it is old (NFL 2026-11-22: morning boards stayed up through kickoff
    with players ruled out since). Put a red banner on it saying how old."""
    import json
    from pathlib import Path
    f = Path(__file__).resolve().parent / "docs" / "data" / f"{sport}_dk_classic_{dg}.json"
    if not f.exists():
        return
    try:
        b = json.loads(f.read_text())
        age = str(b.get("generated_at") or b.get("generated") or "")[:16].replace("T", " ")
        b["feeds"] = [x for x in (b.get("feeds") or []) if x.get("feed") != "rebuild"] + [{
            "feed": "rebuild",
            "msg": f"the latest rebuild failed ({why[:120]}) - this board is from {age or 'an earlier run'} "
                   "and does NOT include injury, lineup or goalie news since; check every player"}]
        f.write_text(json.dumps(b, separators=(",", ":")))
        if log is not None:
            log.error("%s %s: rebuild failed, older board marked stale", sport, dg)
    except Exception as exc:                                   # noqa: BLE001
        if log is not None:
            log.warning("could not mark %s %s stale: %s", sport, dg, exc)


def attach(payload: dict, today: str | None = None, log=None) -> dict:
    enforce(payload, log)
    cap_unlikely(payload, log)
    checks = check(payload, today)
    pin = (payload.get("integrity") or {}).get("own_pinned") or []
    if pin:
        idx = {p["name"]: j for j, p in enumerate(payload.get("players") or [])}
        j = idx[pin[0]]
        checks.append({"i": j, "name": ", ".join(pin), "kind": "own",
                       "msg": f"ownership estimate hit its {100 * float(payload['players'][j].get('own') or 0):.0f}% ceiling for "
                              f"{len(pin)} players — their real ownership is likely different; don't lean on these numbers",
                       "top": 0})
    payload["checks"] = checks
    try:
        payload["feeds"] = feeds(payload)
    except Exception as exc:                                   # noqa: BLE001
        payload["feeds"] = []
        if log is not None:
            log.warning("feed health check failed: %s", exc)
    if log is not None and payload["feeds"]:
        log.error("FEED DOWN for %s: %s", payload.get("label", ""),
                  " | ".join(f["msg"] for f in payload["feeds"]))
    tags: dict[int, list[str]] = {}
    for c in checks:
        tags.setdefault(c["i"], []).append(c["msg"])
    for j, msgs in tags.items():
        payload["players"][j]["chk"] = "; ".join(msgs)
    if log is not None and checks:
        log.warning("pre-lock checks for %s: %s", payload.get("label", ""),
                    " | ".join(f"{c['name']}: {c['msg']}" for c in checks))
    return payload
