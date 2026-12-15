"""Last look before lock, inside a lock-time publish run.

The lock run (lock_dispatch.py, ~45-105 minutes out) builds on the news it
sees then. Most scratches and starting lineups land in the last half hour:
on the NBA lock boards of 2026-11-18..12-13, 38 players we projected for 15+
minutes played 0 (Scottie Barnes, Cade Cunningham, Giannis, Zion), 28 of
them on boards built within 90 minutes of lock.

    python late_pass.py snap nba /tmp/news0.json        # before the build
    python late_pass.py wait nba /tmp/news0.json 105    # after publishing
    python late_pass.py wait nhl /tmp/news0.json 105 158146   # one draft group

`wait` sleeps until LEAD minutes before the earliest lock of this sport's
slates locking within the window, re-reads the same news sources and, if
anything moved (a status to/from out or doubtful, a lineup posted or
confirmed, a new starter, a new inactive; NHL goalies and lines), writes
rebuild=true and soon=<minutes to that lock + 5> to $GITHUB_OUTPUT. If a
source could not be read either time, it rebuilds anyway: no news feed is
no reason to trust the older build.
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone

import news_watch as W

LEAD = 18          # minutes before lock the last look happens
MAX_WAIT = 85      # never hold the runner longer than this


def sources(sport: str):
    return [(s, d) for sp, s, d, _ in W.Watcher.SOURCES if sp == sport]


def snapshot(sport: str) -> dict:
    out = {}
    for snap, _ in sources(sport):
        try:
            v = getattr(W, snap)()
            out[snap] = json.loads(json.dumps(v))   # tuples -> lists, as stored
        except Exception as exc:                   # noqa: BLE001
            print(f"{snap}: unreadable ({str(exc)[:80]})")
            out[snap] = None
    return out


def _tup(v):
    if isinstance(v, list):
        return tuple(_tup(x) for x in v)
    if isinstance(v, dict):
        return {k: _tup(x) for k, x in v.items()}
    return v


def changes(sport: str, old: dict, new: dict) -> list[str]:
    moved = []
    for snap, diff in sources(sport):
        a, b = old.get(snap), new.get(snap)
        if a is None or b is None:
            moved.append(f"{snap} unreadable - rebuilding to be safe")
            continue
        moved += getattr(W, diff)(_tup(a), _tup(b))
    return moved


def next_lock(sport: str, window: float, now: datetime, dg: str = "") -> datetime | None:
    try:
        man = json.load(open("docs/data/manifest.json"))
    except Exception:                               # noqa: BLE001
        return None
    locks = []
    for s in man.get("slates") or []:
        if s.get("sport") != sport or not s.get("locks"):
            continue
        if dg and not str(s.get("file", "")).endswith(f"_{dg}.json"):
            continue
        t = datetime.fromisoformat(s["locks"].replace("Z", "+00:00"))
        m = (t - now).total_seconds() / 60
        if LEAD + 3 <= m <= window:
            locks.append(t)
    return min(locks) if locks else None


def out(**kv):
    path = os.environ.get("GITHUB_OUTPUT")
    lines = "".join(f"{k}={v}\n" for k, v in kv.items())
    if path:
        with open(path, "a") as f:
            f.write(lines)
    print(lines, end="")


def main(argv):
    cmd, sport, path = argv[1], argv[2], argv[3]
    if cmd == "snap":
        json.dump(snapshot(sport), open(path, "w"))
        return 0
    window = float(argv[4]) if len(argv) > 4 else 105
    dg = argv[5] if len(argv) > 5 else ""
    now = datetime.now(timezone.utc)
    lock = next_lock(sport, window, now, dg)
    if lock is None:
        print("no slate locking in the window - no late pass")
        out(rebuild="false")
        return 0
    wait = (lock - now).total_seconds() / 60 - LEAD
    if wait > MAX_WAIT:
        print(f"lock {lock:%H:%M}Z is {wait:.0f} min past the last look - too far, skipping")
        out(rebuild="false")
        return 0
    print(f"waiting {max(wait, 0):.0f} min for the last look before the {lock:%H:%M}Z lock")
    time.sleep(max(wait, 0) * 60)
    try:
        old = json.load(open(path))
    except Exception:                               # noqa: BLE001
        old = {}
    new = snapshot(sport)
    moved = changes(sport, old, new)
    left = (lock - datetime.now(timezone.utc)).total_seconds() / 60
    if moved:
        print("news since the build:\n  " + "\n  ".join(moved[:40]))
        out(rebuild="true", soon=int(left + 5))
    else:
        print("no news since the build - keeping it")
        out(rebuild="false")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
