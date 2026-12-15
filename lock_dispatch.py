"""Start the publish workflows near lock, without GitHub's cron.

GitHub has been starting this repo's scheduled runs 6-15 hours late since
early December, so the builds before lock never happened on time. A Claude
scheduled task runs this script every hour (11:12am-9:12pm ET); a
workflow_dispatch starts within seconds.

Each run:
  * lock builds: every slate in docs/data/manifest.json (read from main)
    that locks 45-105 minutes from now gets its sport's publish workflow
    with soon=<minutes to lock + 10> (and its draft group where the
    workflow takes one), so only that slate is rebuilt with the latest news;
  * full builds: at 11am and 3pm Eastern, nba/nhl publish rebuild every
    slate (this also adds the day's new slates to the page), and nfl on
    NFL days (Sun/Mon/Thu, or whenever an NFL slate is unlocked).

    python lock_dispatch.py              # dispatch
    python lock_dispatch.py --dry-run    # print what it would start
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

REPO = "willyjo423/DFS-ALLSPORTS"
ET = ZoneInfo("America/New_York")
SPORTS = ("nba", "nhl", "nfl", "cfb")       # sports with a <sport>-publish.yml
FULL_HOURS = (11, 15)                        # Eastern hours that also run full builds
NFL_DAYS = (6, 0, 3)                         # Sun, Mon, Thu (Monday = 0)


def gh(*args: str) -> str:
    return subprocess.run(["gh", "api", *args], check=True, capture_output=True, text=True).stdout


def manifest() -> list[dict]:
    raw = gh(f"repos/{REPO}/contents/docs/data/manifest.json?ref=main", "-H", "Accept: application/vnd.github.raw")
    return json.loads(raw).get("slates", [])


def draft_group(slate: dict) -> str:
    return slate.get("file", "").rsplit("_", 1)[-1].removesuffix(".json")


def plan(slates: list[dict], now: datetime, lo: int, hi: int) -> list[tuple[str, dict]]:
    """[(workflow, inputs)] to dispatch at `now` (UTC)."""
    out: list[tuple[str, dict]] = []
    for s in slates:
        kind = s.get("kind", "classic")
        if s.get("sport") not in SPORTS or s.get("site", "dk") != "dk" or kind not in ("classic", "showdown"):
            continue
        try:
            lock = datetime.fromisoformat(s["locks"])
        except (KeyError, ValueError):
            continue
        mins = (lock - now).total_seconds() / 60
        if lo <= mins <= hi:
            inputs = {"soon": str(int(mins) + 10)}
            # A showdown board is rebuilt by its sport's run with soon only:
            # the classic step finds nothing locking and exits clean, the
            # showdown step rebuilds the showdowns locking in the window.
            if s["sport"] in ("nhl", "nfl") and kind == "classic":
                inputs["draft_group"] = draft_group(s)
            out.append((f"{s['sport']}-publish.yml", inputs))
    local = now.astimezone(ET)
    if local.hour in FULL_HOURS:
        out += [("nba-publish.yml", {}), ("nhl-publish.yml", {})]
        nfl_live = any(s.get("sport") == "nfl" and datetime.fromisoformat(s["locks"]) > now for s in slates if s.get("locks"))
        if local.weekday() in NFL_DAYS or nfl_live:
            out.append(("nfl-publish.yml", {}))
    # One lock run per workflow/draft group: an nba run with soon=N rebuilds
    # every nba slate locking within N minutes, so keep the largest N.
    merged: dict[tuple, dict] = {}
    for wf, inp in out:
        k = (wf, inp.get("draft_group", ""), "soon" in inp)
        if k not in merged or int(inp.get("soon", 0)) > int(merged[k].get("soon", 0)):
            merged[k] = inp
    return [(k[0], v) for k, v in merged.items()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--min", type=int, default=45, help="earliest lock, minutes from now")
    ap.add_argument("--max", type=int, default=105, help="latest lock, minutes from now")
    ap.add_argument("--now", help="pretend it is this ISO time (testing)")
    a = ap.parse_args(argv)
    now = datetime.fromisoformat(a.now) if a.now else datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    todo = plan(manifest(), now, a.min, a.max)
    print(f"{now.astimezone(ET):%a %b %d %I:%M %p} ET: {len(todo)} build(s) to start")
    for wf, inputs in todo:
        args = [f"repos/{REPO}/actions/workflows/{wf}/dispatches", "-X", "POST", "-f", "ref=main"]
        for k, v in inputs.items():
            args += ["-f", f"inputs[{k}]={v}"]
        desc = f"{wf} " + (" ".join(f"{k}={v}" for k, v in inputs.items()) or "(full)")
        if a.dry_run:
            print("  would start", desc)
            continue
        try:
            gh(*args)
            print("  started", desc)
        except subprocess.CalledProcessError as e:
            print("  FAILED", desc, (e.stderr or "").strip()[:200])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

