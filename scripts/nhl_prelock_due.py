"""Print the NHL classic draft groups that lock 30-60 minutes from now.

Used by the pre-lock scheduled task (runs at :20 and :50 each hour), which
dispatches nhl-publish.yml for each id printed, so the board is rebuilt
after goalie confirmations and lands 15-50 minutes before lock.

Why: on 11 slates with FantasyLabs field ownership, boards built 80+ minutes
before lock missed goalie ownership by 8.2 points on average; boards built
within ~35 minutes missed by 4.1. GitHub's own cron runs arrive hours late
(11/29's board was built 15 hours early), so the schedule can't be trusted.
"""
import json
import pathlib
import re
import sys
from datetime import datetime, timezone

LO, HI = 30, 60  # minutes before lock

root = pathlib.Path(__file__).resolve().parent.parent
m = json.loads((root / "docs/data/manifest.json").read_text())
now = datetime.now(timezone.utc)
for s in m.get("slates", []):
    if s.get("sport") != "nhl" or s.get("kind") != "classic" or not s.get("locks"):
        continue
    mins = (datetime.fromisoformat(s["locks"]) - now).total_seconds() / 60
    dg = re.search(r"_(\d+)\.json$", s.get("file", ""))
    if dg and LO <= mins < HI:
        print(dg.group(1))
        print(f"{s.get('label')} locks in {mins:.0f} min", file=sys.stderr)
