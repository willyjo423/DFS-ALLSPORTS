"""What does RotoWire's free DFS optimizer carry for DraftKings slates?
Reads its slate list and one slate's player list (the same requests its
optimizer page makes) and prints the fields. Builds nothing.

    python rotowire_probe.py nba
"""
from __future__ import annotations

import json
import sys
import time

import requests

UA = {"User-Agent": "Mozilla/5.0 (compatible; dfs-model/1.0)"}
BASE = "https://www.rotowire.com/daily/{sport}/api/"


def get(url: str, **params):
    time.sleep(2)
    r = requests.get(url, params=params, headers=UA, timeout=30)
    print("GET", r.url, r.status_code, len(r.content))
    return r


def main(argv: list[str]) -> int:
    sport = (argv or ["nba"])[0]
    base = BASE.format(sport=sport)
    slates = None
    for site in (1, 2, 3):
        r = get(base + "slate-list.php", siteID=site)
        try:
            d = r.json()
        except ValueError:
            print(r.text[:300])
            continue
        sl = d.get("slates") or []
        print(f"siteID {site}: {len(sl)} slates, keys {sorted(d)[:10]}")
        for s in sl[:12]:
            print("  ", json.dumps(s)[:300])
        if sl and any("draftkings" in json.dumps(s).lower() for s in sl[:3]):
            slates = sl
            break
        slates = slates or sl
    if not slates:
        return 0
    s = next((x for x in slates if str(x.get("contestType", "")).lower() == "classic"), slates[0])
    sid = s.get("slateID")
    r = get(base + "players.php", slateID=sid)
    try:
        ps = r.json()
        ps = ps if isinstance(ps, list) else ps.get("players") or ps
        print(f"\nslate {sid}: {len(ps)} players; first two:")
        for p in ps[:2]:
            print(json.dumps(p)[:1500])
    except ValueError:
        print(r.text[:500])
    r = get(base + "player-csv-data.php", slateID=sid)
    print("\ncsv data:", r.text[:800])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
