"""What does RotoWire's free DFS optimizer page carry for DraftKings slates?
Prints the data endpoints the page loads and the fields of one player row.
A handful of ordinary requests; builds nothing.

    python rotowire_probe.py nba
"""
from __future__ import annotations

import json
import re
import sys
import time

import requests

UA = {"User-Agent": "Mozilla/5.0 (compatible; dfs-model/1.0)"}


def main(argv: list[str]) -> int:
    sport = (argv or ["nba"])[0]
    url = f"https://www.rotowire.com/daily/{sport}/optimizer.php?site=DraftKings"
    r = requests.get(url, headers=UA, timeout=30)
    print("page", r.status_code, len(r.text))
    html = r.text
    for pat in (r"[\"']([^\"']*?/daily/tables/[^\"']+)[\"']", r"[\"']([^\"']*?\.php\?[^\"']*slate[^\"']*)[\"']",
                r"slateID[\"']?\s*[:=]\s*[\"']?(\d+)", r"(data-slate[-\w]*=\"[^\"]+\")", r"(siteID[\"']?\s*[:=]\s*\d+)"):
        hits = sorted(set(re.findall(pat, html)))[:15]
        print(f"\n{pat}\n  " + "\n  ".join(hits))
    for m in re.finditer(r"<option[^>]*value=\"(\d+)\"[^>]*>([^<]{3,80})</option>", html):
        print("option", m.group(1), m.group(2).strip())
    eps = sorted(set(re.findall(r"[\"']([^\"']*?/daily/tables/[^\"']+)[\"']", html)))
    for ep in eps[:3]:
        u = ep if ep.startswith("http") else "https://www.rotowire.com" + ("" if ep.startswith("/") else "/") + ep
        time.sleep(2)
        try:
            d = requests.get(u, headers=UA, timeout=30)
            print("\nendpoint", u, d.status_code, len(d.text))
            try:
                j = d.json()
                row = j[0] if isinstance(j, list) else j
                print(json.dumps(row)[:1500])
            except ValueError:
                print(d.text[:600])
        except Exception as exc:                               # noqa: BLE001
            print("endpoint", u, exc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
