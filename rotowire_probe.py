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
    # Second pass: the page's script files, inline data blobs and any URL
    # that looks like a data feed, so the player source can be found.
    print("\nscript srcs:")
    for src in sorted(set(re.findall(r"<script[^>]+src=[\"']([^\"']+)", html)))[:40]:
        print(" ", src)
    print("\nurls mentioning json/api/ajax/tables/optimizer/slate:")
    for u in sorted(set(re.findall(r"[\"'`]((?:https?:)?/[^\"'`\s<>]*(?:json|api|ajax|tables|optimizer|slate)[^\"'`\s<>]*)", html)))[:60]:
        print(" ", u)
    print("\ninline scripts with data (first 400 chars each):")
    for blob in re.findall(r"<script(?![^>]*src)[^>]*>(.*?)</script>", html, re.S):
        b = blob.strip()
        if len(b) > 200 and re.search(r"salary|slate|draftkings|playerID|player_id", b, re.I):
            print("  ---", len(b), "chars:", re.sub(r"\s+", " ", b)[:400])
    for k in ("salary", "slateID", "slate_id", "dkID", "dk_id", "draftableId", "siteID", "rwID"):
        i = html.find(k)
        print(f"\nfirst '{k}':", re.sub(r"\s+", " ", html[max(0, i - 150):i + 250]) if i >= 0 else "none")
    # Third pass: the optimizer's own script, where its data URLs live.
    core = re.search(r"src=[\"'](/daily/[^\"']*optimizer-core\.js[^\"']*)", html)
    if core:
        time.sleep(2)
        js = requests.get("https://www.rotowire.com" + core.group(1), headers=UA, timeout=30).text
        print("\noptimizer-core.js", len(js), "chars; urls in it:")
        for u in sorted(set(re.findall(r"[\"'`]([^\"'`\s]*(?:\.php|/api/|json)[^\"'`\s]*)[\"'`]", js)))[:40]:
            print(" ", u)
        for k in ("slateID", "siteID", "salary", "fetch(", "ajax(", "playerID", "dk", "Draftable", "export"):
            for m in list(re.finditer(re.escape(k), js))[:2]:
                print(f"  [{k}]", re.sub(r"\s+", " ", js[max(0, m.start() - 120):m.start() + 200]))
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
