"""Game start times for a published slate, from ESPN's public scoreboard.

The page's "players in last game" rule needs each player's game start.
NBA, NHL and NFL boards carry one from their own feeds; the MLB and college
football boards did not, so the rule could not see the last game there.
This fills `start` (UTC ISO) on every player whose team plays on the slate's
day (or the day after, for late games that cross midnight UTC). Never raises:
a board without start times still publishes, the page just skips the rule.
"""
from __future__ import annotations

import logging

import pandas as pd
import requests

log = logging.getLogger("espn_starts")
EASTERN = "America/New_York"
PATH = {"mlb": ("baseball/mlb", ""),
        "cfb": ("football/college-football", "&groups=80")}
# DraftKings abbreviation -> ESPN's, where they differ.
ALIAS = {"mlb": {"CWS": "CHW", "AZ": "ARI", "WAS": "WSH", "KCR": "KC",
                 "SDP": "SD", "SFG": "SF", "TBR": "TB", "OAK": "ATH"},
         "cfb": {}}


def starts_for(sport: str, day: str) -> dict[str, str]:
    """ESPN abbreviation -> game start (UTC ISO) for games on `day`
    (YYYY-MM-DD, Eastern) and the day after."""
    path, extra = PATH[sport]
    out: dict[str, str] = {}
    d0 = pd.Timestamp(day)
    for d in (d0, d0 + pd.Timedelta(days=1)):
        url = (f"https://site.api.espn.com/apis/site/v2/sports/{path}/"
               f"scoreboard?dates={d:%Y%m%d}&limit=400{extra}")
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        for e in r.json().get("events") or []:
            when = pd.Timestamp(e.get("date"))
            if when.tz_convert(EASTERN).strftime("%Y-%m-%d") < day:
                continue
            for c in (e.get("competitions") or [{}])[0].get("competitors") or []:
                ab = str((c.get("team") or {}).get("abbreviation") or "").upper()
                if ab and ab not in out:          # first game of a doubleheader
                    out[ab] = when.strftime("%Y-%m-%dT%H:%MZ")
    return out


def attach(p: dict, sport: str) -> int:
    """Fill `start` on the slate's players. Returns how many got one."""
    try:
        if p.get("kind") == "showdown" or not p.get("locks"):
            return 0
        day = pd.Timestamp(p["locks"]).tz_convert(EASTERN).strftime("%Y-%m-%d")
        st = starts_for(sport, day)
        al = ALIAS.get(sport, {})
        n = 0
        for pl in p.get("players") or []:
            if pl.get("start"):
                n += 1
                continue
            t = str(pl.get("team") or "").upper()
            s = st.get(al.get(t, t)) or st.get(t)
            if s:
                pl["start"] = s
                n += 1
        log.info("%s: start times for %d of %d players", sport, n,
                 len(p.get("players") or []))
        return n
    except Exception as exc:                                   # noqa: BLE001
        log.warning("game start times unavailable (%s)", str(exc)[:80])
        return 0
