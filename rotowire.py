"""DraftKings slates and boards from RotoWire's free DFS optimizer.

Used only when DraftKings refuses the runner (403): RotoWire's optimizer
(rotowire.com/daily/<sport>/optimizer.php) loads, for every DraftKings slate,
each player's salary, positions, team, opponent, game time, injury tag and -
in its CSV-export feed - DraftKings' own draft group (SiteSlateID) and the
player's upload id for that draft group (PlayerContestID). That is everything
a board needs, the upload ids included.

Requests: one slate list per sport, one export feed per classic slate (for
the draft group), one player list per board built. A second apart, our usual
User-Agent.
"""
from __future__ import annotations

import logging
import time

import pandas as pd
import requests

log = logging.getLogger("rotowire")

BASE = "https://www.rotowire.com/daily/{sport}/api/"
UA = {"User-Agent": "Mozilla/5.0 (compatible; dfs-model/1.0)"}
DK_SITE = 1
TIMEOUT = 30
# RotoWire's spellings that differ from DraftKings' (NBA / NFL go through
# their own canon() as well).
NHL_TEAM = {"LA": "LAK", "NJ": "NJD", "SJ": "SJS", "TB": "TBL", "MON": "MTL", "WAS": "WSH",
            "CLB": "CBJ", "CLS": "CBJ", "CAL": "CGY", "NAS": "NSH", "WIN": "WPG", "UTAH": "UTA",
            "VEG": "VGK", "ARI": "UTA"}
FLEX = {"nba": {"UTIL", "G", "F"}, "nhl": {"UTIL"}, "nfl": {"FLEX"}, "cfb": {"FLEX", "SUPERFLEX", "S-FLEX"},
        "mlb": {"UTIL"}}
OUT = {"OUT": "O", "O": "O", "IR": "IR", "INJ": "O", "SUSP": "SUSP", "NA": "NA", "IL": "IL",
       "IL10": "IL10", "IL15": "IL15", "IL60": "IL60", "PUP": "PUP"}

_SLATES: dict[str, list[dict]] = {}
_BY_DG: dict[int, tuple[str, int, pd.Timestamp]] = {}


def _get(sport: str, path: str, **params):
    time.sleep(1.0)
    r = requests.get(BASE.format(sport=sport) + path, params=params, headers=UA, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def _canon(sport: str, team) -> str:
    t = str(team or "").upper().strip()
    if sport == "nhl":
        return NHL_TEAM.get(t, t)
    if sport == "nba":
        import nba_fetch
        return nba_fetch.canon(t)
    if sport == "nfl":
        import nfl_data
        return nfl_data.canon(t)
    return t


def _export(sport: str, slate_id: int) -> list[dict]:
    d = _get(sport, "player-csv-data.php", slateID=slate_id)
    return d.get("players") if isinstance(d, dict) else d or []


def slates(sport: str) -> list[dict]:
    """Unlocked DraftKings classic slates: [{draft_group, starts, games, name,
    rw_slate, default}], with DraftKings' own draft group numbers."""
    if sport in _SLATES:
        return _SLATES[sport]
    d = _get(sport, "slate-list.php", siteID=DK_SITE)
    now = pd.Timestamp.now(tz="UTC")
    out = []
    for s in d.get("slates") or []:
        if str(s.get("contestType", "")).strip().lower() != "classic":
            continue
        starts = pd.Timestamp(s["startDate"]).tz_localize("America/New_York").tz_convert("UTC")
        if starts <= now:
            continue
        try:
            rows = _export(sport, int(s["slateID"]))
            dg = int(next(r["SiteSlateID"] for r in rows if r.get("SiteSlateID")))
        except Exception as exc:                               # noqa: BLE001
            log.warning("RotoWire slate %s (%s): no DraftKings draft group (%s)",
                        s.get("slateID"), s.get("slateName"), str(exc)[:60])
            continue
        out.append({"draft_group": dg, "starts": starts, "games": len(s.get("games") or []),
                    "name": s.get("slateName") or "", "rw_slate": int(s["slateID"]),
                    "default": bool(s.get("defaultSlate"))})
        _BY_DG[dg] = (sport, int(s["slateID"]), starts)
    _SLATES[sport] = out
    log.warning("RotoWire: %d unlocked DraftKings %s classic slate(s): %s", len(out), sport,
                ", ".join(f"{x['name']} {x['draft_group']}" for x in out))
    return out


def board(draft_group: int, sport: str | None = None) -> pd.DataFrame | None:
    """One draft group's players, in the columns nhl_data.board() returns."""
    dg = int(draft_group)
    if dg not in _BY_DG:
        for sp in [sport] if sport else ["nba", "nhl", "nfl"]:
            try:
                slates(sp)
            except Exception as exc:                           # noqa: BLE001
                log.warning("RotoWire %s slate list unavailable (%s)", sp, str(exc)[:60])
            if dg in _BY_DG:
                break
    if dg not in _BY_DG:
        return None
    sport, sid, _ = _BY_DG[dg]
    ids = {int(r["RotoPlayerID"]): r for r in _export(sport, sid) if r.get("RotoPlayerID")}
    ps = _get(sport, "players.php", slateID=sid)
    ps = ps if isinstance(ps, list) else ps.get("players") or []
    rows, missing = [], 0
    for p in ps:
        x = ids.get(int(p.get("rwID") or 0))
        if not x or not x.get("PlayerContestID"):
            missing += 1
            continue
        pos = [q for q in p.get("pos") or [] if q not in FLEX.get(sport, set())] or [p.get("rotoPos") or ""]
        status = str(p.get("injuryStatus") or "").upper()
        rows.append({
            "dk_player_id": str(x.get("SitePlayerID") or ""), "dk_draftable_id": str(x["PlayerContestID"]),
            "name": f"{p.get('firstName', '')} {p.get('lastName', '')}".strip(),
            "salary": float(p.get("salary") or 0), "position": "/".join(pos),
            "team": _canon(sport, (p.get("team") or {}).get("abbr")),
            "opponent": _canon(sport, (p.get("opponent") or {}).get("team")),
            "dk_ppg": pd.to_numeric(((p.get("stats") or {}).get("avgFpts") or {}).get("season"), errors="coerce"),
            "disabled": False, "dk_status": OUT.get(status, status if status in ("Q", "GTD", "D") else "")})
    if not rows:
        return None
    from nhl_data import normalise
    out = pd.DataFrame(rows)
    out = out[out["salary"] > 0].reset_index(drop=True)
    out["norm"] = out["name"].map(normalise)
    log.warning("draft group %s: DraftKings refused - %d players and upload ids from RotoWire "
                "(%d without an id left out)", dg, len(out), missing)
    return out
