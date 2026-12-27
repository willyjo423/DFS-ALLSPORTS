"""NFL injury reports and weather, applied to the board before projecting.

Injury report
-------------
nflverse's weekly report (the teams' official Wednesday-Friday reports, by
gsis id - the same id as the history) plus ESPN's live NFL injury feed,
which moves first on game-day downgrades. Measured on 2023-26 regular
seasons for backs, receivers and quarterbacks with a real role (6+
opportunities a game), share who played:

    not on the final report            92%
    Questionable, full practice Fri    79%   -> 0.86 of a cleared player
    Questionable, limited              63%   -> 0.69
    Questionable, did not practice     52%   -> 0.57
    Doubtful                            0 of 21
    Out                                 0

Questionable players who did play scored 0.89 of their projection (239
games; shrunk to 0.93 here). Once a game's inactives are out (about 90
minutes before kickoff) a Questionable player DraftKings and ESPN have not
ruled out is active, and plays.

Weather
-------
Wind at kickoff from Open-Meteo for open-air stadiums. On 2023-26 outdoor
games, after the model (which already sees the closing total), quarterbacks
lost about 1% per mph over 10 (13-16 mph -10%, 16+ -18%) and receivers only
in strong wind (16+ -12%); backs nothing. Applied to the model before the
props blend - the market prices the weather itself.
"""
from __future__ import annotations

import json
import logging
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("nfl_news")
CACHE = Path(__file__).resolve().parent / "data" / "nfl"
INJ_URL = "https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{season}.csv"
ESPN_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries"
UA = {"User-Agent": "Mozilla/5.0 (compatible; dfs-model/1.0)"}

Q_PLAY = {"full": 0.86, "limited": 0.69, "dnp": 0.57, "none": 0.75}
Q_EFF = 0.93
INACTIVES_BEFORE = pd.Timedelta(minutes=85)
PRACTICE = {"Full Participation in Practice": "full",
            "Limited Participation in Practice": "limited",
            "Did Not Participate In Practice": "dnp"}
OUT = {"out", "doubtful", "injured reserve", "ir", "suspension", "pup", "nfi"}


# ------------------------------------------------------------ injury report
def official_report(season: int, week: int, refresh: bool = True) -> dict:
    """{gsis id: (status, final practice)} for one week's official report."""
    path = CACHE / f"injuries_{season}.csv.gz"
    df = None
    if refresh:
        try:
            df = pd.read_csv(INJ_URL.format(season=season))
            CACHE.mkdir(parents=True, exist_ok=True)
            df.to_csv(path, index=False, compression="gzip")
        except Exception as exc:                               # noqa: BLE001
            log.warning("nflverse injury report unavailable (%s)", str(exc)[:80])
    if df is None and path.exists():
        df = pd.read_csv(path)
    if df is None:
        return {}
    df = df[(df["season"] == season) & (df["week"] == week)]
    return {r.gsis_id: (str(r.report_status).lower() if isinstance(r.report_status, str) else "",
                        PRACTICE.get(r.practice_status, "none"))
            for r in df.itertuples()}


ESPN_TEAM = {"WSH": "WAS", "LAR": "LA", "JAC": "JAX"}   # ESPN -> DraftKings


def espn_statuses(fetch=None) -> dict:
    """{name key: status} from ESPN's live NFL injury feed."""
    from grade_nightly import key
    try:
        js = fetch() if fetch else json.loads(urllib.request.urlopen(
            urllib.request.Request(ESPN_URL, headers=UA), timeout=20).read())
    except Exception as exc:                                   # noqa: BLE001
        log.warning("ESPN NFL injuries unavailable (%s)", str(exc)[:80])
        return {}
    # Keyed "TEAM|name": the feed lists defenders too, and a name alone
    # collides (Josh Allen the Jaguars linebacker vs the Bills quarterback).
    # A name-only key only for an entry the feed gives no team for.
    out = {}
    for t in js.get("injuries") or []:
        for i in t.get("injuries") or []:
            ath = i.get("athlete") or {}
            nm = ath.get("displayName") or ""
            if not nm:
                continue
            tm = str((ath.get("team") or {}).get("abbreviation") or t.get("abbreviation") or "").upper()
            tm = ESPN_TEAM.get(tm, tm)
            out[f"{tm}|{key(nm)}" if tm else key(nm)] = str(i.get("status") or "").lower()
    return out


def apply_injuries(b: pd.DataFrame, report: dict, espn: dict, kick: dict,
                   now: pd.Timestamp) -> pd.DataFrame:
    """Set avail / pp / q_eff / inj_note on a board with `hid` (gsis id),
    `avail` and `pp` already set from DraftKings' tag. `kick`: team -> kickoff
    (tz-aware). The more severe of DraftKings, the report and ESPN wins."""
    from grade_nightly import key
    b = b.copy()
    b["q_eff"] = 1.0
    b["inj_note"] = None
    for ix, r in b.iterrows():
        if r["position"] == "DST":
            continue
        st, prac = report.get(r.get("hid"), ("", "none")) if pd.notna(r.get("hid")) else ("", "none")
        live = espn.get(f"{str(r['team']).upper()}|{key(r['name'])}", espn.get(key(r["name"]), ""))
        if st in OUT or live in OUT:
            b.at[ix, "avail"], b.at[ix, "pp"] = 0, 0.0
            b.at[ix, "inj_note"] = f"injury report: {(live if live in OUT else st).title()}"
            continue
        if b.at[ix, "avail"] == 0:
            continue
        q = st == "questionable" or live == "questionable" or b.at[ix, "pp"] < 1.0
        if not q:
            continue
        k = kick.get(r["team"])
        if k is not None and now >= k - INACTIVES_BEFORE:
            b.at[ix, "pp"] = 0.97          # not ruled out at inactives: active
            b.at[ix, "inj_note"] = "Questionable - active"
        else:
            b.at[ix, "pp"] = Q_PLAY[prac if st == "questionable" else "none"]
            b.at[ix, "inj_note"] = (f"Questionable ({prac} practice)" if st == "questionable"
                                    else "Questionable")
        b.at[ix, "q_eff"] = Q_EFF
    return b


# ------------------------------------------------------------------ weather
# Open-air stadiums by nflverse stadium_id. Domes, closed and retractable
# roofs are skipped (a retractable roof closes in bad weather).
STADIUMS = {
    "BAL00": (39.278, -76.623), "BOS00": (42.091, -71.264), "BUF00": (42.774, -78.787),
    "CAR00": (35.226, -80.853), "CHI98": (41.862, -87.617), "CIN00": (39.095, -84.516),
    "CLE00": (41.506, -81.700), "DEN00": (39.744, -105.020), "GNB00": (44.501, -88.062),
    "JAX00": (30.324, -81.637), "KAN00": (39.049, -94.484), "MIA00": (25.958, -80.239),
    "NAS00": (36.166, -86.771), "NYC01": (40.813, -74.074), "PHI00": (39.901, -75.168),
    "PIT00": (40.447, -80.016), "SEA00": (47.595, -122.332), "SFO01": (37.403, -121.970),
    "TAM00": (27.976, -82.503), "WAS00": (38.908, -76.864), "LON00": (51.556, -0.280),
    "LON02": (51.604, -0.066), "MEX00": (19.303, -99.150),
}
METEO = ("https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
         "&hourly=wind_speed_10m&wind_speed_unit=mph&timezone=UTC"
         "&start_date={d}&end_date={d2}")


def wind_forecast(week: pd.DataFrame, fetch=None) -> dict:
    """{team: forecast wind mph over the first three hours of its game} for
    open-air games on the board."""
    out = {}
    for r in week.itertuples():
        if str(getattr(r, "roof", "")) != "outdoors":
            continue
        ll = STADIUMS.get(str(getattr(r, "stadium_id", "")))
        kick = getattr(r, "kick", None)
        if not ll or kick is None or pd.isna(kick):
            continue
        k = pd.Timestamp(kick).tz_convert("UTC")
        url = METEO.format(lat=ll[0], lon=ll[1], d=k.date().isoformat(),
                           d2=(k + pd.Timedelta(hours=4)).date().isoformat())
        try:
            js = fetch(url) if fetch else json.loads(urllib.request.urlopen(
                urllib.request.Request(url, headers=UA), timeout=20).read())
            h = js["hourly"]
            t = pd.to_datetime(h["time"]).tz_localize("UTC")
            w = pd.Series(h["wind_speed_10m"], index=t)
            w = w[(w.index >= k.floor("h")) & (w.index < k.floor("h") + pd.Timedelta(hours=3))]
            if len(w) and w.notna().any():
                for team in (r.home_team, r.away_team):
                    out[team] = round(float(w.mean()), 1)
        except Exception as exc:                               # noqa: BLE001
            log.warning("wind forecast for %s unavailable (%s)", r.game_id, str(exc)[:60])
    return out


def wind_factor(pos: str, wind) -> float:
    if wind is None or not np.isfinite(wind):
        return 1.0
    if pos == "QB":
        return float(max(0.75, 1 - 0.01 * max(wind - 10, 0)))
    if pos in ("WR", "TE"):
        return float(max(0.8, 1 - 0.02 * max(wind - 13, 0)))
    return 1.0
