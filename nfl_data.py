"""NFL data: nflverse history, DraftKings scoring, the schedule, the board.

History comes from nflverse's public weekly stat releases (players and team
defence), the schedule and closing lines from nflverse's games file, and the
board from the same DraftKings lobby endpoints every other sport reads
(nhl_data's tested fetch and parsing, reused).

    python nfl_data.py --fetch      # refresh the cached history
"""
from __future__ import annotations

import argparse
import io
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import nhl_data as ND

log = logging.getLogger("nfl_data")

HERE = Path(__file__).resolve().parent
CACHE = HERE / "data" / "nfl"
NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download"
GAMES_URL = f"{NFLVERSE}/schedules/games.csv"
FIRST_SEASON = 2023
TIMEOUT = 60

DK_CONTESTS = "https://www.draftkings.com/lobby/getcontests?sport=NFL"
CLASSIC_GAME_TYPE = 1
SKILL = ("QB", "RB", "WR", "TE")
# DraftKings abbreviations that differ from nflverse's.
DK_TEAM = {"LAR": "LA", "JAC": "JAX", "WSH": "WAS", "OAK": "LV", "SD": "LAC",
           "STL": "LA"}


def canon(team) -> str:
    t = str(team or "").upper().strip()
    return DK_TEAM.get(t, t)


# ---------------------------------------------------------------- history
def _download(url: str) -> pd.DataFrame:
    r = requests.get(url, timeout=TIMEOUT)
    r.raise_for_status()
    return pd.read_csv(io.BytesIO(r.content), low_memory=False)


def current_season(today: pd.Timestamp | None = None) -> int:
    t = today or pd.Timestamp.now(tz="America/New_York")
    return t.year if t.month >= 8 else t.year - 1


def _cached(kind: str, season: int, refresh: bool) -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{kind}_{season}.csv.gz"
    if path.exists() and not refresh:
        return pd.read_csv(path, low_memory=False)
    url = f"{NFLVERSE}/stats_{kind}/stats_{kind}_week_{season}.csv"
    df = _download(url)
    df.to_csv(path, index=False, compression="gzip")
    log.info("nflverse %s %d: %d rows (through week %s)", kind, season,
             len(df), df["week"].max() if len(df) else "-")
    return df


PLAYER_COLS = [
    "player_id", "player_display_name", "position", "season", "week",
    "season_type", "game_id", "team", "opponent_team", "attempts",
    "completions", "passing_yards", "passing_tds", "passing_interceptions",
    "passing_2pt_conversions", "carries", "rushing_yards", "rushing_tds",
    "rushing_2pt_conversions", "receptions", "targets", "receiving_yards",
    "receiving_tds", "receiving_2pt_conversions", "special_teams_tds",
    "sack_fumbles_lost", "rushing_fumbles_lost", "receiving_fumbles_lost"]
TEAM_COLS = [
    "season", "week", "season_type", "game_id", "team", "opponent_team",
    "def_sacks", "def_interceptions", "fumble_recovery_opp", "def_tds",
    "fumble_recovery_tds", "special_teams_tds", "def_safeties",
    "def_punt_blocks", "def_fg_blocks", "def_pat_blocks"]


def load(first: int = FIRST_SEASON, refresh_current: bool = False
         ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(players, team defences, games). The current season is refetched when
    asked; past seasons are fetched once."""
    cur = current_season()
    players, teams = [], []
    for s in range(first, cur + 1):
        refresh = refresh_current and s == cur
        try:
            p = _cached("player", s, refresh)
            t = _cached("team", s, refresh)
        except Exception as exc:                               # noqa: BLE001
            log.warning("nflverse season %d unavailable (%s)", s, str(exc)[:80])
            continue
        players.append(p[[c for c in PLAYER_COLS if c in p]])
        teams.append(t[[c for c in TEAM_COLS if c in t]])
    games = games_table(refresh=refresh_current)
    P = pd.concat(players, ignore_index=True) if players else pd.DataFrame()
    T = pd.concat(teams, ignore_index=True) if teams else pd.DataFrame()
    return P, T, games


def games_table(refresh: bool = False) -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "games.csv.gz"
    if path.exists() and not refresh:
        g = pd.read_csv(path, low_memory=False)
    else:
        g = _download(GAMES_URL)
        g = g[g["season"] >= FIRST_SEASON]
        g.to_csv(path, index=False, compression="gzip")
    return g


# ---------------------------------------------------------------- scoring
def _num(df: pd.DataFrame, c: str) -> pd.Series:
    if c not in df:
        return pd.Series(0.0, index=df.index)
    return pd.to_numeric(df[c], errors="coerce").fillna(0)


def dk_points(p: pd.DataFrame) -> pd.Series:
    """DraftKings classic scoring for skill players."""
    f = lambda c: _num(p, c)  # noqa: E731
    py, ry, rcy = f("passing_yards"), f("rushing_yards"), f("receiving_yards")
    return (0.04 * py + 4 * f("passing_tds") - f("passing_interceptions")
            + 3 * (py >= 300)
            + 0.1 * ry + 6 * f("rushing_tds") + 3 * (ry >= 100)
            + f("receptions") + 0.1 * rcy + 6 * f("receiving_tds") + 3 * (rcy >= 100)
            + 2 * (f("passing_2pt_conversions") + f("rushing_2pt_conversions")
                   + f("receiving_2pt_conversions"))
            + 6 * f("special_teams_tds")
            - (f("sack_fumbles_lost") + f("rushing_fumbles_lost")
               + f("receiving_fumbles_lost")))


def points_allowed_score(pa) -> np.ndarray:
    pa = np.asarray(pa, float)
    return np.select([pa == 0, pa <= 6, pa <= 13, pa <= 20, pa <= 27, pa <= 34],
                     [10, 7, 4, 1, 0, -1], -4)


def dst_points(t: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """One row per team-game: DraftKings DST points and points allowed."""
    f = lambda c: _num(t, c)  # noqa: E731
    base = (f("def_sacks") + 2 * f("def_interceptions") + 2 * f("fumble_recovery_opp")
            + 2 * f("def_safeties")
            + 6 * (f("def_tds") + f("fumble_recovery_tds") + f("special_teams_tds"))
            + 2 * (f("def_punt_blocks") + f("def_fg_blocks")))
    g = games.dropna(subset=["home_score", "away_score"])
    allowed = {}
    for r in g.itertuples():
        allowed[(r.game_id, r.home_team)] = r.away_score
        allowed[(r.game_id, r.away_team)] = r.home_score
    out = t[["season", "week", "season_type", "game_id", "team", "opponent_team"]].copy()
    out["pa"] = [allowed.get((a, b), np.nan) for a, b in zip(t["game_id"], t["team"])]
    out = out[out["pa"].notna()].copy()
    out["fp"] = base.loc[out.index] + points_allowed_score(out["pa"])
    return out.reset_index(drop=True)


def player_games(p: pd.DataFrame) -> pd.DataFrame:
    """Skill-position player-games with DraftKings points, oldest first."""
    df = p[p["position"].isin(SKILL)].copy()
    df["fp"] = dk_points(df)
    for c in ("attempts", "carries", "targets", "receptions"):
        df[c] = _num(df, c)
    df["name"] = df["player_display_name"]
    wk = df["season_type"].eq("POST").astype(int) * 30 + df["week"]
    df["t"] = df["season"] * 100 + wk
    return df.sort_values(["t", "team"]).reset_index(drop=True)


def implied_totals(games: pd.DataFrame) -> pd.DataFrame:
    """Team-game implied points from nflverse's closing line.
    spread_line is the HOME side's expected margin."""
    g = games.dropna(subset=["spread_line", "total_line"])
    home = pd.DataFrame({"game_id": g["game_id"], "team": g["home_team"],
                         "opp": g["away_team"], "home": 1,
                         "implied": g["total_line"] / 2 + g["spread_line"] / 2,
                         "spread": -g["spread_line"], "total": g["total_line"]})
    away = pd.DataFrame({"game_id": g["game_id"], "team": g["away_team"],
                         "opp": g["home_team"], "home": 0,
                         "implied": g["total_line"] / 2 - g["spread_line"] / 2,
                         "spread": g["spread_line"], "total": g["total_line"]})
    return pd.concat([home, away], ignore_index=True)


# ---------------------------------------------------------------- the board
def slates() -> pd.DataFrame:
    try:
        payload = ND._get(DK_CONTESTS, as_json=True)
    except ND.DataUnavailable:
        return ND.published_slates("nfl", CLASSIC_GAME_TYPE)
    from engine import contest_roi as CR
    CR.remember(payload.get("Contests"))
    rows = [{"draft_group": g.get("DraftGroupId"),
             "game_type": g.get("GameTypeId"),
             "starts": ND._lock_time(g.get("StartDateEst")),
             "suffix": (g.get("ContestStartTimeSuffix") or "").strip()}
            for g in payload.get("DraftGroups") or []]
    df = pd.DataFrame(rows).dropna(subset=["draft_group"])
    if df.empty:
        raise ND.DataUnavailable("DraftKings lists no NFL slates")
    counts = pd.Series([c.get("dg") for c in payload.get("Contests") or []]).value_counts()
    df["contests"] = df["draft_group"].map(counts).fillna(0).astype(int)
    log.info("NFL draft groups: %s", "; ".join(
        f"{r.draft_group} type {r.game_type} {r.suffix or 'main'} ({r.contests})"
        for r in df.head(12).itertuples()))
    return df.sort_values("contests", ascending=False).reset_index(drop=True)


def classic_slates(now=None, top: int = 3) -> pd.DataFrame:
    now = now or pd.Timestamp.now(tz="UTC")
    s = slates()
    s = s[s["starts"].notna() & (s["starts"] > now)]
    s = s[~s["suffix"].str.contains("Tiers|Pick|Snake|Showdown|Arcade|Best Ball",
                                    case=False, na=False)]
    classic = s[s["game_type"] == CLASSIC_GAME_TYPE]
    if classic.empty:
        # The game-type id is DraftKings' to change. Without it, the busiest
        # boards are tried and is_classic_board() keeps the real ones.
        log.warning("no draft groups of game type %d; trying the busiest %d "
                    "unlocked boards instead", CLASSIC_GAME_TYPE, 3 * top)
        return s.head(3 * top)
    return classic.head(top)


def board(draft_group: int) -> pd.DataFrame:
    b = ND.board(draft_group)
    b["team"] = b["team"].map(canon)
    b["opponent"] = b["opponent"].map(canon)
    b["position"] = b["position"].str.replace("D/ST", "DST").str.replace("DEF", "DST")
    b["elig"] = b["position"].map(eligibility)
    return b


def is_classic_board(b: pd.DataFrame) -> bool:
    pos = set(b["position"])
    return {"QB", "DST"} <= pos and b["team"].nunique() >= 4


def eligibility(pos: str) -> list[str]:
    p = str(pos or "").upper()
    return [p, "FLEX"] if p in ("RB", "WR", "TE") else [p]


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true", help="refresh the current season")
    a = ap.parse_args(argv)
    P, T, G = load(refresh_current=a.fetch)
    print(f"players {len(P)}, team-games {len(T)}, games {len(G)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
