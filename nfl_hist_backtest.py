"""NFL lineup backtest over past Sunday main slates, with real DraftKings
salaries and points (RotoGuru weekly pages).

RotoGuru's DraftKings NFL pages cover 2014-2021 (2022 on are empty), so the
backtest runs 2019-2021.

Each regular-season week becomes the Sunday main slate: every game kicking
off between noon and 5pm Eastern on the Sunday (the 1pm and 4pm windows).

* salaries, positions and DraftKings points are DraftKings' own (RotoGuru);
  a player who did not play is on the page with 0 points, so there is no
  survivorship;
* the board is projected by the live code (nfl_publish.project_board) from
  nflverse history strictly before that week, with that week's official
  injury report (as it stood before kickoff) and the closing lines; no props
  (none are archived) and no live ESPN statuses;
* quantile grids, ownership, lineup pool, scenario lineups and the contest
  sim are the live code too (nfl_publish.assemble);
* every lineup in the pool is scored with the real points, and the
  simulated field (drawn from our ownership) gives the contest lines.

    python nfl_hist_backtest.py --season 2025
Writes data/hist/nfl_dk_<season>.csv (cache) and
data/backtest_dumps/nfl-hist-<season>.json, in the same format as the other
backtest dumps, so pick_rules.py grades it like every other sport.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import nfl_data as D
import nfl_model as M
import nfl_news as NEWS
import nfl_publish as NP
from engine import ownership as OWN

log = logging.getLogger("nfl_hist")
ROOT = Path(__file__).resolve().parent
HIST = ROOT / "data" / "hist"
DUMPS = ROOT / "data" / "backtest_dumps"
UA = {"User-Agent": "Mozilla/5.0 (compatible; dfs-model/1.0)"}
URL = "http://rotoguru1.com/cgi-bin/fyday.pl?week={w}&year={y}&game=dk&scsv=1"
EASTERN = "America/New_York"

# RotoGuru's team codes -> nflverse's.
TEAM = {"ari": "ARI", "atl": "ATL", "bal": "BAL", "buf": "BUF", "car": "CAR",
        "chi": "CHI", "cin": "CIN", "cle": "CLE", "dal": "DAL", "den": "DEN",
        "det": "DET", "gnb": "GB", "hou": "HOU", "ind": "IND", "jac": "JAX",
        "jax": "JAX", "kan": "KC", "lac": "LAC", "lar": "LA", "la": "LA",
        "lvr": "LV", "oak": "LV", "mia": "MIA", "min": "MIN", "nor": "NO",
        "nwe": "NE", "nyg": "NYG", "nyj": "NYJ", "phi": "PHI", "pit": "PIT",
        "sea": "SEA", "sfo": "SF", "tam": "TB", "ten": "TEN", "was": "WAS",
        "wsh": "WAS", "sdg": "LAC", "stl": "LA"}
POS = {"QB": "QB", "RB": "RB", "WR": "WR", "TE": "TE", "DEF": "DST", "DST": "DST", "D": "DST"}


# ---------------------------------------------------------------- scrape
def parse(text: str, season: int, week: int) -> list[dict]:
    """RotoGuru's semicolon export: Week;Year;GID;Name;Pos;Team;h/a;Oppt;
    DK points;DK salary (inside a <pre> block)."""
    body = re.sub(r"<[^>]+>", "\n", text)
    lines = [ln.strip() for ln in body.splitlines() if ";" in ln]
    head = next((i for i, ln in enumerate(lines) if "salary" in ln.lower()), None)
    if head is None:
        return parse_table(text, season, week)
    cols = [c.strip().lower() for c in lines[head].split(";")]
    ix = {k: next((i for i, c in enumerate(cols) if k in c), None)
          for k in ("name", "pos", "team", "h/a", "oppt", "points", "salary")}
    out = []
    for ln in lines[head + 1:]:
        c = [x.strip() for x in ln.split(";")]
        if len(c) < len(cols):
            continue
        try:
            sal = int(float(re.sub(r"[^\d.]", "", c[ix["salary"]]) or 0))
            pts = float(c[ix["points"]] or 0)
        except (ValueError, TypeError):
            continue
        pos = POS.get(c[ix["pos"]].upper())
        team = TEAM.get(c[ix["team"]].lower())
        if not sal or not pos or not team:
            continue
        name = c[ix["name"]]
        if "," in name:
            last, _, first = name.partition(",")
            name = f"{first.strip()} {last.strip()}"
        out.append({"season": season, "week": week, "name": name, "pos": pos,
                    "team": team, "opp": TEAM.get(c[ix["oppt"]].lower(), c[ix["oppt"]].upper()),
                    "home": c[ix["h/a"]].lower().startswith("h"), "pts": pts, "salary": sal})
    return out


ROW = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)
CELL = re.compile(r"<td[^>]*>(.*?)</td>", re.S | re.I)


def parse_table(text: str, season: int, week: int) -> list[dict]:
    """RotoGuru's HTML table (the NBA daily pages' layout): Pos, Name, DK
    points, $salary, team, opponent ("v buf" / "@ buf")."""
    out = []
    for r in ROW.findall(text):
        if not re.search(r"\$\d{1,2},\d{3}", r):
            continue
        c = [re.sub(r"<[^>]+>", "", x).replace("&nbsp;", " ").strip() for x in CELL.findall(r)]
        if len(c) < 6:
            continue
        sal_i = next((i for i, x in enumerate(c) if re.fullmatch(r"\$\d{1,2},\d{3}", x)), None)
        if sal_i is None or sal_i < 2:
            continue
        pos = POS.get(c[0].upper())
        team = TEAM.get(c[sal_i + 1].lower()) if len(c) > sal_i + 1 else None
        if not pos or not team:
            continue
        name = c[1]
        if "," in name:
            last, _, first = name.partition(",")
            name = f"{first.strip()} {last.strip()}"
        opp = c[sal_i + 2].split() if len(c) > sal_i + 2 else []
        try:
            pts = float(c[sal_i - 1] or 0)
        except ValueError:
            continue
        out.append({"season": season, "week": week, "name": name, "pos": pos, "team": team,
                    "opp": TEAM.get(opp[-1].lower(), "") if opp else "",
                    "home": bool(opp) and opp[0].lower() == "v", "pts": pts,
                    "salary": int(c[sal_i].replace("$", "").replace(",", ""))})
    return out


def scrape(season: int, weeks=range(1, 19)) -> pd.DataFrame:
    path = HIST / f"nfl_dk_{season}.csv"
    have = pd.read_csv(path) if path.exists() else pd.DataFrame()
    done = set(have["week"]) if len(have) else set()
    rows = []
    for w in weeks:
        if w in done:
            continue
        t = ""
        try:
            t = requests.get(URL.format(w=w, y=season), headers=UA, timeout=40).text
            r = parse(t, season, w)
        except Exception as exc:                               # noqa: BLE001
            print(season, w, "failed", str(exc)[:80], flush=True)
            r = []
        if not r:
            print(season, w, "no rows; page starts:", re.sub(r"\s+", " ", t[:300]), flush=True)
            dbg = HIST / f"rotoguru_unparsed_{season}.html"
            if t and not dbg.exists():
                HIST.mkdir(parents=True, exist_ok=True)
                dbg.write_text(t)
        else:
            print(season, w, len(r), "players", flush=True)
        rows += r
        time.sleep(1.5)
    df = pd.concat([have, pd.DataFrame(rows)], ignore_index=True) if rows else have
    if len(df):
        HIST.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    return df


# ----------------------------------------------------------------- slates
def main_slate(games: pd.DataFrame, season: int, week: int) -> pd.DataFrame:
    g = games[(games["season"] == season) & (games["week"] == week)
              & (games["game_type"] == "REG")].copy()
    g["kick"] = pd.to_datetime(g["gameday"] + " " + g["gametime"].fillna("13:00"),
                               errors="coerce").dt.tz_localize(EASTERN, ambiguous=True,
                                                               nonexistent="shift_forward")
    hr = g["kick"].dt.hour + g["kick"].dt.minute / 60
    return g[(g["kick"].dt.dayofweek == 6) & (hr >= 12) & (hr < 17)]


def board(sal: pd.DataFrame, slate: pd.DataFrame) -> pd.DataFrame:
    """The week's salaries for the slate's teams, as a DraftKings board."""
    teams = set(slate["home_team"]) | set(slate["away_team"])
    b = sal[sal["team"].isin(teams)].copy()
    opp = {}
    for r in slate.itertuples():
        opp[r.home_team], opp[r.away_team] = r.away_team, r.home_team
    b["opponent"] = b["team"].map(opp)
    b = b.rename(columns={"pos": "position"})
    b["elig"] = b["position"].map(D.eligibility)
    b["dk_player_id"] = np.arange(len(b)) + 1
    b["dk_draftable_id"] = None
    b["dk_status"] = None
    return b.reset_index(drop=True)


def season_avg(sal: pd.DataFrame, season: int, week: int) -> pd.Series:
    """DraftKings average so far this season (games played), by name|team."""
    s = sal[(sal["season"] == season) & (sal["week"] < week) & (sal["pts"] != 0)]
    return s.groupby(["name", "team"])["pts"].mean()


def load_history(season: int):
    """nflverse players, defences and the full schedule from the season
    before the backtested one, with team codes made current (OAK -> LV,
    SD -> LAC, STL -> LA) so every source agrees with RotoGuru's."""
    P, T, _ = D.load(first=min(season - 1, D.FIRST_SEASON))
    G = D._download(D.GAMES_URL)
    for df, cols in ((P, ("team", "opponent_team")), (T, ("team", "opponent_team")),
                     (G, ("home_team", "away_team"))):
        for c in cols:
            if c in df:
                df[c] = df[c].map(D.canon)
    return P, T, G


def run(season: int, sims: int | None = None, weeks=None, force=False) -> dict:
    OWN.use_fit("nfl")
    cfg = json.loads(M.PARAMS_PATH.read_text())
    p = M.params()
    P, T, G = load_history(season)
    pg_all = D.player_games(P)
    sal = scrape(season, weeks or range(1, 19))
    if sal.empty:
        raise SystemExit(f"no RotoGuru salaries for {season}")
    out_path = DUMPS / f"nfl-hist-{season}.json"
    dumps = json.loads(out_path.read_text()) if out_path.exists() else {}
    report_cache = {}
    for week in sorted(sal["week"].unique()):
        key = f"{season}-w{int(week):02d}"
        if key in dumps and not force:
            continue
        slate = main_slate(G, season, int(week))
        if len(slate) < 4:
            print(key, f"only {len(slate)} main-slate games; skipped", flush=True)
            continue
        t0 = season * 100 + int(week)
        pg = pg_all[pg_all["t"] < t0]
        games = G[(G["season"] < season) | ((G["season"] == season) & (G["week"] <= week))].copy()
        games.loc[(games["season"] == season) & (games["week"] == week),
                  ["home_score", "away_score"]] = np.nan
        wk_sal = sal[(sal["season"] == season) & (sal["week"] == week)]
        b = board(wk_sal, slate)
        avg = season_avg(sal, season, int(week))
        b["dk_ppg"] = [avg.get((n, t), np.nan) for n, t in zip(b["name"], b["team"])]
        if season not in report_cache:
            report_cache[season] = True
            NEWS.official_report(season, int(week), refresh=True)      # one download per season
        news = {"report": NEWS.official_report(season, int(week), refresh=False),
                "espn": {}, "now": slate["kick"].min() - pd.Timedelta(hours=2),
                "wind": {t: float(w) for r in slate.itertuples() if pd.notna(r.wind)
                         and str(r.roof).lower() in ("outdoors", "open")
                         for t, w in ((r.home_team, r.wind), (r.away_team, r.wind))}}
        try:
            b = NP.project_board(b, pg, games, slate, p, cfg["pos_eff"], news)
            pay = NP.assemble(b, slate, 0, slate["kick"].min(), key, p, cfg, props=False, keep_sim=True)
        except Exception as exc:                               # noqa: BLE001
            log.exception("%s failed: %s", key, exc)
            continue
        inner = pay.pop("_sim", None)
        if not inner or not pay.get("lineups"):
            print(key, "no ranked pool; skipped", flush=True)
            continue
        act = dict(zip(zip(wk_sal["name"], wk_sal["team"]), wk_sal["pts"]))
        pts = np.array([float(act.get((x["name"], x["team"]), 0.0)) for x in pay["players"]])
        field = np.sort(pts[inner["Fd"]].sum(axis=1))
        lines = {k: float(np.quantile(field, v)) for k, v in
                 (("win", 0.999), ("top1", 0.99), ("top10", 0.90), ("cash", 0.55))}
        import backtest as B
        rows = []
        for L in pay["lineups"]:
            sc = float(pts[L["p"]].sum())
            rows.append(B.dump_row(pay, L, sc, float(np.searchsorted(field, sc) / len(field) * 100)))
        dumps[key] = {"lines": lines, "games": int(len(slate)), "lineups": rows,
                      "players": [{"name": x["name"], "team": x["team"], "pos": x["pos"],
                                   "salary": x["salary"], "proj": x["proj"], "own": x.get("own"),
                                   "actual": float(v)} for x, v in zip(pay["players"], pts)]}
        DUMPS.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(dumps, separators=(",", ":")))
        best = max(rows, key=lambda r: r["actual"])
        print(f"{key}: {len(slate)} games, {len(rows)} lineups, pool best {best['actual']:.1f} "
              f"({best['pct']:.1f} pct), win line {lines['win']:.1f}", flush=True)
    return dumps


def main(argv=None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--weeks", help="e.g. 1-9 (default: every regular-season week)")
    ap.add_argument("--force", action="store_true", help="redo weeks already in the dump")
    a = ap.parse_args(argv)
    weeks = None
    if a.weeks:
        lo, _, hi = a.weeks.partition("-")
        weeks = range(int(lo), int(hi or lo) + 1)
    run(a.season, weeks=weeks, force=a.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
