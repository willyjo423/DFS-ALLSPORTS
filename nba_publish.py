"""Tonight's NBA DraftKings classic boards, published for the page.

    python nba_publish.py                 # every unlocked classic slate
    python nba_publish.py --draft-group N # one

Order of work for one slate:
  board (DraftKings) -> injuries (ESPN + DraftKings tags) -> lines (ESPN /
  DraftKings book) -> projection (nba_model, fitted coefficients) ->
  ownership (the classic formula fitted on real NBA contests) -> lineup pool.
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timedelta, timezone

import sanity as SANITY
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

import nba_data as D
import nba_fetch as F
import nba_model as M
import nba_props as PR
from availability import name_keys
from engine import nba_pool as POOL
from engine import nba_sim as SIM
from engine import ownership as OWN

log = logging.getLogger("nba_publish")
SPORT = "nba"
EASTERN = "America/New_York"
ROSTER = {"slots": POOL.SLOTS, "salary_cap": 50_000}
OUT_DK = {"O", "OUT", "IR", "SUSP", "NA"}
Q_DK = {"Q", "GTD", "QUESTIONABLE"}
STALE_GAMES = 5    # team games missed with no props/start -> not projected
P_PLAY = {"Out": 0.0, "Doubtful": 0.15, "Questionable": 0.6, "Day-To-Day": 0.75}


def _ceil(cond: float, sd: float, st) -> float:
    """90th percentile: the model's spread, blended with the books' ladder
    spread where FanDuel posts one (engine/ladder_ceiling weight)."""
    model = cond + 1.28 * sd
    msd = PR.market_sd(st) if st else None
    if not msd:
        return model
    from engine import ladder_ceiling as LC
    return LC.blend(model, cond + 1.28 * msd, "nba")


def _ordered(name) -> list:
    """name_keys, full-name spellings first, initial + surname last."""
    return sorted(name_keys(name), key=lambda k: (len(k.split()[0]) == 1, k))


def availability_same_first(a, b) -> bool:
    """Initial + surname keys match only when the full first names agree too
    (one may abbreviate the other: 'Nic' / 'Nicolas')."""
    fa = str(a or "").lower().split()[:1]
    fb = str(b or "").lower().split()[:1]
    if not fa or not fb:
        return False
    x, y = fa[0].strip("."), fb[0].strip(".")
    return x.startswith(y) or y.startswith(x)


def _espn_rep(row, inj: dict):
    """His entry in ESPN's report: same team, exact name first."""
    team = F.canon(str(row.get("team") or ""))
    return next((inj[k] for k in _ordered(row["name"]) if k in inj
                 and F.canon(str(inj[k].get("team") or "")) == team
                 and (len(k.split()[0]) > 1 or availability_same_first(inj[k].get("name"), row["name"]))), None)


def _ruled_out(rep) -> bool:
    """ESPN's note says he has been ruled out (a team announcement), not
    just a listed status that may be stale."""
    return bool(rep) and "ruled out" in str(rep.get("note") or "").lower()


def _status(row, inj: dict) -> tuple[float, str]:
    """(chance he plays, note) from the DraftKings tag and ESPN's report."""
    tag = str(row.get("dk_status") or "").upper()
    # Same team only, exact name first. The keys include first initial +
    # surname, and ESPN's report is keyed by name alone: Seth Curry out put
    # Stephen Curry out (2026-12-07, he scored 57.5), Davion Mitchell's put
    # Donovan Mitchell out 11 minutes before lock (12-18, 36.75), Keegan
    # Murray's Kris Murray (12-21, 26.75).
    rep = _espn_rep(row, inj)
    if tag in OUT_DK:
        return 0.0, f"out ({tag})"
    if rep:
        pp = P_PLAY.get(rep["status"], 1.0)
        if tag in Q_DK:
            pp = min(pp, 0.6)
        return pp, rep["status"].lower()
    if tag in Q_DK:
        return 0.6, "questionable"
    return 1.0, ""


def current_features(hist: pd.DataFrame, p: dict, day: str) -> pd.DataFrame:
    """Each player's features as of tonight: a dummy row dated today is
    appended to every player so the walk-forward feature code, which only
    ever looks backwards, produces exactly what it produced in the backtest."""
    h = M.prepare(hist)
    last = h.sort_values("date").groupby("player_id").tail(1)
    dummy = last.copy()
    for c in ("min", "pts", "fgm", "fga", "tpm", "tpa", "ftm", "fta", "reb",
              "oreb", "dreb", "ast", "tov", "stl", "blk", "pf", "fp", "use"):
        if c in dummy:
            dummy[c] = 0.0
    dummy["played"] = 0
    dummy["date"] = pd.Timestamp(day)
    dummy["game_id"] = "tonight"
    allr = pd.concat([h, dummy], ignore_index=True).sort_values(
        ["player_id", "date"]).reset_index(drop=True)
    f = M.player_history_features(allr, p)
    cur = f[f["game_id"] == "tonight"].copy()
    cur["last_team"] = last.set_index("player_id").loc[cur["player_id"], "team"].values
    cur = cur.set_index("player_id")
    cur["thin_cap"] = thin_role_cap(h, cur, day)
    return cur


THIN_TEAM_GAMES = 8     # team games this season before the cap applies
THIN_PLAYER_GAMES = 4   # games with real minutes that establish a role
THIN_MAX_SALARY = 5000  # DK prices a returning regular high; only cheap players are capped


def thin_role_cap(h: pd.DataFrame, cur: pd.DataFrame, day: str) -> pd.Series:
    """A cap on base minutes for players with no role this season (NaN = none).
    build_slate applies it to players priced at THIN_MAX_SALARY or less.

    base_min averages the games a player PLAYED, so a two-way player who
    logged 25-38 minutes in last April's tank games and has since appeared
    three times (0, 0, 5) still projected 23.7 minutes - Cormac Ryan, 12-14,
    95% projected ownership at $3,000 vs 0.28% real. Once his team has played
    THIN_TEAM_GAMES this season and he has fewer than THIN_PLAYER_GAMES with
    real minutes, base minutes are capped at the larger of his minutes per box-
    score appearance this season and last season's minutes per team game. A
    regular back from injury keeps last season's load; a fringe player does
    not inherit garbage time. Only cheap players are capped: Bradley Beal (six
    games since Oct 2025) would trip the rule, but DraftKings prices a
    returning regular like one."""
    d = pd.Timestamp(day)
    start = pd.Timestamp(year=d.year if d.month >= 8 else d.year - 1, month=8, day=1)
    prev = start - pd.DateOffset(years=1)
    h = h.assign(date=pd.to_datetime(h["date"]))
    now, last = h[(h["date"] >= start) & (h["date"] < d)], h[(h["date"] >= prev) & (h["date"] < start)]
    team_games = now.drop_duplicates(["game_id", "team"]).groupby("team").size()
    last_team_games = last.drop_duplicates(["game_id", "team"]).groupby("team").size()
    real = now[now["min"] >= 1].groupby("player_id").size()
    app_mean = now.groupby("player_id")["min"].mean()
    last_min = last.groupby("player_id")["min"].sum()
    last_tg = (last.drop_duplicates(["player_id", "team"]).assign(n=lambda x: x["team"].map(last_team_games))
               .groupby("player_id")["n"].max())
    out = pd.Series(np.nan, index=cur.index)
    for pid in cur.index:
        if team_games.get(cur.at[pid, "last_team"], 0) < THIN_TEAM_GAMES or real.get(pid, 0) >= THIN_PLAYER_GAMES:
            continue
        cap = max(float(app_mean.get(pid, 0) or 0),
                  float(last_min.get(pid, 0)) / max(float(last_tg.get(pid, 82) or 82), 1.0))
        if pd.notna(cur.at[pid, "base_min"]) and cur.at[pid, "base_min"] > cap:
            out[pid] = cap
    return out


def team_avg(hist: pd.DataFrame) -> dict:
    g = (hist.drop_duplicates(["game_id", "team"]).sort_values("date"))
    return {t: float(s["team_pts"].ewm(halflife=10).mean().iloc[-1])
            for t, s in g.groupby("team")}


BENCH_NO_PROPS_MIN = 16.0   # see "NO PROPS, SHORT MINUTES" in build_slate
BENCH_NO_PROPS_PP = 0.8


def build_slate(dg: int, starts, label: str, hist: pd.DataFrame, p: dict,
                inj: dict, lines: dict, day: str, feats: pd.DataFrame,
                lineups: dict | None = None, props: dict | None = None,
                rates: pd.DataFrame | None = None) -> dict | None:
    lineups = lineups or {}
    props = props or {}
    import props_match as PM
    prop_index = PM.build(props)
    posted = lineups.get("_teams", set())
    b = D.board(dg)
    if b.empty:
        return None
    # board -> history id, by name then team
    hist_names = (hist.sort_values("date").groupby("player_id").tail(1)
                  [["player_id", "name", "team"]])
    key_to_ids = {}
    for r in hist_names.itertuples():
        for k in name_keys(r.name):
            key_to_ids.setdefault(k, []).append((r.player_id, r.team))

    def hid(name, team):
        # Full-name keys before initial + surname ("s curry" is Stephen AND
        # Seth); a loose key only counts when it names one player.
        full = [c for k in _ordered(name) if len(k.split()[0]) > 1 for c in key_to_ids.get(k, [])]
        same = [c for c in full if c[1] == team]
        if same or full:
            return (same or full)[0][0]
        loose = [c for k in _ordered(name) for c in key_to_ids.get(k, [])]
        same = [c for c in loose if c[1] == team]
        pick = same or loose
        return pick[0][0] if len({c[0] for c in pick}) == 1 else None

    b["pid_h"] = [hid(n, t) for n, t in zip(b["name"], b["team"])]
    st = [_status(r, inj) for r in b.to_dict("records")]
    b["pp"] = [s[0] for s in st]
    b["note"] = [s[1] for s in st]
    # The NBA's lineups: role tonight, and its own inactive list.
    role, rnote = [], []
    for r in b.itertuples():
        lu = next((lineups[k] for k in _ordered(r.name) if k in lineups
                   and lineups[k]["team"] == r.team
                   and (len(k.split()[0]) > 1
                        or availability_same_first(lineups[k].get("name"), r.name))), None)
        if lu and not lu["active"]:
            b.loc[r.Index, "pp"] = 0.0
            b.loc[r.Index, "note"] = "inactive (NBA)"
        confirmed = bool(lu) and str(lu["status"]).lower() == "confirmed"
        if (lu and lu["active"] and lu["starter"] and b.loc[r.Index, "pp"] == 0
                and not str(b.loc[r.Index, "note"]).startswith("out (")
                # An expected lineup is a guess posted hours early: on
                # 2026-12-27 it still had LeBron James, Brandon Ingram and
                # Darius Garland starting after their teams ruled them out.
                and (confirmed or not _ruled_out(_espn_rep(r._asdict(), inj)))):
            # ESPN's injury feed lags: on 2026-11-30 it still had Julian
            # Champagnie out while the NBA's own lineup had him starting; we
            # projected him 0 and he scored 41.75 at 17% owned. The NBA lineup
            # is the newer source unless DraftKings itself tags him out.
            b.loc[r.Index, "pp"] = 1.0 if str(lu["status"]).lower() == "confirmed" else 0.9
            b.loc[r.Index, "note"] = "ESPN lists him out, but the NBA lineup has him starting"
        if lu and lu["starter"]:
            role.append(1)
            rnote.append(f"starting ({lu['status'].lower()})")
        elif r.team in posted:
            role.append(0)
            rnote.append("")
        else:
            role.append(np.nan)
            rnote.append("")
    b["starts"] = role
    b["role_note"] = rnote

    # Out of the rotation: a player whose team has played STALE_GAMES or more
    # games since his last appearance (G League assignment, healthy scratch,
    # long absence) is not projected off his old minutes. Cormac Ryan was
    # projected for 20 minutes off last April's tank games while in the
    # G League. He comes back in only if the NBA lists him starting or the
    # books post props on him (a returning regular gets props).
    played = hist[hist["played"] == 1]
    last_play = played.groupby("player_id")["date"].max()
    last_team = played.sort_values("date").groupby("player_id")["team"].last()
    tg = hist.drop_duplicates(["game_id", "team"])[["team", "date"]]
    tdates = {t: sorted(g["date"]) for t, g in tg.groupby("team")}
    import bisect
    def missed(pid):
        if pid is None or pid not in last_play.index:
            return None
        ds = tdates.get(last_team[pid], [])
        return len(ds) - bisect.bisect_right(ds, last_play[pid])
    b["missed"] = [missed(x) for x in b["pid_h"]]

    # Rows for the projection: every board player, plus injured men DraftKings
    # has already removed, so their minutes and usage are redistributed.
    rows = []
    teams = set(b["team"])
    for r in b.itertuples():
        rows.append({"player_id": r.pid_h, "team": r.team, "avail": int(r.pp > 0.3),
                     "board": True, "name": r.name, "starts": r.starts, "salary": r.salary})
    on_board = set(b["pid_h"].dropna())
    for info in {v["name"]: v for v in inj.values()}.values():
        if info["status"] not in ("Out", "Doubtful") or info["team"] not in teams:
            continue
        pid_ = hid(info["name"], info["team"])
        if pid_ and pid_ not in on_board:
            rows.append({"player_id": pid_, "team": info["team"], "avail": 0,
                         "board": False, "name": info["name"], "starts": np.nan})
    df = pd.DataFrame(rows)
    df = df.join(feats[["base_min", "rate", "rate_long", "use_rate", "gp_prior",
                        "absent_prev", "start_min", "bench_min", "n_start",
                        "n_bench", "thin_cap"]], on="player_id")
    thin = df["board"].astype(bool) & df["thin_cap"].notna() & (df["salary"].fillna(0) <= THIN_MAX_SALARY) & (df["base_min"] > df["thin_cap"])
    for r in df[thin].itertuples():
        log.info("thin role: %s (%s) base minutes %.1f -> %.1f", r.name, r.team, r.base_min, r.thin_cap)
    df.loc[thin, "base_min"] = df.loc[thin, "thin_cap"]
    tavg = team_avg(hist)
    df["game_id"] = "tonight"
    df["spread"] = df["team"].map(lambda t: (lines.get(t) or {}).get("spread"))
    df["total"] = df["team"].map(lambda t: (lines.get(t) or {}).get("total"))
    df["team_avg"] = df["team"].map(tavg)
    proj = M.project_rows(df, p)
    proj = proj[proj["board"]]
    by_name = proj.set_index("name")

    players = []
    for r in b.itertuples():
        row = by_name.loc[r.name] if r.name in by_name.index else None
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        has_hist = row is not None and pd.notna(row.get("gp_prior")) and row.get("gp_prior", 0) > 0
        if has_hist and pd.notna(row.get("proj")) and r.pp > 0.3:
            cond = float(row["proj"])
            mins = float(row["min_p"])
            sd = float(row["sd"])
            vac = float(row.get("vacated") or 0)
        elif r.pp > 0.3 and pd.notna(r.dk_ppg) and r.dk_ppg > 0:
            cond, mins, sd, vac = float(r.dk_ppg), None, p["sd_a"] + p["sd_b"] * float(r.dk_ppg), 0.0
        else:
            cond, mins, sd, vac = 0.0, 0.0, 0.0, 0.0
        model_cond, w_mkt, mkt_val = cond, 0.0, None
        st_ = PM.match(prop_index, r.name, r.team, canon=F.canon)
        cands = [st_] if st_ else []
        stale = (r.missed is not None and r.missed >= STALE_GAMES and not cands
                 and r.starts != 1 and cond > 0)
        if stale:
            cond, mins = 0.0, 0.0
            model_cond = 0.0
        if cands and cond > 0:
            rr = rates.loc[r.pid_h] if (rates is not None and r.pid_h in rates.index) else None
            mk = PR.market_dk(st_, rr, mins)
            if mk:
                mkt_val = mk[0]
                cond, w_mkt = PR.blend(cond, mk)
        mean = cond * r.pp
        note = "; ".join(x for x in (r.role_note, r.note) if x)
        if stale:
            note = (note + "; " if note else "") + f"no NBA game in his team's last {int(r.missed)} - not projected"

        if mkt_val is not None and abs(mkt_val - model_cond) >= max(4.0, 0.15 * model_cond):
            note = (note + "; " if note else "") + f"props {mkt_val:.1f} vs model {model_cond:.1f}"
        bump = p["usage_k"] * max(0.0, vac - p["usage_floor"])
        if bump >= 0.02 and cond > 0:
            note = (note + "; " if note else "") + f"+{bump * 100:.0f}%/min with teammates out"
        ln = lines.get(r.team) or {}
        players.append({
            "name": r.name, "pos": r.position, "elig": r.elig, "team": r.team,
            "opp": r.opponent, "pid": str(r.dk_player_id), "did": (str(getattr(r, "dk_draftable_id", "") or "") or None),
            "game": "@".join(sorted([r.team, r.opponent])),
            "start": ln.get("start"),
            "salary": int(r.salary),
            "proj": round(mean, 2), "med": round(cond, 2), "mean": round(mean, 2),
            "ceil": round(_ceil(cond, sd, st_ if cands else None), 2) if cond else 0.0,
            "ceil_model": round(cond + 1.28 * sd, 2) if cond else None,
            "ceil_props": (round(cond + 1.28 * PR.market_sd(st_), 2)
                           if cond and cands and PR.market_sd(st_) else None),
            "min": round(mins, 1) if mins else None,
            "pp": round(float(r.pp), 2),
            "status": "out" if (r.pp == 0 or stale) else "clear",
            "doubtful": bool(0 < r.pp < 0.7),
            "news": note or None,
            "implied": (round(ln["total"] / 2 - ln["spread"] / 2, 1)
                        if ln.get("total") is not None and ln.get("spread") is not None else None),
            "spread": ln.get("spread"),
            "dkppg": (round(float(r.dk_ppg), 1) if pd.notna(r.dk_ppg) else None),
            "model": round(model_cond, 2) if model_cond else None,
            "props": round(mkt_val, 2) if mkt_val is not None else None,
            "_starter": r.starts == 1,
        })
    # NO PROPS, SHORT MINUTES. The books post props on everyone with a real
    # role, so a player projected under 16 minutes with none - on a team the
    # books did cover - is a bench guy whose minutes are not his own. On the
    # lock boards of 2026-11-18..23 those players sat 21% of the time and lost
    # their role 33% (players with props at the same minutes: 7% / 20%; at
    # 16+ minutes it is 2% either way). Devin Carter (13 min, no props) sat on
    # 2026-11-24 while in 9 of the Night board's top 13 lineups. His chance of
    # playing is now discounted by that rate, which lowers his mean and his
    # place in the pool; a confirmed starter is exempt.
    covered = {x["team"] for x in players if x["props"] is not None}
    for x in players:
        st = x.pop("_starter")
        x["_was_starter"] = st
        if (x["props"] is None and x["team"] in covered and not st and x["status"] != "out"
                and x["min"] is not None and x["min"] < BENCH_NO_PROPS_MIN and x["pp"] > 0):
            x["pp"] = round(x["pp"] * BENCH_NO_PROPS_PP, 2)
            x["proj"] = x["mean"] = round(x["med"] * x["pp"], 2)
            x["doubtful"] = x["doubtful"] or x["pp"] < 0.7
            x["news"] = "; ".join(v for v in (x["news"], "no props and a bench role - sits ~1 in 5 of these nights") if v)
    # NO PROPS, PROJECTED FAR ABOVE HIS SEASON. A player the books did not
    # price, projected at 3x+ his season DraftKings average, is the model
    # reading one recent spike as a role. On the graded lock boards
    # (2026-11-18..28) those players were projected 18.1 and scored 5.0, a
    # third of them did not play (with props, the same gap is rare and holds
    # up). Devin Carter: 2.5 a game on the season, projected 17.8, flagged as
    # 60% chalk on 2026-11-30. Marked unlikely (under 50% to play), so he is
    # capped to a few lineups and sorted last; a confirmed starter is exempt.
    for x in players:
        dk = x.get("dkppg")
        if (x["props"] is None and dk is not None and x["status"] != "out" and x["pp"] > 0
                and not x.get("_was_starter") and x["proj"] and x["proj"] >= 10
                and x["proj"] >= 3.0 * max(float(dk), 0.5)):
            x["pp"] = min(x["pp"], 0.45)
            x["proj"] = x["mean"] = round(x["med"] * x["pp"], 2)
            x["doubtful"] = True
            x["news"] = "; ".join(v for v in (x["news"], f"no props and projected {x['med']:.0f} against a {float(dk):.1f} season average - role unconfirmed") if v)
    for x in players:
        x.pop("_was_starter", None)
    pl = pd.DataFrame(players)
    pool = pd.DataFrame({"position": "ALL", "salary": pl["salary"],
                         "mean": pl["mean"], "median": pl["med"],
                         "ceiling": pl["ceil"], "p_play": pl["pp"],
                         "playing": np.where(pl["status"] == "out", "out", "yes"),
                         "dkppg": pd.to_numeric(pl["dkppg"], errors="coerce"),
                         "implied": pd.to_numeric(pl["implied"], errors="coerce")})
    score = OWN.appeal(pool, classic=True).to_numpy(float)
    own = OWN._allocate(score, 8.0, OWN.CLASSIC_CONCENTRATION)
    lev = (pl["med"].rank(pct=True) - pd.Series(own).rank(pct=True)).round(3)
    for d, o, l in zip(players, own, lev):
        d["own"] = round(float(o), 5)
        d["lev"] = float(l)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sport": SPORT, "site": "dk", "kind": "classic", "draft_group": int(dg),
        "label": label,
        "locks": pd.Timestamp(starts).isoformat() if starts is not None else None,
        "field_size": 100_000, "roster": ROSTER, "players": players,
        "market": {"source": "ESPN (DraftKings lines)",
                   "teams": sum(1 for t in teams if (lines.get(t) or {}).get("total"))}
                  if any((lines.get(t) or {}).get("total") for t in teams) else None,
        "model": {k: p[k] for k in ("fill_gamma", "usage_k", "vegas_a", "blowout_b")},
        "props": {"source": "Bovada player props", "players": sum(1 for x in players if x.get("props") is not None),
                  "weight": PR.W_MARKET} if any(x.get("props") is not None for x in players) else None,
    }
    payload["lineups"] = POOL.safe_build(payload)
    try:
        OWN.chalk_adjust(payload, POOL.optimal_lineup)
    except Exception as exc:                                   # noqa: BLE001
        log.warning("chalk check failed (%s)", str(exc)[:80])
    try:
        OWN.value_tilt(payload, OWN.NBA_VALUE_TILT)
    except Exception as exc:                                   # noqa: BLE001
        log.warning("value tilt failed (%s)", str(exc)[:80])
    try:
        OWN.learned_blend(payload)
    except Exception as exc:                                   # noqa: BLE001
        log.warning("learned ownership failed (%s)", str(exc)[:80])
    # Projection calibration (engine/nba_calib.py): after ownership, which
    # models a field reading raw projections; the pool is rebuilt on the
    # calibrated numbers so lineups and sims use them.
    try:
        from engine import nba_calib as NC
        if NC.calibrate(payload):
            pool2 = POOL.safe_build(payload)
            if pool2:
                payload["lineups"] = pool2
    except Exception as exc:                                   # noqa: BLE001
        log.warning("projection calibration failed (%s)", str(exc)[:80])
    from engine import scenario_pool as SP
    SP.safe_add(payload, "nba", log)
    try:
        inner = SIM.rank_pool(payload)
        from engine import contest_roi as CR
        CR.attach(payload, inner)
        from engine import scenario_pool as SP
        SP.safe_trim(payload, log)
    except Exception as exc:                                   # noqa: BLE001
        log.warning("contest sim failed (%s); lineups published unranked", exc)
    pr = [(x["props"], x["model"]) for x in players if x.get("props") is not None and x.get("model")]
    if pr:
        d = np.array([a - b for a, b in pr])
        log.info("draft group %s: props matched %d players, props - model mean %+.1f, mean |gap| %.1f",
                 dg, len(pr), d.mean(), np.abs(d).mean())
    log.info("draft group %s: %d players, %d out, %d lineups", dg, len(players),
             sum(1 for x in players if x["status"] == "out"), len(payload["lineups"]))
    return payload


def write(payloads: list[dict], partial: bool = False) -> None:
    from pathlib import Path
    data = Path(__file__).resolve().parent / "docs" / "data"
    data.mkdir(parents=True, exist_ok=True)
    keep = set()
    for p in payloads:
        SANITY.attach(p, datetime.now(ZoneInfo("America/New_York")).date().isoformat(), log)
    for p in payloads:
        name = f"{SPORT}_dk_{p['kind']}_{p['draft_group']}.json"
        (data / name).write_text(json.dumps(p, indent=1, allow_nan=False))
        keep.add(name)
    for old in data.glob(f"{SPORT}_dk_*.json"):
        # A partial (pre-lock) run only rewrites the slate about to lock;
        # every other board stays exactly as the last full run left it.
        if old.name in keep or partial:
            continue
        when = json.loads(old.read_text()).get("generated_at", "")[:10] or "undated"
        dest = data / "archive" / when
        dest.mkdir(parents=True, exist_ok=True)
        old.replace(dest / old.name)
    listed = []
    for f in sorted(data.glob("*_dk_*.json")):
        try:
            d = json.loads(f.read_text())
        except Exception:                                      # noqa: BLE001
            continue
        listed.append({"sport": d.get("sport", "?"), "site": d.get("site", "dk"),
                       "kind": d.get("kind", "classic"), "label": d.get("label", ""),
                       "file": f"data/{f.name}", "locks": d.get("locks")})
    (data / "manifest.json").write_text(json.dumps({
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "slates": listed}, indent=1))


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft-group", type=int)
    ap.add_argument("--soon", type=int, help="only slates locking within N minutes")
    a = ap.parse_args(argv)
    OWN.use_fit("nba")
    p = M.params()
    hist = F.load()
    if hist.empty:
        log.error("no NBA history cached - run the NBA fetch workflow first")
        return 1
    sl = D.classic_slates()
    if a.draft_group:
        sl = D.slates()
        sl = sl[sl["draft_group"] == a.draft_group]
    if a.soon:
        horizon = pd.Timestamp.now(tz="UTC") + pd.Timedelta(minutes=a.soon)
        sl = sl[sl["starts"] <= horizon].head(1)
        if sl.empty:
            log.info("no slate locks within %d minutes; nothing to do", a.soon)
            return 0
    if sl.empty:
        log.error("no unlocked NBA classic slates")
        return 1
    first = pd.Timestamp(sl["starts"].min()).tz_convert(EASTERN)
    day = first.date().isoformat()
    try:
        inj = D.injuries()
    except Exception as exc:                                   # noqa: BLE001
        log.warning("ESPN injuries unavailable (%s); DraftKings tags only", exc)
        inj = {}
    try:
        lines = D.lines(day)
    except Exception as exc:                                   # noqa: BLE001
        log.error("no lines (%s) - projections without Vegas", exc)
        lines = {}
    try:
        lineups = D.starters(day)
    except Exception as exc:                                   # noqa: BLE001
        log.warning("NBA lineups not posted/readable yet (%s)", str(exc)[:60])
        lineups = {}
    feats = current_features(hist, p, day)
    props = PR.load(day)
    rates = PR.per_minute_rates(hist) if props else None
    payloads = []
    for r in sl.itertuples():
        when = pd.Timestamp(r.starts).tz_convert(EASTERN).strftime("%-I:%M%p").lower()
        # Fallback slates (RotoWire / your export: contests >= 10000) carry
        # no contest count, only a ranking number.
        count = f" · {r.contests} contests" if r.contests < 10_000 else ""
        label = f"{when}{' ' + r.suffix if r.suffix else ''}{count}"
        try:
            pay = build_slate(int(r.draft_group), r.starts, label, hist, p, inj,
                              lines, day, feats, lineups, props, rates)
        except Exception as exc:                               # noqa: BLE001
            log.exception("draft group %s failed: %s", r.draft_group, exc)
            SANITY.mark_stale("nba", r.draft_group, f"{type(exc).__name__}: {exc}", log)
            continue
        if pay:
            payloads.append(pay)
    if not payloads:
        return 1
    write(payloads, partial=bool(a.soon or a.draft_group))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
