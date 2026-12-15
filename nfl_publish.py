"""This week's NFL DraftKings classic boards, published for the page.

    python nfl_publish.py                 # the busiest unlocked classic slates
    python nfl_publish.py --draft-group N # one
    python nfl_publish.py --soon 90       # only a slate locking within 90 min

One slate: board (DraftKings) -> who is out (DraftKings tags, plus regulars
missing from the board) -> projection (nfl_model: opportunity x efficiency x
the line) -> spreads (fitted residual quantiles) -> ownership (by position)
-> lineup pool, scenario lineups, contest sim.
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import nfl_data as D
import nfl_model as M
import nfl_news as NEWS
import sanity as SANITY
from availability import name_keys
from engine import lineup_pool as LP
from engine import nfl_sim as SIM
from engine import ownership as OWN
from engine import value_shrink as VS

log = logging.getLogger("nfl_publish")
SPORT = "nfl"
EASTERN = ZoneInfo("America/New_York")
DATA = Path(__file__).resolve().parent / "docs" / "data"
ROSTER = {"slots": ["QB", "RB", "RB", "WR", "WR", "WR", "TE", "FLEX", "DST"],
          "flex_positions": ["RB", "WR", "TE"], "salary_cap": 50_000,
          "min_salary_pct": 0.97}
OUT_DK = {"O", "OUT", "IR", "SUSP", "NA", "PUP", "NFI", "D"}
P_PLAY = {"Q": 0.85, "GTD": 0.85, "QUESTIONABLE": 0.85}
# Ownership demand per position: one slot each, plus the FLEX split the field
# plays (roughly 45% RB, 45% WR, 10% TE).
DEMAND = {"QB": 1.0, "RB": 2.45, "WR": 3.45, "TE": 1.1, "DST": 1.0}
# The chalk adjustment hands raised ownership back within these positions,
# so one quarterback per lineup stays one.
ROSTER["position_demand"] = {"QB": 1.0, "DST": 1.0, "TE": 1.1}
FIELD_SIZE = 100_000
# How decisively the field picks within a position (softmax temperature).
# Set so the top player at each spot lands where NFL main slates usually do
# (QB ~15-20%, RB ~35-45%, WR ~25-35%, TE/DST ~15-25%), until there are NFL
# contest exports to fit it on (fit_ownership.py).
# Missed this many of his team's games in a row: not projected, unless his
# salary says DraftKings expects him back in a starting role.
STALE_GAMES = 3
STARTER_PRICE = {"QB": 6000, "RB": 6000, "WR": 6000, "TE": 4500}
RETURNING_PP = 0.85
POS_CONCENTRATION = {"QB": 1.5, "RB": 0.6, "WR": 0.8, "TE": 1.3, "DST": 1.0}


# ------------------------------------------------------------- the week
def slate_week(games: pd.DataFrame, teams: set, now=None) -> pd.DataFrame:
    """The schedule rows for the games on this board (the next unplayed
    game of each team on it)."""
    now = now or pd.Timestamp.now(tz=EASTERN)
    g = games.copy()
    g["kick"] = pd.to_datetime(g["gameday"] + " " + g["gametime"].fillna("13:00"),
                               errors="coerce").dt.tz_localize(EASTERN, ambiguous=True,
                                                               nonexistent="shift_forward")
    g = g[(g["kick"] > now - pd.Timedelta(hours=6)) & g["home_score"].isna()]
    g = g[g["home_team"].isin(teams) | g["away_team"].isin(teams)].sort_values("kick")
    first = {}
    for r in g.itertuples():
        for t in (r.home_team, r.away_team):
            first.setdefault(t, r.game_id)
    return g[[first.get(h) == gid and first.get(a) == gid
              for gid, h, a in zip(g["game_id"], g["home_team"], g["away_team"])]]


def _first(name: str) -> str:
    return "".join(ch for ch in str(name).split(" ")[0].lower() if ch.isalpha())


def _same_first(a: str, b: str) -> bool:
    return bool(a and b) and (a.startswith(b) or b.startswith(a) or a[:3] == b[:3])


def match_history(b: pd.DataFrame, pg: pd.DataFrame) -> pd.Series:
    last = pg.sort_values("t").groupby("player_id").tail(1)
    idx: dict = {}
    for r in last.itertuples():
        for k in name_keys(r.name):
            idx.setdefault(k, []).append((r.player_id, r.team, r.position, _first(r.name)))

    def one(name, team, pos):
        # Full-name spellings first; "initial + surname" only when no full
        # name matches. On 2026-12-13 "b robinson" matched Bijan Robinson to
        # Brian Robinson (both Falcons backs): Bijan was projected from
        # Brian's games and capped as "returning after 6 missed games".
        keys = name_keys(name)
        full = {k for k in keys if len(k.split()[0]) > 1}
        c = [x for k in full for x in idx.get(k, []) if x[2] == pos]
        if c:
            same = [x for x in c if x[1] == team]
            return (same or c)[0][0]
        # Initial + surname: same team, and first names that could be the
        # same person (Nick/Nicholas, Matt/Matthew; not Dillon/David).
        first = _first(name)
        c = [x for k in keys - full for x in idx.get(k, [])
             if x[2] == pos and x[1] == team and _same_first(first, x[3])]
        return c[0][0] if c else None
    return pd.Series([one(n, t, p) for n, t, p in zip(b["name"], b["team"], b["position"])],
                     index=b.index)


def project_board(b: pd.DataFrame, pg: pd.DataFrame, games: pd.DataFrame,
                  week: pd.DataFrame, p: dict, eff: dict, news: dict | None = None) -> pd.DataFrame:
    """Projection (if he plays) for every skill player on the board.

    news (optional): {"report": official injury report, "espn": live
    statuses, "wind": {team: mph}, "now": timestamp} - see nfl_news.py."""
    imp = D.implied_totals(week).set_index("team")
    teams = set(b["team"])
    b = b.copy()
    b["hid"] = match_history(b, pg)
    tag = b["dk_status"].fillna("").astype(str).str.upper()
    b["avail"] = (~tag.isin(OUT_DK)).astype(int)
    b["pp"] = np.where(b["avail"] == 0, 0.0, tag.map(P_PLAY).fillna(1.0))
    news = news or {}
    kick = {}
    if "kick" in week:
        for r in week.itertuples():
            kick[r.home_team] = kick[r.away_team] = r.kick
    b = NEWS.apply_injuries(b, news.get("report", {}), news.get("espn", {}), kick,
                            news.get("now") or pd.Timestamp.now(tz=EASTERN))
    # Dummy "this week" rows, appended after each player's history, so the
    # same backward-looking features the backtest graded are computed now.
    T_NOW = int(pg["t"].max()) + 1
    season = int(pg["season"].max())
    this = pg[(pg["season"] == season) & pg["team"].isin(teams)]
    tg = this.drop_duplicates(["game_id", "team"]).sort_values("t")
    last_game = tg.groupby("team")["t"].max()

    # How many of his team's games this season he has missed in a row. A
    # player whose usage is months old is not this week's player: on
    # 2026-12-13 the first live board projected Aidan O'Connell (last start
    # 2025) over the Raiders' starter and Joe Mixon (last game 2024) as a
    # value play. Unless DraftKings prices him like a starter - which is what
    # a return from injury looks like - he is not projected.
    last_t = pg.groupby("player_id")["t"].max()
    team_ts = {t: sorted(g["t"]) for t, g in tg.groupby("team")}
    def missed(pid, team):
        lt = last_t.get(pid)
        ts = team_ts.get(team, [])
        return len(ts) if lt is None else sum(1 for x in ts if x > lt)
    b["missed"] = [missed(h, t) if pd.notna(h) else None
                   for h, t in zip(b["hid"], b["team"])]
    starter_price = b["position"].map(STARTER_PRICE).fillna(99_999)
    stale = b["missed"].fillna(0) >= STALE_GAMES
    b["returning"] = stale & (b["salary"] >= starter_price) & (b["avail"] == 1)
    b["stale"] = stale & ~b["returning"]
    b.loc[b["returning"], "pp"] = np.minimum(b.loc[b["returning"], "pp"], RETURNING_PP)
    sk = b[b["position"].isin(D.SKILL) & b["hid"].notna() & ~b["stale"]]
    # Regulars who played their team's last game and are not on the board,
    # or are on it but ruled out, free their volume for the rest.
    regs = this[pd.Series(M._opps(this), index=this.index) >= M.ABSENT_MIN_OPPS]
    regs = regs[regs["t"] == regs["team"].map(last_game)]
    rows = []
    on_board = dict(zip(sk["hid"], zip(sk["team"], sk["avail"], sk.index)))
    for pid, (team, av, ix) in on_board.items():
        rows.append({"player_id": pid, "team": team, "avail": int(av), "bix": ix})
    for r in regs.itertuples():
        if r.player_id not in on_board:
            rows.append({"player_id": r.player_id, "team": r.team, "avail": 0, "bix": None})
    now = pd.DataFrame(rows)
    lastrow = pg.sort_values("t").groupby("player_id").tail(1).set_index("player_id")
    dummy = lastrow.loc[now["player_id"]].reset_index()
    for c in ("attempts", "completions", "carries", "targets", "receptions", "fp"):
        if c in dummy:
            dummy[c] = 0.0
    dummy["team"] = now["team"].values
    dummy["t"] = T_NOW
    dummy["season"] = season
    dummy["week"] = int(week["week"].iloc[0]) if len(week) else 0
    dummy["game_id"] = "now_" + dummy["team"]
    F = M.features(pd.concat([pg, dummy], ignore_index=True), games, p)
    cur = F[F["t"] == T_NOW].copy()
    cur = cur.merge(now[["player_id", "team", "avail", "bix"]], on=["player_id", "team"])
    cur["implied"] = cur["team"].map(imp["implied"])
    # Back from a missed game with a real role: his group's shares come
    # from the games they played with him (M.with_returners).
    hist = F[F["t"] < T_NOW]
    cur["returning"] = M.mark_returning(cur, hist)
    cur = M.with_returners(cur, hist, p)
    cur["proj"] = M.project(cur, p, eff).to_numpy()
    cur = cur[cur["bix"].notna()]
    out = pd.Series(0.0, index=b.index)
    out.loc[cur["bix"].astype(int).to_numpy()] = cur["proj"].to_numpy()
    b["cond"] = out
    b["e_fp"] = pd.Series(cur["e_fp"].to_numpy(), index=cur["bix"].astype(int)).reindex(b.index)
    b["implied"] = b["team"].map(imp["implied"])
    b["spread"] = b["team"].map(imp["spread"])
    b["usual"] = pd.Series(cur["te_pts"].to_numpy(), index=cur["bix"].astype(int)).reindex(b.index)
    # No nflverse history (rookie, new signing): DraftKings' own season
    # average, discounted - he is on the board for a reason, but unproven.
    nohist = b["position"].isin(D.SKILL) & b["hid"].isna() & (b["avail"] == 1)
    b.loc[nohist, "cond"] = (pd.to_numeric(b.loc[nohist, "dk_ppg"], errors="coerce")
                             .fillna(0) * 0.8)
    b.loc[b["stale"], "cond"] = 0.0
    # Questionable players who play score less; wind cuts passing.
    wind = news.get("wind", {})
    b["wind"] = b["team"].map(wind)
    wf = [NEWS.wind_factor(ps, w) for ps, w in zip(b["position"], b["wind"])]
    b["cond"] = b["cond"] * b["q_eff"] * np.array(wf)
    # Defences.
    opp_imp = b["opponent"].map(imp["implied"])
    dst = b["position"] == "DST"
    b.loc[dst, "cond"] = (p["dst_a"] + p["dst_b"] * opp_imp[dst].fillna(22.0)).clip(lower=1.0)
    return b


def quantile_grid(pos: str, cond: float, cfg: dict) -> list[float]:
    if cond <= 0:
        return [0.0] * len(M.QUANTILES)
    if pos == "DST":
        q = [cond + r for r in cfg["dst_resid_q"]]
        return [round(max(v, -4.0), 2) for v in q]
    ratio = M.ratio_grid(cfg["ratio_q"].get(pos) or cfg["ratio_q"]["WR"], cond)
    q = [round(cond * r, 2) for r in ratio]
    return [max(a, b) for a, b in zip(q, [q[0]] + q[:-1])]     # non-decreasing


def ownership(players: list[dict]) -> np.ndarray:
    pl = pd.DataFrame(players)
    pool = pd.DataFrame({"position": pl["pos"], "salary": pl["salary"],
                         "mean": pl["proj"], "median": pl["med"],
                         "ceiling": pl["ceil"], "p_play": pl["pp"],
                         "playing": np.where(pl["status"] == "out", "out", "yes"),
                         "dkppg": pd.to_numeric(pl["dkppg"], errors="coerce"),
                         "implied": pd.to_numeric(pl["implied"], errors="coerce")})
    score = OWN.appeal(pool, classic=True).to_numpy(float)
    own = np.zeros(len(pl))
    for pos, want in DEMAND.items():
        m = (pl["pos"] == pos).to_numpy() & (pl["status"] != "out").to_numpy()
        if m.sum():
            own[m] = OWN._allocate(score[m], want, POS_CONCENTRATION.get(pos, OWN.CLASSIC_CONCENTRATION))
    return own


_PROPS: dict | None = None
_NEWS_CACHE: dict = {}


def _news(week: pd.DataFrame) -> dict:
    """Injury report, ESPN statuses and wind for this board (nfl_news.py).
    Each source is read once per run; any that fails is left out."""
    out = {"now": pd.Timestamp.now(tz=EASTERN)}
    if not len(week):
        return out
    season, wk = int(week["season"].iloc[0]), int(week["week"].iloc[0])
    try:
        if ("report", season, wk) not in _NEWS_CACHE:
            _NEWS_CACHE[("report", season, wk)] = NEWS.official_report(season, wk)
        out["report"] = _NEWS_CACHE[("report", season, wk)]
        if "espn" not in _NEWS_CACHE:
            _NEWS_CACHE["espn"] = NEWS.espn_statuses()
        out["espn"] = _NEWS_CACHE["espn"]
        wind = {}
        for r in week.itertuples():
            k = ("wind", r.game_id)
            if k not in _NEWS_CACHE:
                _NEWS_CACHE[k] = NEWS.wind_forecast(week[week["game_id"] == r.game_id])
            wind.update(_NEWS_CACHE[k])
        out["wind"] = wind
        log.info("news: %d on the injury report, %d ESPN statuses, wind for %d teams%s",
                 len(out["report"]), len(out["espn"]), len(wind),
                 (" (" + ", ".join(f"{t} {w:.0f}mph" for t, w in sorted(wind.items()) if w >= 12) + ")")
                 if any(w >= 12 for w in wind.values()) else "")
    except Exception as exc:                                   # noqa: BLE001
        log.warning("NFL news not applied (%s)", str(exc)[:80])
    return out


def _blend_props(players: list[dict]) -> int:
    """FanDuel player props into the projections (nfl_props.py), fetched
    once per run. A failure leaves the model's projections as they were."""
    global _PROPS
    try:
        import nfl_props
        if _PROPS is None:
            _PROPS = nfl_props.load()
        return nfl_props.apply(players, _PROPS, M.QUANTILES)
    except Exception as exc:                                   # noqa: BLE001
        log.warning("NFL props not applied (%s)", str(exc)[:80])
        return 0


def build_slate(dg: int, starts, label: str, pg, games, p, cfg) -> dict | None:
    b = D.board(dg)
    if b.empty or not D.is_classic_board(b):
        log.info("draft group %s is not an NFL classic board; skipped", dg)
        return None
    teams = set(b["team"])
    week = slate_week(games, teams)
    if week.empty:
        log.warning("draft group %s: no unplayed schedule rows for %s", dg, sorted(teams))
    b = project_board(b, pg, games, week, p, cfg["pos_eff"], _news(week))
    return assemble(b, week, dg, starts, label, p, cfg)


def assemble(b: pd.DataFrame, week: pd.DataFrame, dg: int, starts, label: str, p, cfg,
             props: bool = True, keep_sim: bool = False) -> dict:
    """A projected board (project_board) into the published payload: quantile
    grids, props, ownership, lineup pool and contest sim. Shared by the live
    build and the historical backtest (nfl_hist_backtest.py)."""
    kick = {}
    for r in week.itertuples():
        for t in (r.home_team, r.away_team):
            kick[t] = (r.kick.tz_convert("UTC").strftime("%Y-%m-%dT%H:%MZ"),
                       f"{r.away_team}@{r.home_team}")
    players = []
    for r in b.itertuples():
        cond = float(r.cond or 0)
        out = r.avail == 0 or cond <= 0
        q = quantile_grid(r.position, 0.0 if out else cond, cfg)
        pp = float(r.pp)
        news = []
        tag = str(r.dk_status or "")
        if tag:
            news.append(f"DraftKings: {tag}")
        if getattr(r, "inj_note", None):
            news.append(str(r.inj_note))
        if pd.notna(getattr(r, "wind", np.nan)) and NEWS.wind_factor(r.position, r.wind) < 1:
            news.append(f"wind {r.wind:.0f} mph: x{NEWS.wind_factor(r.position, r.wind):.2f}")
        if r.position in D.SKILL and pd.isna(r.hid):
            news.append("no NFL history found - DraftKings average used")
        if r.stale:
            news.append(f"has not played in his team's last {int(r.missed)} games - not projected")
        elif r.returning:
            news.append(f"returning after {int(r.missed)} missed games (priced as a starter)")
        st, game = kick.get(r.team, (None, "@".join(sorted([r.team, r.opponent]))))
        players.append({
            "name": r.name, "pos": r.position, "elig": r.elig, "team": r.team,
            "opp": r.opponent, "pid": str(r.dk_player_id),
            "did": (str(getattr(r, "dk_draftable_id", "") or "") or None),
            "game": game, "start": st, "salary": int(r.salary),
            "q": q, "med": q[2], "ceil": q[4],
            "proj": round(cond * pp, 2) if not out else 0.0,
            "mean": round(cond * pp, 2) if not out else 0.0,
            "pp": round(pp, 2), "status": "out" if out else "clear",
            "doubtful": bool(0 < pp < 0.7), "news": "; ".join(news) or None,
            "implied": (round(float(r.implied), 1) if pd.notna(r.implied) else None),
            "spread": (float(r.spread) if pd.notna(r.spread) else None),
            "dkppg": (round(float(r.dk_ppg), 1) if pd.notna(r.dk_ppg) else None),
            "avg": (round(float(r.e_fp), 1) if pd.notna(r.e_fp) else None),
            "value": round(cond * pp / (r.salary / 1000), 2) if r.salary and not out else 0.0,
        })
    n_props = _blend_props(players) if props else 0
    VS.shrink(players, SPORT, log)
    own = ownership(players)
    for x, o in zip(players, own):
        x["own"] = round(float(o), 5)
    med = pd.Series([x["proj"] for x in players])
    lev = (med.rank(pct=True) - pd.Series(own).rank(pct=True)).round(3)
    for x, lv in zip(players, lev):
        x["lev"] = float(lv)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sport": SPORT, "site": "dk", "kind": "classic", "draft_group": int(dg),
        "label": label,
        "locks": pd.Timestamp(starts).isoformat() if starts is not None else None,
        "field_size": FIELD_SIZE, "quantiles": M.QUANTILES, "roster": ROSTER,
        "players": players,
        "market": ({"source": "nflverse closing lines", "teams": int(b["implied"].notna().sum() and
                    b.loc[b["implied"].notna(), "team"].nunique())}
                   if b["implied"].notna().any() else None),
        "props": {"source": "FanDuel", "players": n_props} if n_props else None,
        "model": {"eval": cfg.get("eval"), "params": {k: p[k] for k in
                  ("halflife", "shrink_opps", "vacated_fill", "vegas_a", "recent_w")}},
    }
    payload["lineups"] = LP.safe_build(payload)
    try:
        OWN.chalk_adjust(payload, lambda pl: LP.optimal_lineup(pl, ROSTER))
    except Exception as exc:                                   # noqa: BLE001
        log.warning("chalk check failed (%s)", str(exc)[:80])
    from engine import scenario_pool as SP
    SP.safe_add(payload, SPORT, log)
    try:
        inner = SIM.rank_pool(payload)
        from engine import contest_roi as CR
        CR.attach(payload, inner)
        SP.safe_trim(payload, log)
        if keep_sim:
            payload["_sim"] = inner          # the backtest scores the simulated field
    except Exception as exc:                                   # noqa: BLE001
        log.warning("contest sim failed (%s); lineups published unranked", exc)
    log.info("draft group %s: %d players, %d out, %d lineups", dg, len(players),
             sum(1 for x in players if x["status"] == "out"), len(payload["lineups"]))
    return payload


def write(payloads: list[dict], partial: bool = False) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    keep = set()
    today = datetime.now(EASTERN).date().isoformat()
    for p in payloads:
        try:
            SANITY.attach(p, today, log)
        except Exception as exc:                               # noqa: BLE001
            log.warning("sanity checks failed (%s)", str(exc)[:80])
        name = f"{SPORT}_dk_{p['kind']}_{p['draft_group']}.json"
        (DATA / name).write_text(json.dumps(p, indent=1, allow_nan=False))
        keep.add(name)
    for old in DATA.glob(f"{SPORT}_dk_*.json"):
        if old.name in keep or partial:
            continue
        when = json.loads(old.read_text()).get("generated_at", "")[:10] or "undated"
        dest = DATA / "archive" / when
        dest.mkdir(parents=True, exist_ok=True)
        old.replace(dest / old.name)
    listed = []
    for f in sorted(DATA.glob("*_dk_*.json")):
        try:
            d = json.loads(f.read_text())
        except Exception:                                      # noqa: BLE001
            continue
        listed.append({"sport": d.get("sport", "?"), "site": d.get("site", "dk"),
                       "kind": d.get("kind", "classic"), "label": d.get("label", ""),
                       "file": f"data/{f.name}", "locks": d.get("locks")})
    (DATA / "manifest.json").write_text(json.dumps({
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "slates": listed}, indent=1))


def slate_label(starts, suffix: str, n_games: int) -> str:
    t = pd.Timestamp(starts).tz_convert(EASTERN)
    when = t.strftime("%a %-I:%M%p").replace(":00", "").lower()
    return f"{suffix.strip('() ') or 'Main'} · {when} · {n_games} games"


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft-group", type=int)
    ap.add_argument("--soon", type=int, help="only a slate locking within N minutes")
    ap.add_argument("--slates", type=int, default=3)
    ap.add_argument("--no-refresh", action="store_true",
                    help="use the cached nflverse history as-is")
    a = ap.parse_args(argv)
    OWN.use_fit("nfl")
    cfg = json.loads(M.PARAMS_PATH.read_text())
    p = M.params()
    P, _, G = D.load(refresh_current=not a.no_refresh)
    pg = D.player_games(P)
    sl = D.classic_slates(top=a.slates)
    if a.draft_group:
        sl = D.slates()
        sl = sl[sl["draft_group"] == a.draft_group]
    if a.soon:
        horizon = pd.Timestamp.now(tz="UTC") + pd.Timedelta(minutes=a.soon)
        sl = sl[sl["starts"] <= horizon].head(1)
        if sl.empty:
            log.info("no NFL slate locks within %d minutes; nothing to do", a.soon)
            return 0
    if sl.empty:
        log.error("no unlocked NFL classic slates")
        return 1
    payloads = []
    for r in sl.itertuples():
        if len(payloads) >= a.slates:
            break
        try:
            pay = build_slate(int(r.draft_group), r.starts, "", pg, G, p, cfg)
        except Exception as exc:                               # noqa: BLE001
            log.exception("draft group %s failed: %s", r.draft_group, exc)
            continue
        if pay:
            if any(q["draft_group"] == pay["draft_group"] for q in payloads):
                continue
            n_games = len({x["game"] for x in pay["players"]})
            pay["label"] = slate_label(r.starts, r.suffix, n_games)
            payloads.append(pay)
    if not payloads:
        log.error("no NFL slate was published")
        return 1
    write(payloads, partial=bool(a.soon or a.draft_group))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
