"""NFL: scoring, the projection's volume logic, and a legal end-to-end board.

Offline: the committed nflverse cache (data/nfl) stands in for the download
and a synthetic board for DraftKings.
"""
import collections

import numpy as np
import pandas as pd

import nfl_data as D
import nfl_model as M
import nfl_publish as NP


def test_dk_points_match_the_rules():
    row = pd.DataFrame([{"passing_yards": 310, "passing_tds": 2, "passing_interceptions": 1,
                         "rushing_yards": 20, "rushing_tds": 0, "receptions": 0,
                         "receiving_yards": 0, "receiving_tds": 0}])
    # 12.4 + 8 - 1 + 3 (300 bonus) + 2
    assert abs(D.dk_points(row).iloc[0] - 24.4) < 1e-9
    wr = pd.DataFrame([{"receptions": 8, "receiving_yards": 104, "receiving_tds": 1,
                        "receiving_fumbles_lost": 1}])
    # 8 + 10.4 + 6 + 3 (100 bonus) - 1
    assert abs(D.dk_points(wr).iloc[0] - 26.4) < 1e-9


def test_points_allowed_tiers():
    got = D.points_allowed_score([0, 3, 7, 14, 21, 28, 35, 50]).tolist()
    assert got == [10, 7, 4, 1, 0, -1, -4, -4]


def _team(avail_wr1=1, qbs=((1, 35.0), (1, 2.0))):
    rows = []
    for k, (av, att) in enumerate(qbs):
        rows.append(dict(player_id=f"qb{k}", position="QB", e_attempts=att, e_targets=0,
                         e_carries=2, avail=av))
    for k, tg in enumerate((9.0, 6.0, 3.0)):
        rows.append(dict(player_id=f"wr{k}", position="WR", e_attempts=0, e_targets=tg,
                         e_carries=0, avail=avail_wr1 if k == 0 else 1))
    df = pd.DataFrame(rows)
    df["game_id"], df["team"] = "g", "A"
    df["te_targets"], df["te_carries"], df["te_attempts"], df["te_pts"] = 30.0, 25.0, 35.0, 22.0
    df["fp_prior"], df["opps_prior"], df["implied"] = 0.0, 0.0, 22.0
    df["e_fp"] = 10.0
    return df


def test_an_absent_receiver_frees_targets_for_the_rest():
    p = dict(M.DEFAULTS, vacated_fill=0.5, recent_w=0.0)
    eff = {"QB": 0.5, "WR": 1.7}
    full = M.project(_team(), p, eff)
    short = M.project(_team(avail_wr1=0), p, eff)
    assert short.iloc[2] == 0                       # he is out
    assert short.iloc[3] > full.iloc[3] and short.iloc[4] > full.iloc[4]


def test_only_one_quarterback_throws():
    p = dict(M.DEFAULTS, recent_w=0.0)
    eff = {"QB": 0.5, "WR": 1.7}
    pr = M.project(_team(), p, eff)
    assert pr.iloc[0] > 5 * pr.iloc[1]
    # The starter out: the backup inherits the attempts.
    pr2 = M.project(_team(qbs=((0, 35.0), (1, 2.0))), p, eff)
    assert pr2.iloc[0] == 0 and pr2.iloc[1] > 0.8 * pr.iloc[0]


def test_slate_week_is_each_teams_next_game():
    g = pd.DataFrame({"game_id": ["a", "b", "c"], "gameday": ["2026-12-13", "2026-12-13", "2026-12-20"],
                      "gametime": ["13:00", "13:00", "13:00"], "home_team": ["X", "Y", "X"],
                      "away_team": ["Z", "W", "Y"], "home_score": [np.nan] * 3})
    now = pd.Timestamp("2026-12-13 09:00", tz="America/New_York")
    assert NP.slate_week(g, {"X", "Y", "Z", "W"}, now)["game_id"].tolist() == ["a", "b"]


def test_quantile_grids_are_ordered():
    import json
    cfg = json.loads(M.PARAMS_PATH.read_text())
    for pos in ("QB", "RB", "WR", "TE", "DST"):
        for cond in (2.0, 8.0, 15.0, 30.0):
            q = NP.quantile_grid(pos, cond, cfg)
            assert all(a <= b + 1e-9 for a, b in zip(q, q[1:])), (pos, cond, q)


# ~265 passing yards, ~1.9 passing TDs, a little rushing: about 20 DK points.
QB_PROPS = {"PY": [(225, 0.72), (250, 0.58), (275, 0.42), (300, 0.27)],
            "PTD": [(1, 0.86), (2, 0.55), (3, 0.22)],
            "RY": [(15, 0.5)], "INT": [(1, 0.5)], "TD": [(1, 0.12)]}


def test_props_pull_the_projection_toward_the_market():
    import nfl_props
    mk = nfl_props.CP.market_dk(QB_PROPS, "QB")
    assert 17 < mk["dk"] < 24, mk
    qs = M.QUANTILES
    rows = [{"name": "Joe Test", "team": "CIN", "pos": "QB", "salary": 6000, "pp": 0.85,
             "status": "clear", "proj": 0.85 * 12.0, "mean": 0.85 * 12.0,
             "q": [5.0, 8.0, 11.5, 15.0, 19.0, 22.0], "med": 11.5, "ceil": 19.0},
            {"name": "Nobody", "team": "CIN", "pos": "WR", "salary": 4000, "pp": 1.0,
             "status": "clear", "proj": 8.0, "q": [1, 3, 7, 11, 15, 18], "med": 7, "ceil": 15}]
    assert nfl_props.apply(rows, {"Joe Test|": QB_PROPS}, qs) == 1
    qb = rows[0]
    assert qb["model"] == 12.0 and qb["props"] == mk["dk"]
    cond = qb["proj"] / 0.85                 # chance to play applied after the blend
    assert mk["dk"] * 0.8 < cond < mk["dk"] * 1.01
    assert all(a <= b for a, b in zip(qb["q"], qb["q"][1:]))
    assert qb["ceil"] == qb["q"][4] and rows[1]["proj"] == 8.0 and "props" not in rows[1]


def test_team_shares_cannot_exceed_the_whole_team():
    # A returning starter (recent share 0.7) and his fill-in (0.7): together
    # they cannot both get 70% of the carries.
    base = {"game_id": "g", "team": "KC", "t": 202615, "position": "RB", "avail": 1,
            "te_targets": 30.0, "te_carries": 25.0, "te_attempts": 34.0, "e_targets": 1.0,
            "e_attempts": 0.0, "fp_prior": 100.0, "opps_prior": 120.0, "te_pts": 24.0,
            "implied": 24.0, "e_fp": 12.0}
    rows = pd.DataFrame([dict(base, player_id="a", e_carries=17.5),
                         dict(base, player_id="b", e_carries=17.5)])
    p = dict(M.params(), share_norm_down=1.0, share_norm_up=0.0)
    off = M.project(rows, dict(p, share_norm_down=0.0), {"RB": 0.8})
    on = M.project(rows, p, {"RB": 0.8})
    # carries scaled by 1/1.4 (targets were not over-allocated)
    assert on.iloc[0] < off.iloc[0] * 0.85


def test_history_match_prefers_the_full_name():
    pg = pd.DataFrame({"player_id": ["bijan", "brian"], "name": ["Bijan Robinson", "Brian Robinson"],
                       "team": ["ATL", "ATL"], "position": ["RB", "RB"], "t": [202613, 202607]})
    b = pd.DataFrame({"name": ["Bijan Robinson", "Brian Robinson Jr.", "Dillon Bell", "Nick Singleton"],
                      "team": ["ATL", "ATL", "CLE", "TEN"], "position": ["RB", "RB", "WR", "RB"]})
    pg = pd.concat([pg, pd.DataFrame({"player_id": ["dbell", "nsing"], "name": ["David Bell", "Nicholas Singleton"],
                                      "team": ["CLE", "TEN"], "position": ["WR", "RB"], "t": [202412, 202613]})])
    got = [None if pd.isna(x) else x for x in NP.match_history(b, pg)]
    assert got == ["bijan", "brian", None, "nsing"], got


def test_injury_report_sets_the_chance_to_play():
    import nfl_news as NEWS
    b = pd.DataFrame({"name": ["Out Guy", "Q Limited", "Q Espn", "Clear", "Dk Q"],
                      "team": ["DET"] * 5, "position": ["RB", "RB", "WR", "WR", "TE"],
                      "hid": ["a", "b", "c", "d", "e"], "avail": [1, 1, 1, 1, 1],
                      "pp": [1.0, 1.0, 1.0, 1.0, 0.85]})
    report = {"a": ("out", "dnp"), "b": ("questionable", "limited")}
    espn = {"q espn": "questionable"}
    kick = {"DET": pd.Timestamp("2026-12-13 13:00", tz=NP.EASTERN)}
    early = NEWS.apply_injuries(b, report, espn, kick, pd.Timestamp("2026-12-13 09:00", tz=NP.EASTERN))
    assert early["avail"].tolist() == [0, 1, 1, 1, 1]
    assert early["pp"].tolist() == [0.0, NEWS.Q_PLAY["limited"], NEWS.Q_PLAY["none"], 1.0, NEWS.Q_PLAY["none"]]
    assert early["q_eff"].tolist() == [1.0, NEWS.Q_EFF, NEWS.Q_EFF, 1.0, NEWS.Q_EFF]
    late = NEWS.apply_injuries(b, report, espn, kick, pd.Timestamp("2026-12-13 11:45", tz=NP.EASTERN))
    assert late["pp"].tolist() == [0.0, 0.97, 0.97, 1.0, 0.97]


def test_wind_cuts_passing_not_running():
    import nfl_news as NEWS
    assert NEWS.wind_factor("QB", 8) == 1.0 and NEWS.wind_factor("WR", 12) == 1.0
    assert abs(NEWS.wind_factor("QB", 20) - 0.90) < 1e-9
    assert abs(NEWS.wind_factor("WR", 18) - 0.90) < 1e-9
    assert NEWS.wind_factor("RB", 30) == 1.0 and NEWS.wind_factor("QB", 60) == 0.75
    k = pd.Timestamp("2026-12-13 13:00", tz=NP.EASTERN)
    week = pd.DataFrame({"game_id": ["g1", "g2"], "home_team": ["BUF", "DET"], "away_team": ["NE", "GB"],
                         "roof": ["outdoors", "dome"], "stadium_id": ["BUF00", "DET00"], "kick": [k, k]})
    hours = pd.date_range("2026-12-13 00:00", periods=48, freq="h")
    fake = {"hourly": {"time": [h.strftime("%Y-%m-%dT%H:%M") for h in hours],
                       "wind_speed_10m": [20.0 if 18 <= h.hour <= 20 else 5.0 for h in hours]}}
    w = NEWS.wind_forecast(week, fetch=lambda url: fake)
    assert w == {"BUF": 20.0, "NE": 20.0}          # dome skipped; kickoff 18:00 UTC

def test_a_synthetic_board_publishes_legal_lineups(tmp_path):
    P, T, G = D.load()
    pg = D.player_games(P)
    wk = G[(G["season"] == 2026) & (G["week"] == 14) & (G["gameday"] == "2026-12-13")
           & (G["gametime"] < "14:00")].head(4)
    teams = set(wk["home_team"]) | set(wk["away_team"])
    opp = {**dict(zip(wk["home_team"], wk["away_team"])),
           **dict(zip(wk["away_team"], wk["home_team"]))}
    last = pg[pg["season"] == 2026].sort_values("t").groupby("player_id").tail(1)
    last = last[last["team"].isin(teams) & (last["t"] >= 202610)]
    rows = [{"dk_player_id": str(1000 + i), "dk_draftable_id": "", "name": r.name,
             "position": r.position, "team": r.team, "opponent": opp[r.team],
             "dk_ppg": np.nan, "disabled": False, "dk_status": ""}
            for i, r in enumerate(last.itertuples())]
    rows += [{"dk_player_id": str(9000 + i), "dk_draftable_id": "", "name": f"{t} DST",
              "position": "DST", "team": t, "opponent": opp[t], "dk_ppg": np.nan,
              "disabled": False, "dk_status": ""} for i, t in enumerate(sorted(teams))]
    b = pd.DataFrame(rows)
    avg = pg.sort_values("t").groupby("name")["fp"].apply(lambda s: s.tail(6).mean())
    base = {"QB": 4800, "RB": 4000, "WR": 3000, "TE": 2500, "DST": 2600}
    b["salary"] = [int(min(9800, base[p] + 230 * max(avg.get(n, 0) - 4, 0)) / 100) * 100
                   for n, p in zip(b["name"], b["position"])]
    b["elig"] = b["position"].map(D.eligibility)

    from engine import cfb_sim  # noqa: F401  (import check only)
    from engine import scenario_pool as SP
    old = (D.board, SP.N_SCENARIOS, NP.SIM.rank_pool, NP._PROPS, NP._news)
    D.board = lambda dg: b.copy()
    NP._news = lambda week: {"report": {}, "espn": {}, "wind": {},
                             "now": pd.Timestamp("2026-12-13 04:00", tz=NP.EASTERN)}
    qb = max(b.loc[b["position"] == "QB", "name"], key=lambda n: avg.get(n, 0))
    NP._PROPS = {f"{qb}|": QB_PROPS}       # no network: one QB with a market
    SP.N_SCENARIOS = 20
    rank = NP.SIM.rank_pool
    NP.SIM.rank_pool = lambda payload: rank(payload, sims=1500, field=1000)
    try:
        import json
        cfg = json.loads(M.PARAMS_PATH.read_text())
        pay = NP.build_slate(1, pd.Timestamp("2026-12-13T18:00Z"), "test", pg, G,
                             M.params(), cfg)
    finally:
        D.board, SP.N_SCENARIOS, NP.SIM.rank_pool, NP._PROPS, NP._news = old

    pl, R = pay["players"], pay["roster"]
    hit = [p for p in pl if p["name"] == qb]
    assert hit and hit[0].get("props") and pay["props"]["players"] == 1
    assert len(pay["lineups"]) >= 10
    for L in pay["lineups"]:
        ps = [pl[i] for i in L["p"]]
        c = collections.Counter(p["pos"] for p in ps)
        assert len(ps) == 9 and len(set(L["p"])) == 9
        assert sum(p["salary"] for p in ps) <= R["salary_cap"]
        assert c["QB"] == 1 and c["DST"] == 1 and c["TE"] >= 1
        assert c["RB"] >= 2 and c["WR"] >= 3 and c["RB"] + c["WR"] + c["TE"] == 7
        dst = next(p for p in ps if p["pos"] == "DST")
        assert not any(p["team"] == dst["opp"] for p in ps if p["pos"] != "DST")
    tot = collections.Counter()
    for p in pl:
        tot[p["pos"]] += p["own"]
    for pos in ("QB", "DST", "TE"):          # one slot each (TE + its FLEX share)
        assert abs(tot[pos] - NP.DEMAND[pos]) < 0.02, (pos, tot[pos])
    # Backs and receivers share the FLEX, so only their sum is fixed.
    assert abs(tot["RB"] + tot["WR"] - NP.DEMAND["RB"] - NP.DEMAND["WR"]) < 0.02
    assert any("top1" in L for L in pay["lineups"])
    stars = [p for p in pl if p["pos"] != "DST" and p["proj"] >= 15]
    assert stars and all(p["ceil"] < 3 * p["med"] for p in stars)


def test_hist_backtest_parse_and_slate():
    import nfl_hist_backtest as H
    html = ("<pre>Week;Year;GID;Name;Pos;Team;h/a;Oppt;DK points;DK salary\n"
            "10;2025;1523;Allen, Josh;QB;buf;a;mia;28.56;8200\n"
            "10;2025;7001;Buffalo Defense;Def;buf;a;mia;9;3100\n"
            "10;2025;1600;St. Brown, Amon-Ra;WR;det;h;was;0;8500\n</pre>")
    r = H.parse(html, 2025, 10)
    assert [x["name"] for x in r] == ["Josh Allen", "Buffalo Defense", "Amon-Ra St. Brown"]
    assert r[1]["pos"] == "DST" and r[2]["team"] == "DET" and r[0]["salary"] == 8200
    assert H.parse("<html>nothing here</html>", 2025, 10) == []
    g = pd.DataFrame({"season": 2025, "week": 10, "game_type": "REG",
                      "gameday": ["2025-11-09"] * 4 + ["2025-11-06", "2025-11-10"],
                      "gametime": ["09:30", "13:00", "16:25", "20:20", "20:15", "20:15"],
                      "home_team": list("ABCDEF"), "away_team": list("GHIJKL")})
    assert list(H.main_slate(g, 2025, 10)["home_team"]) == ["B", "C"]
