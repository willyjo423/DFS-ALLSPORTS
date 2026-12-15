import pandas as pd

from engine import value_shrink as VS


def _players(n=40):
    pl = [{"name": f"P{i}", "pos": "WR", "salary": 4000 + 200 * i, "proj": 8.0 + 0.4 * i, "med": 8.0,
           "q": [1.0, 4.0, 8.0, 12.0, 20.0], "status": "clear"} for i in range(n)]
    pl[0].update(proj=30.0, med=28.0)            # $4,000 smash: the outlier
    pl[1].update(salary=9000, proj=60.0)         # expensive outlier: never shrunk
    return pl


def test_shrinks_only_cheap_top_value_nfl():
    pl = _players()
    n = VS.shrink(pl, "nfl")
    assert n >= 1 and pl[0]["proj"] == 24.0 and pl[0]["q"][2] == 6.4 and pl[0]["shrunk"] == 0.8
    assert pl[1]["proj"] == 60.0 and "shrunk" not in pl[1]


def test_other_sports_untouched():
    pl = _players()
    assert VS.shrink(pl, "nba") == 0 and pl[0]["proj"] == 30.0


def test_frame_version_nhl():
    pool = pd.DataFrame([{"name": p["name"], "position": "C", "salary": p["salary"], "median": p["proj"],
                          "mean": p["proj"], "q50": p["proj"]} for p in _players()])
    assert VS.shrink_frame(pool, "nhl", ["q50"]) >= 1
    assert round(pool.loc[0, "median"], 2) == 26.4 and pool.loc[1, "median"] == 60.0
