import json
from pathlib import Path

import sanity


def board(**kw):
    p = dict(name="A", pos="SF", team="DEN", own=0.3, chalk=True, status="clear",
             model=8.0, props=19.4, min=10)
    p.update(kw)
    return {"sport": "nba", "players": [p, dict(name="B", pos="PG", team="X", own=0.05)],
            "lineups": [{"p": [0, 1]}] * 10 + [{"p": [1]}] * 2}


def test_chaney_johnson_is_flagged():
    kinds = {c["kind"] for c in sanity.check(board())}
    assert {"gap", "role", "pool"} <= kinds


def test_quiet_board_has_no_checks():
    b = board(props=8.5, min=32)
    b["lineups"] = [{"p": [0]}, {"p": [1]}]
    assert sanity.check(b) == []


def test_attach_tags_player():
    b = sanity.attach(board())
    assert b["checks"] and "chk" in b["players"][0]


def test_real_11_20_board_catches_chaney():
    f = Path("docs/data/archive/2026-11-20/nba_dk_classic_156300.json")
    if not f.exists():
        return
    names = {c["name"] for c in sanity.check(json.loads(f.read_text()))}
    assert {"Chaney Johnson", "Ajay Mitchell"} <= names


def test_cheap_player_projected_heavily_owned_is_flagged():
    """12-14: Cormac Ryan, $3,000, 95% projected (0.28% real), no warning."""
    from sanity import check
    pl = [{"name": "Cormac Ryan", "salary": 3000, "own": 0.95, "proj": 20.4, "min": 23.7, "status": "clear"},
          {"name": "Cheap But Normal", "salary": 3500, "own": 0.15, "proj": 14.0, "min": 22.0, "status": "clear"},
          {"name": "Star Chalk", "salary": 10500, "own": 0.55, "proj": 55.0, "min": 36.0, "status": "clear"}]
    for p, t in zip(pl, ("MIL", "DAL", "MIA")):
        p["team"] = t
    pl += [{"name": f"Filler {t}", "team": t, "salary": 5000, "own": 0.05, "proj": 20.0, "min": 25.0, "status": "clear"}
           for t in ("CHI", "GSW", "MEM")]
    c = check({"sport": "nba", "players": pl, "lineups": [{"p": [0, 1, 2]}], "roster": {"salary_cap": 50000}})
    flagged = {x["name"] for x in c if x["kind"] == "own"}
    assert flagged == {"Cormac Ryan"}


def test_fillin_flags_underprojected_next_man_up():
    # 2026-12-26: Chase Brown out, Samaje Perine projected 9.2 at 28% owned (scored 34.6)
    import sanity as S
    pl = [{"name": "Chase Brown", "team": "CIN", "pos": "RB", "status": "out", "dkppg": 13.3, "proj": 0, "own": 0},
          {"name": "Samaje Perine", "team": "CIN", "pos": "RB", "status": "clear", "dkppg": 5.0, "proj": 9.2, "own": 0.28, "salary": 4800},
          {"name": "Tahj Brooks", "team": "CIN", "pos": "RB", "status": "clear", "proj": 2.0, "own": 0.01, "salary": 4000}]
    c = [x for x in S.check({"sport": "nfl", "players": pl, "lineups": []}) if x["kind"] == "fillin"]
    assert len(c) == 1 and c[0]["name"] == "Samaje Perine"
    pl[1]["proj"] = 15.0                      # projected for the role: no flag
    assert not [x for x in S.check({"sport": "nfl", "players": pl, "lineups": []}) if x["kind"] == "fillin"]


if __name__ == "__main__":
    test_fillin_flags_underprojected_next_man_up()
    print("ok")
