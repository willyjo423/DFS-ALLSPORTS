"""miss_audit: wrong OUT, unmatched name, and a big score missing from the pick."""
import miss_audit as M


def board():
    P = [{"name": "Chase Brown", "team": "CIN", "pos": "RB", "status": "out", "dkppg": 13.3, "proj": 0},
         {"name": "Samaje Perine", "team": "CIN", "pos": "RB", "status": "clear", "dkppg": 5.0, "proj": 9.2},
         {"name": "Joe Burrow", "team": "CIN", "pos": "QB", "status": "out", "proj": 0, "news": "out"},
         {"name": "Ja'Marr Chase", "team": "CIN", "pos": "WR", "status": "clear", "proj": 20.0},
         {"name": "Tee Higgins", "team": "CIN", "pos": "WR", "status": "clear", "proj": 14.0}]
    L = [{"p": [3, 4], "proj": 34.0}, {"p": [1, 4], "proj": 23.2}]
    return {"sport": "nfl", "label": "t", "players": P, "lineups": L}


def test_findings():
    act = {"CIN|samajeperine": 34.6, "CIN|joeburrow": 21.5, "CIN|teehiggins": 10.0}
    r = M.audit_board("nfl", board(), act)
    kinds = {(f["kind"], f["name"]) for f in r["findings"]}
    assert ("status", "Joe Burrow") in kinds                 # out but played
    assert ("nomatch", "Ja'Marr Chase") in kinds              # projected, no line
    assert ("boom", "Samaje Perine") in kinds                 # top score, not in the pick
    boom = next(f for f in r["findings"] if f["kind"] == "boom")
    assert "Chase Brown" in boom["msg"]


def test_pick_follows_late_rule():
    # mirrors docs/index.html lateMin: NFL keeps the top lineup's QB, the most
    # late players up to 3; NBA needs 2 late players
    b = board()
    for i, p in enumerate(b["players"]):
        p["start"] = "2026-12-27T01:00:00+00:00" if i == 1 else "2026-12-26T21:30:00+00:00"
    b["players"][4]["pos"] = "QB"                             # both lineups share QB Higgins
    assert M.se_pick("nfl", b) == [1, 4]                      # 1 late player, same QB
    assert M.se_pick("nba", b) == [3, 4]                      # nobody has 2 late: top projection


if __name__ == "__main__":
    test_findings()
    test_pick_follows_late_rule()
    print("ok")
