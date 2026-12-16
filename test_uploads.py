"""DraftKings salary exports committed to data/salaries/<sport>/ stand in for
the slate list and the board when DraftKings refuses the runner."""
import csv

import pandas as pd

import nhl_data as ND
import rotowire as RW

HEAD = ["Position", "Name + ID", "Name", "ID", "Roster Position", "Salary", "Game Info", "TeamAbbrev",
        "AvgPointsPerGame"]


def _write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(HEAD)
        w.writerows(rows)


def test_classic_export_becomes_a_slate_and_board(tmp_path, monkeypatch):
    monkeypatch.setattr(ND, "UPLOADS", tmp_path)
    monkeypatch.setattr(ND, "PUBLISHED", tmp_path / "none")
    monkeypatch.setattr(RW, "slates", lambda sport: [])
    monkeypatch.setattr(RW, "board", lambda dg, sport=None: None)
    (tmp_path / "nba").mkdir()
    _write(tmp_path / "nba" / "DKSalaries_161234.csv", [
        ["PG", "A (1)", "Guard One", "4001", "PG/G/UTIL", "9000", "BOS@NYK 12/20/2030 07:30PM ET", "BOS", "40.1"],
        ["C", "B (2)", "Big Two", "4002", "C/UTIL", "8000", "BOS@NYK 12/20/2030 07:30PM ET", "NYK", "38"],
        ["SF", "C (3)", "Wing Three", "4003", "SF/F/UTIL", "5000", "LAL@DEN 12/20/2030 10:00PM ET", "DEN", "20"],
    ])
    _write(tmp_path / "nba" / "DKSalaries.csv", [
        ["PG", "A (1)", "Guard One", "5001", "CPT", "13500", "BOS@NYK 12/20/2030 07:30PM ET", "BOS", "40.1"],
    ])                                                   # a showdown export: not a classic slate
    s = ND.published_slates("nba", 70)
    assert list(s["draft_group"]) == [161234]
    assert str(s["starts"].iloc[0]) == "2030-12-21 00:30:00+00:00"   # 7:30pm ET, earliest game
    b = ND.published_board(161234)
    assert list(b["dk_draftable_id"]) == ["4001", "4002", "4003"]
    assert list(b["opponent"]) == ["NYK", "BOS", "LAL"]
    assert b["salary"].tolist() == [9000, 8000, 5000]


def test_rotowire_slates_and_board(monkeypatch):
    """RotoWire's slate list + export feed give DraftKings' draft group and
    upload ids; its player list gives salary, positions, teams, injury."""
    feeds = {
        "slate-list.php": {"slates": [
            {"slateID": 1, "contestType": "Classic", "slateName": "All", "startDate": "2030-12-16 19:00:00",
             "defaultSlate": True, "games": [1, 2]},
            {"slateID": 2, "contestType": "Showdown", "slateName": "A @ B", "startDate": "2030-12-16 19:00:00",
             "games": [1]}]},
        "player-csv-data.php": {"players": [
            {"SiteSlateID": "158376", "PlayerContestID": "45353282", "SitePlayerID": "33049", "RotoPlayerID": "3014"},
            {"SiteSlateID": "158376", "PlayerContestID": "45353283", "SitePlayerID": "33050", "RotoPlayerID": "3015"}]},
        "players.php": [
            {"rwID": 3014, "firstName": "Stephen", "lastName": "Curry", "pos": ["PG", "G", "UTIL"],
             "team": {"abbr": "GS"}, "opponent": {"team": "NO"}, "salary": 9000, "injuryStatus": "OUT",
             "stats": {"avgFpts": {"season": "45.5"}}},
            {"rwID": 3015, "firstName": "Draymond", "lastName": "Green", "pos": ["PF", "C", "F", "UTIL"],
             "team": {"abbr": "GS"}, "opponent": {"team": "NO"}, "salary": 6000, "injuryStatus": None},
            {"rwID": 9999, "firstName": "No", "lastName": "Id", "pos": ["C"], "team": {"abbr": "NO"},
             "opponent": {"team": "GS"}, "salary": 3000}],
    }
    monkeypatch.setattr(RW, "_get", lambda sport, path, **kw: feeds[path])
    monkeypatch.setattr(RW, "_SLATES", {})
    monkeypatch.setattr(RW, "_BY_DG", {})
    s = RW.slates("nba")
    assert [x["draft_group"] for x in s] == [158376]
    assert s[0]["starts"] == pd.Timestamp("2030-12-17 00:00", tz="UTC")
    b = RW.board(158376)
    assert list(b["dk_draftable_id"]) == ["45353282", "45353283"]
    assert list(b["position"]) == ["PG", "PF/C"]
    assert list(b["team"]) == ["GSW", "GSW"] and list(b["opponent"]) == ["NOP", "NOP"]
    assert list(b["dk_status"]) == ["O", ""]
