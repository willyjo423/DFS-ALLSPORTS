"""DraftKings salary exports committed to data/salaries/<sport>/ stand in for
the slate list and the board when DraftKings refuses the runner."""
import csv

import nhl_data as ND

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
