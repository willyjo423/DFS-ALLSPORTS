"""late_pass: what counts as news, and which lock it waits for."""
import json
from datetime import datetime, timezone

import late_pass as L


def test_changes():
    o = {"nba_snapshot": {"A": 0, "B": 3}, "nba_lineups_snapshot": {"MIL": [False, ["x", "y"], []]}}
    n = {"nba_snapshot": {"A": 3, "B": 3}, "nba_lineups_snapshot": {"MIL": [True, ["x", "z"], ["q"]]}}
    got = L.changes("nba", o, n)
    assert "A 0->3" in got and "MIL lineup confirmed" in got and any("inactive" in g for g in got)
    assert L.changes("nba", o, o) == []
    assert all("unreadable" in g for g in L.changes("nba", {}, o))


def test_next_lock(tmp_path, monkeypatch):
    man = {"slates": [
        {"sport": "nhl", "file": "data/nhl_dk_classic_1.json", "locks": "2026-12-16T00:00:00+00:00"},
        {"sport": "nhl", "file": "data/nhl_dk_classic_2.json", "locks": "2026-12-16T01:00:00+00:00"},
        {"sport": "nba", "file": "data/nba_dk_classic_3.json", "locks": "2026-12-16T00:30:00+00:00"}]}
    (tmp_path / "docs" / "data").mkdir(parents=True)
    (tmp_path / "docs" / "data" / "manifest.json").write_text(json.dumps(man))
    monkeypatch.chdir(tmp_path)
    now = datetime(2026, 12, 15, 23, 0, tzinfo=timezone.utc)
    assert L.next_lock("nhl", 105, now).hour == 0
    assert L.next_lock("nhl", 130, now, "2").hour == 1 and L.next_lock("nhl", 105, now, "2") is None
    assert L.next_lock("nhl", 30, now) is None          # too close to wait for
