from datetime import datetime, timezone

import lock_dispatch as LD

SLATES = [
    {"sport": "nba", "file": "data/nba_dk_classic_1.json", "locks": "2026-12-15T00:00:00+00:00"},   # 7pm ET
    {"sport": "nba", "file": "data/nba_dk_classic_2.json", "locks": "2026-12-15T00:30:00+00:00"},   # 7:30pm ET
    {"sport": "nhl", "file": "data/nhl_dk_classic_3.json", "locks": "2026-12-15T00:00:00+00:00"},
    {"sport": "nfl", "file": "data/nfl_dk_classic_4.json", "locks": "2026-12-15T01:15:00+00:00"},   # 8:15pm ET
    {"sport": "mlb", "file": "data/mlb_dk_classic_5.json", "locks": "2026-12-15T00:00:00+00:00"},
]


def at(s):
    return datetime.fromisoformat(s).astimezone(timezone.utc)


def test_lock_runs_one_per_workflow_with_largest_window():
    todo = LD.plan(SLATES, at("2026-12-14T18:12-05:00"), 45, 105)
    assert ("nba-publish.yml", {"soon": "88"}) in todo          # covers 7:00 and 7:30
    assert ("nhl-publish.yml", {"soon": "58", "draft_group": "3"}) in todo
    assert len(todo) == 2                                          # no mlb, nfl too far out


def test_nfl_lock_and_full_hours():
    assert LD.plan(SLATES, at("2026-12-14T19:12-05:00"), 45, 105) == [
        ("nfl-publish.yml", {"soon": "73", "draft_group": "4"})]
    full = LD.plan(SLATES, at("2026-12-14T15:12-05:00"), 45, 105)
    assert [w for w, i in full if not i] == ["nba-publish.yml", "nhl-publish.yml", "nfl-publish.yml"]
    assert LD.plan(SLATES, at("2026-12-14T13:12-05:00"), 45, 105) == []
