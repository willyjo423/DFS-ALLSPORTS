"""nba_model.project_rows: a game with no betting line still projects.

2026-12-12: draft group 158234 was not published because one game's spread
came through as None, the column became object dtype and `.abs()` raised.
"""
import numpy as np
import pandas as pd

import nba_model as M


def frame(spread, total):
    rows = []
    for g, (sp, tt) in enumerate(zip(spread, total)):
        for team in ("A", "B"):
            for k in range(8):
                rows.append({"game_id": g, "team": f"{team}{g}", "gp_prior": 20,
                             "rate": 1.0, "rate_long": 1.0, "base_min": 36 - 3 * k,
                             "use_rate": 0.2, "avail": 1, "spread": sp,
                             "total": tt, "team_avg": 112.0})
    return pd.DataFrame(rows)


def test_missing_line_projects_like_no_line():
    p = M.params()
    with_line = M.project_rows(frame([None, -4.5], [None, 224.0]), p)
    nan_line = M.project_rows(frame([np.nan, -4.5], [np.nan, 224.0]), p)
    assert with_line["proj"].notna().all()
    assert np.allclose(with_line["proj"].to_numpy(), nan_line["proj"].to_numpy())


def test_every_game_without_a_line():
    out = M.project_rows(frame([None, None], [None, None]), M.params())
    assert out["proj"].notna().all() and (out["proj"] > 0).any()
