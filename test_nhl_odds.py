"""Checks for the market-implied team totals. No network.

The parsing is checked against a payload shaped the way The Odds API
documents it; the arithmetic is checked against numbers you can verify by
hand or by intuition. The parse is the part that could be wrong about the
real feed, which is why `--probe` exists and why these fixtures are the
documented shape rather than an invented one.

    python test_nhl_odds.py
"""
from __future__ import annotations

import sys

import nhl_odds as O

FAIL = []


def ok(cond, msg):
    print(("  ok  " if cond else "FAIL  ") + msg)
    if not cond:
        FAIL.append(msg)


def near(a, b, tol=0.02):
    return abs(float(a) - float(b)) <= tol


# ------------------------------------------------------------- the maths
def test_implied_and_devig():
    ok(near(O.implied(-110), 0.5238, 1e-3), "-110 is a 52.4% chance")
    ok(near(O.implied(100), 0.5, 1e-9), "+100 is a coin flip")
    ok(near(O.implied(150), 0.4, 1e-9), "+150 is 40%")
    ok(near(O.implied(-200), 0.6667, 1e-3), "-200 is 66.7%")
    ok(O.implied(None) is None and O.implied("x") is None,
       "a missing price is None, not zero")
    # A -110 / -110 market is 104.8% before the vig comes out, 50/50 after.
    ok(near(O.devig(O.implied(-110), O.implied(-110)), 0.5, 1e-9),
       "a balanced market de-vigs to exactly 50%")
    p = O.devig(O.implied(-200), O.implied(170))
    ok(0.62 < p < 0.66, f"a -200 favourite de-vigs to about 64% ({p:.3f})")
    ok(O.devig(0.9, 0.9) is None,
       "a market summing to 180% is refused rather than normalised")


def test_split_is_consistent():
    """The solve must reproduce the inputs it was given - that is the whole
    claim being made."""
    for total, p in ((6.5, 0.50), (6.0, 0.60), (5.5, 0.70), (7.0, 0.42),
                     (6.5, 0.35)):
        h, a = O.split_total(total, p)
        ok(near(h + a, total, 1e-6),
           f"total {total} p {p:.2f}: the halves add back to the total")
        got = O.home_win_prob(h, a)
        ok(near(got, p, 0.01),
           f"total {total} p {p:.2f}: implied win prob recovered ({got:.3f})")


def test_split_is_sane():
    even = O.split_total(6.5, 0.5)
    ok(near(even[0], even[1], 1e-6), "a coin-flip game splits evenly (3.25 each)")
    fav, dog = O.split_total(6.0, 0.65)
    ok(fav > dog, "the favourite gets the larger share")
    ok(3.0 < fav < 3.8 and 2.2 < dog < 3.0,
       f"and the numbers are hockey numbers ({fav:.2f} / {dog:.2f})")
    # The thing a stack decision actually turns on: the spread between the
    # best and worst spot on a slate.
    hi = O.split_total(7.5, 0.68)[0]
    lo = O.split_total(5.5, 0.38)[0]
    ok(hi / lo > 1.6,
       f"best to worst spot spans {hi/lo:.2f}x, against the 1.35x the "
       f"projection model alone can express")
    ok(O.home_win_prob(3.25, 3.25) > 0.49
       and O.home_win_prob(3.25, 3.25) < 0.51,
       "equal means give an even game once ties are split")


def test_team_codes():
    ok(O.code_for("Colorado Avalanche") == "COL", "full names map")
    ok(O.code_for("Montréal Canadiens") == "MTL", "and accented ones")
    ok(O.code_for("St. Louis Blues") == "STL" and O.code_for("St Louis Blues") == "STL",
       "both St Louis spellings")
    ok(O.code_for("Utah Mammoth") == "UTA" and O.code_for("Arizona Coyotes") == "UTA",
       "the relocated franchise maps either way")
    ok(O.code_for("Not A Team") is None, "an unknown name is None, not a guess")
    ok(len(set(O.TEAM_CODES.values())) == 32,
       f"all 32 clubs are covered ({len(set(O.TEAM_CODES.values()))})")


# ------------------------------------------------------------- the parsing
def payload():
    """The documented v4 shape."""
    def game(gid, home, away, total, hprice, aprice):
        return {
            "id": gid, "sport_key": "icehockey_nhl", "sport_title": "NHL",
            "commence_time": "2026-10-01T23:00:00Z",
            "home_team": home, "away_team": away,
            "bookmakers": [
                {"key": "draftkings", "title": "DraftKings",
                 "last_update": "2026-10-01T18:00:00Z",
                 "markets": [
                     {"key": "totals", "last_update": "2026-10-01T18:00:00Z",
                      "outcomes": [{"name": "Over", "price": -110, "point": total},
                                   {"name": "Under", "price": -110, "point": total}]},
                     {"key": "h2h", "last_update": "2026-10-01T18:00:00Z",
                      "outcomes": [{"name": home, "price": hprice},
                                   {"name": away, "price": aprice}]}]},
                {"key": "fanduel", "title": "FanDuel",
                 "last_update": "2026-10-01T18:00:00Z",
                 "markets": [
                     {"key": "totals", "last_update": "2026-10-01T18:00:00Z",
                      "outcomes": [{"name": "Over", "price": -105, "point": total + 0.5},
                                   {"name": "Under", "price": -115, "point": total + 0.5}]},
                     {"key": "h2h", "last_update": "2026-10-01T18:00:00Z",
                      "outcomes": [{"name": home, "price": hprice - 5},
                                   {"name": away, "price": aprice + 5}]}]}],
        }
    return [
        # A shootout spot: high total, Colorado a solid favourite.
        game("g1", "Colorado Avalanche", "Chicago Blackhawks", 6.5, -190, 160),
        # A grind: low total, near coin flip.
        game("g2", "Los Angeles Kings", "Minnesota Wild", 5.0, -105, -115),
        game("g3", "Toronto Maple Leafs", "Montreal Canadiens", 6.0, -140, 120),
    ]


def test_parse():
    df = O.team_totals(payload())
    ok(len(df) == 6, f"two rows per game ({len(df)})")
    ok(set(df["team"]) == {"COL", "CHI", "LAK", "MIN", "TOR", "MTL"},
       "every team is coded")
    col = df[df["team"] == "COL"].iloc[0]
    chi = df[df["team"] == "CHI"].iloc[0]
    ok(near(col["implied_goals"] + chi["implied_goals"], col["game_total"], 0.01),
       "a game's two team totals add to its game total")
    ok(col["implied_goals"] > chi["implied_goals"],
       f"Colorado, the favourite in the high-total game, has the bigger "
       f"number ({col['implied_goals']:.2f} vs {chi['implied_goals']:.2f})")
    ok(near(col["game_total"], 6.75, 0.01),
       f"the total is the MEDIAN across books ({col['game_total']})")

    # The point of the whole exercise: does the market separate the shootout
    # spot from the grind by more than the projection model can?
    lak = df[df["team"] == "LAK"].iloc[0]
    spread = col["implied_goals"] / lak["implied_goals"]
    ok(spread > 1.25,
       f"the best spot projects {spread:.2f}x the goals of the worst, which "
       f"the 1.35x-capped opponent factor could never have said")
    ok(col["factor"] > 1.0 > lak["factor"],
       f"and the multipliers straddle one (COL x{col['factor']:.3f}, "
       f"LAK x{lak['factor']:.3f})")
    ok(df["factor"].between(*O.TEAM_TOTAL_CLIP).all(), "every factor is clipped")
    ok(near(df["is_home"].sum(), 3), "three home teams in three games")


def test_parse_survives_damage():
    """A slate where one game has no moneyline and one team is unknown."""
    p = payload()
    for bk in p[1]["bookmakers"]:
        bk["markets"] = [m for m in bk["markets"] if m["key"] != "h2h"]
    p[2]["home_team"] = "Toronto Maple Leaves"          # misspelt
    df = O.team_totals(p)
    ok(len(df) == 4, f"the unmappable game is skipped, the rest survive ({len(df)})")
    lak = df[df["team"] == "LAK"].iloc[0]
    min_ = df[df["team"] == "MIN"].iloc[0]
    ok(near(lak["implied_goals"], min_["implied_goals"], 0.01),
       "with no moneyline the total splits evenly rather than failing")
    ok("TOR" not in set(df["team"]), "and the misspelt club is absent, not wrong")


def test_no_games():
    try:
        O.team_totals([])
        ok(False, "an empty slate raises")
    except O.OddsUnavailable:
        ok(True, "an empty slate raises OddsUnavailable rather than returning junk")


def test_key_is_required():
    import os
    saved = os.environ.pop("ODDS_API_KEY", None)
    try:
        O.fetch()
        ok(False, "a missing key raises")
    except O.OddsUnavailable as exc:
        ok("ODDS_API_KEY" in str(exc),
           "a missing key explains itself and names the variable")
    except Exception:                                          # noqa: BLE001
        ok(False, "a missing key raises OddsUnavailable, not something else")
    finally:
        if saved is not None:
            os.environ["ODDS_API_KEY"] = saved


def test_only_tonights_games():
    """The feed returns every upcoming game, not tonight's.

    Unfiltered, a thirteen-game slate came back as fifty teams with Florida
    listed twice at two different totals - two games, days apart, both
    feeding the same multiplier.
    """
    import datetime as dt
    p = payload()
    p[0]["commence_time"] = "2026-10-01T23:00:00Z"   # tonight, 7pm Eastern
    p[1]["commence_time"] = "2026-10-02T02:30:00Z"   # tonight, 10:30pm Eastern
    p[2]["commence_time"] = "2026-10-02T23:00:00Z"   # TOMORROW
    day = dt.date(2026, 10, 1)

    df = O.team_totals(p, day=day)
    ok(len(df) == 4, f"only tonight's two games survive ({len(df)} rows)")
    ok(set(df["team"]) == {"COL", "CHI", "LAK", "MIN"},
       f"and they are the right four ({sorted(df['team'])})")
    ok("TOR" not in set(df["team"]), "tomorrow's game is excluded")

    # The late western start is the one a naive UTC-date filter drops.
    late = [g for g in p if g["commence_time"] == "2026-10-02T02:30:00Z"][0]
    ok(O.on_day(late, day),
       "a 10:30pm Eastern start is still tonight, though it is tomorrow in UTC")
    ok(not O.on_day(p[2], day), "and tomorrow evening is not")

    ok(not df["team"].duplicated().any(), "no club appears twice")
    ok(len(df) <= 32, "never more teams than the league has")


def test_duplicate_team_is_caught():
    """If the window ever lets two nights through, one club will appear
    twice - and averaging two different games is a quiet wrong answer."""
    p = payload()
    p[2]["home_team"] = "Colorado Avalanche"      # COL now in two games
    p[2]["away_team"] = "Nashville Predators"
    for bk in p[2]["bookmakers"]:
        for mk in bk["markets"]:
            if mk["key"] == "h2h":
                mk["outcomes"] = [{"name": "Colorado Avalanche", "price": -140},
                                  {"name": "Nashville Predators", "price": 120}]
    p[0]["commence_time"] = "2026-10-01T23:00:00Z"
    p[2]["commence_time"] = "2026-10-01T23:30:00Z"
    df = O.team_totals(p)                           # no day filter at all
    ok(not df["team"].duplicated().any(),
       "a duplicated club is collapsed rather than double-counted")
    col = df[df["team"] == "COL"].iloc[0]
    ok(near(col["game_total"], 6.75, 0.01),
       "and the EARLIEST game is the one kept")


def test_no_games_on_the_day():
    import datetime as dt
    try:
        O.team_totals(payload(), day=dt.date(2030, 1, 1))
        ok(False, "an empty night raises")
    except O.OddsUnavailable as exc:
        ok("2030-01-01" in str(exc),
           "an empty night raises and names the date it looked for")


def test_odds_cache_saves_credits_and_survives_refusal(tmp_path=None):
    import datetime as dt, tempfile
    d = tempfile.mkdtemp()
    O.CACHE_DIR = d
    calls = []
    real = O.fetch
    O.fetch = lambda key=None, markets=None: calls.append(1) or [{"id": "g"}]
    try:
        t0 = dt.datetime(2026, 11, 17, 18, tzinfo=dt.timezone.utc)
        assert O.cached_fetch("2026-11-17", now=t0) == [{"id": "g"}]
        O.cached_fetch("2026-11-17", now=t0 + dt.timedelta(hours=2))
        assert len(calls) == 1                      # cached, no credit spent

        def refuse(key=None, markets=None):
            raise O.OddsUnavailable("HTTP 401: quota")
        O.fetch = refuse
        real_espn = O.espn_fetch
        def espn_down(day=None):
            raise O.OddsUnavailable("ESPN down too")
        O.espn_fetch = espn_down
        try:
            got = O.cached_fetch("2026-11-17", now=t0 + dt.timedelta(hours=5))
        finally:
            O.espn_fetch = real_espn
        assert got == [{"id": "g"}]                 # stale line beats none
    finally:
        O.fetch = real


def test_espn_shape_feeds_team_totals():
    class R:
        status_code = 200
        def json(self):
            return {"events": [{"date": "2026-11-18T01:00Z", "competitions": [{
                "date": "2026-11-18T01:00Z",
                "competitors": [
                    {"homeAway": "home", "team": {"displayName": "Minnesota Wild"}},
                    {"homeAway": "away", "team": {"displayName": "Nashville Predators"}}],
                "odds": [{"overUnder": 6.0, "moneyline": {
                    "home": {"close": {"odds": "-210"}},
                    "away": {"close": {"odds": "+175"}}}}]}]}]}
    real = O.requests.get
    O.requests.get = lambda *a, **k: R()
    try:
        games = O.espn_fetch("2026-11-17")
    finally:
        O.requests.get = real
    t = O.team_totals(games, day="2026-11-17").set_index("team")
    assert t.loc["MIN", "implied_goals"] > t.loc["NSH", "implied_goals"]
    assert t.loc["MIN", "win_prob"] > 0.6


def test_falls_to_espn_when_quota_is_gone():
    import tempfile
    O.CACHE_DIR = tempfile.mkdtemp()
    real_f, real_e = O.fetch, O.espn_fetch
    def refuse(key=None, markets=None):
        raise O.OddsUnavailable("HTTP 401: OUT_OF_USAGE_CREDITS")
    O.fetch = refuse
    O.espn_fetch = lambda day=None: [{"id": "espn"}]
    try:
        assert O.cached_fetch("2026-11-18") == [{"id": "espn"}]
        assert O.LAST_SOURCE.startswith("ESPN")
    finally:
        O.fetch, O.espn_fetch = real_f, real_e


if __name__ == "__main__":
    for fn in (test_implied_and_devig, test_split_is_consistent,
               test_split_is_sane, test_team_codes, test_parse,
               test_parse_survives_damage, test_only_tonights_games,
               test_duplicate_team_is_caught, test_no_games_on_the_day,
               test_no_games, test_key_is_required,
               test_odds_cache_saves_credits_and_survives_refusal,
               test_espn_shape_feeds_team_totals,
               test_falls_to_espn_when_quota_is_gone):
        print("\n" + fn.__name__)
        fn()
    print("\n" + (f"{len(FAIL)} FAILURES" if FAIL else "all checks passed"))
    sys.exit(1 if FAIL else 0)
