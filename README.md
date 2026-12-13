# DFS All-Sports

Projections, ownership, and lineup pools for DraftKings classic contests in
**NFL, NBA, NHL, MLB and college football**. GitHub Actions builds the boards on a
schedule, and a static page in `docs/` (served by GitHub Pages) reads them.

Each player is modeled as a distribution rather than a single number. The
slate is simulated with players correlated, and lineups are scored by how
often they win a simulated contest field, not just by projected points.

## How it fits together

```
 fetch history ──► model ──► publish board ──► docs/data/*.json ──► docs/index.html
 (once, cached)    (engine/)  (per slate,       (committed by        (static page:
                              on a schedule)     the workflow)         filter, build, export)
                                    │
                    odds, props, news, availability blended in
                                    │
                    nightly: grade against box scores and real contests
```

| Layer | Where | What it does |
|---|---|---|
| Shared engine | `engine/` | The parts that don't depend on a sport: canonical frame (`frame.py`), features, quantile model (`model.py`), correlated simulation (`simulate.py`, `*_sim.py`), ownership, MILP optimiser (`optimise.py`), lineup pool, portfolio selection, contest ROI |
| Sport declaration | `{sport}_sport.py` | Scoring, roster slots, and what a sport tells the engine about itself (`engine/spec.py`) |
| Data | `{sport}_data.py`, `{sport}_fetch.py` | The DraftKings board plus history (nflverse, MoneyPuck, ESPN, CFBD, MLB box scores), cached in `data/` |
| Market | `nhl_odds.py`, `cfb_odds.py`, `*_props.py`, `fd_props.py`, `props_match.py` | Implied team totals and player props, matched to DraftKings players |
| Publish | `{sport}_publish.py` | One slate becomes `docs/data/{sport}_dk_classic_{draft_group}.json` |
| Late news | `availability.py`, `news_watch.py`, `nhl_news.py`, `sanity.py` | Who's out, starting goalies, line changes, and pre-lock sanity checks |
| Grading | `grade_nightly.py`, `score_slates.py`, `backtest.py`, `replay_*.py` | Did the board beat its baselines, and would today's code have done better |
| Calibration | `projection_calibration.py`, `fit_ownership.py`, `props_weight.py`, `auto_settings.py` | Refit from the grades |

## Running locally

Python 3.11+.

```bash
pip install -r requirements.txt

python run_tests.py              # every test file, in parallel
python run_tests.py nhl          # only test files with "nhl" in the name
python run_tests.py -j 1 -v      # one at a time, with full output
```

The tests are plain scripts (`python test_engine.py` works on its own) and
run offline. Live DraftKings, sportsbook, and ESPN calls are stubbed inside
the tests.

To build a board by hand, run the publisher for that sport. For example:

```bash
python nhl_publish.py --help
```

## Secrets

Set these under **Settings → Secrets and variables → Actions**:

| Secret | Used by |
|---|---|
| `ODDS_API_KEY` | NHL and CFB market lines (the-odds-api). Without it the board falls back to ESPN, then to projections alone, and the page says so. |
| `CFBD_API_KEY` | College football history, schedule, and team list (collegefootballdata.com). |

## Workflows

**Scheduled:**

- **Publish:** `nfl-publish`, `nba-publish`, `nhl-publish`, `mlb-publish`, `cfb-publish`, `props-fetch`, `slate-clock`, `availability`
- **History:** `nba-fetch`, `nhl-fetch`, `mlbfetch`, `cfb-fetch`
- **Grading and calibration:** `nightly-grade`, `calibrate`, `backtest`

**Manual (run from the Actions tab):**

- **Scoring and replays:** `score`, `replay`, `hist-backtest`
- **Fitting:** `fit-ownership`, `mlb-statcast`
- **Grading:** `grade` (CFB), `mlbgrade`
- **Probes:** `verify`, `mlbverify`, `ready`, `depth`, `nhl-probe`, `news-probe`, `analysis`

**On every code change:** `tests` runs a fatal-error lint, then the full suite.

## Repository layout

```
engine/            shared modelling, simulation and optimisation
*_sport.py         per-sport declarations
*_data.py, *_fetch.py, *_publish.py, ...   per-sport pipelines
test_*.py          tests (run with run_tests.py)
data/              cached history and fitted parameters (committed on purpose,
                   since refetching takes a long time)
docs/              the GitHub Pages site and the JSON boards it reads
docs/data/archive/ every published board, by date, for grading and replay
scripts/           small helpers called from workflows
```

## NFL

`nfl_publish.py` builds the DraftKings classic boards (QB, 2 RB, 3 WR, TE,
FLEX, DST). History is nflverse's weekly player and team stats, refreshed
inside every build and cached in `data/nfl/`. The projection (`nfl_model.py`)
is volume x efficiency x the line:

- **Volume:** each player's recent share of his team's targets, carries and
  pass attempts. When a regular is out, part of his volume goes to the
  teammates still playing.
- **Efficiency:** DraftKings points per opportunity, shrunk toward the
  position average.
- **The line:** scaled by the team's implied total.

Run `python nfl_model.py` to refit it walk-forward. On 2025-26 it averages
4.50 points of error per player-game, against 4.64 for a plain recent
average. Correlations in the contest sim (`engine/nfl_sim.py`) are measured
from the same backtest.

FanDuel player props (`nfl_props.py`) are blended in before ownership and
lineups are built. Yardage ladders, receptions, passing TDs and the
touchdown-scorer markets become expected DraftKings points, which get 85-95%
of the weight; injury and depth-chart news reach the market first. Each
day's props are saved in `docs/data/props/nfl/`.

Injury reports and weather (`nfl_news.py`) are read inside every build. The
official practice report (nflverse) and ESPN's live feed set each player's
chance to play. From 2023-26 history, Questionable players play 86% as
often as a cleared player after a full Friday practice, 69% after a limited
one and 57% after none. After inactives they count as active. Wind at
kickoff (Open-Meteo, open-air stadiums) cuts quarterbacks about 1% per mph
over 10 and receivers 2% per mph over 13.

## Projection quality

`projection_audit.py` scores every graded night's lock-time projections
against the box scores. It compares them with DraftKings' season average and
with a salary line fitted on earlier nights. The nightly grade writes the
report to `docs/data/grades/projections.json` and a table to the run summary.
NFL is graded from nflverse once a week's stats are posted.

`props_gap.py` checks who was right when our model and the player props
disagreed, grouped by how far apart they were and in which direction. It also
checks whether disagreement predicted a boom. The nightly grade writes it to
`docs/data/grades/props_gap.json`. The first run (22 NBA and NHL nights) found
that the books deserve less weight, not more, when the gap is large. NBA and
NHL now use one learned props weight whatever the gap.
