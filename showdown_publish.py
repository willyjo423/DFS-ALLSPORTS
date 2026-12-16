"""Publish DraftKings Showdown (Captain mode) boards for NBA and NFL.

    python showdown_publish.py --sport nfl            # every unlocked showdown
    python showdown_publish.py --sport nba --soon 105 # only those locking soon

Runs after the sport's classic build in the same workflow: projections come
from the classic boards just written (engine/showdown.py). A full run
archives showdown boards that have locked; a --soon run only rewrites.
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import re
import time
import zlib
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

import nhl_data as ND
from engine import showdown as SD

log = logging.getLogger("showdown_publish")
DATA = Path(__file__).resolve().parent / "docs" / "data"
ET = ZoneInfo("America/New_York")
SKIP = "Tiers|Pick|Snake|Arcade|Best Ball|Points|Classic"
MAX_BOARDS = 6
MAX_FETCH = 8
MIN_CONTESTS = 3
MIN_MATCH = 0.70


def _slates(sport: str) -> pd.DataFrame:
    if sport == "nba":
        import nba_data as D
        s, classic = D.slates(), {D.CLASSIC}
    else:
        import nfl_data as D
        s, classic = D.slates(), {D.CLASSIC_GAME_TYPE}
    now = pd.Timestamp.now(tz="UTC")
    s = s[s["starts"].notna() & (s["starts"] > now) & ~s["game_type"].isin(classic)]
    s = s[~s["suffix"].str.contains(SKIP, case=False, na=False)]
    return s.sort_values(["starts", "contests"], ascending=[True, False])


def _classic_players(sport: str) -> tuple[list[dict], list | None]:
    boards = []
    for f in DATA.glob(f"{sport}_dk_classic_*.json"):
        try:
            boards.append(json.loads(f.read_text()))
        except Exception:                                      # noqa: BLE001
            continue
    boards.sort(key=lambda b: b.get("generated_at", ""), reverse=True)
    qs = next((b.get("quantiles") for b in boards if b.get("quantiles")), None)
    return [p for b in boards for p in b.get("players") or []], qs


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--sport", choices=("nba", "nfl"), required=True)
    ap.add_argument("--soon", type=int)
    a = ap.parse_args(argv)
    classic, qs = _classic_players(a.sport)
    if not classic:
        log.warning("no %s classic board to project from; no showdowns", a.sport)
        return 0
    keep, games = set(), set()
    horizon = pd.Timestamp.now(tz="UTC") + pd.Timedelta(minutes=a.soon or 10 ** 6)

    def build(dg, sd, starts, suffix=""):
        game = sd["game"].iloc[0]
        if game in games:
            return                         # one board per game: the busiest, listed first
        players, hit = SD.attach_projections(sd, classic)
        if hit < MIN_MATCH * len(players):
            log.warning("showdown %s %s: only %d of %d players on a classic board - skipped",
                        dg, game, hit, len(players))
            return
        t = pd.Timestamp(starts).tz_convert(ET)
        label = f"Showdown · {game} · {t.strftime('%a %-I:%M%p').lower()}" + (f" · {suffix}" if suffix else "")
        pay = SD.payload(a.sport, dg, starts, label, players, qs)
        if not pay:
            return
        name = f"{a.sport}_dk_showdown_{dg}.json"
        (DATA / name).write_text(json.dumps(pay, indent=1, allow_nan=False))
        keep.add(name)
        games.add(game)
        log.info("showdown %s %s: %d players, %d lineups, best proj %.1f", dg, game,
                 len(players), len(pay["lineups"]), pay["lineups"][0]["proj"])

    # Showdown salary exports committed to data/salaries/<sport>/ (see
    # nhl_data.UPLOADS) come first: they need nothing from DraftKings.
    for f in sorted((ND.UPLOADS / a.sport).glob("*.csv")):
        raw = f.read_bytes()
        try:
            sd = SD.parse_salaries(raw)
        except Exception:                                      # noqa: BLE001
            continue                                           # a classic export
        info = pd.read_csv(io.BytesIO(raw), dtype=str)["Game Info"].astype(str).str.extract(ND._GAME)
        starts = pd.to_datetime(info[2] + " " + info[3].str.replace(" ", ""), format="%m/%d/%Y %I:%M%p",
                                errors="coerce").min()
        if pd.isna(starts):
            continue
        starts = starts.tz_localize("America/New_York").tz_convert("UTC")
        if not (pd.Timestamp.now(tz="UTC") < starts <= horizon):
            continue
        m = re.search(r"(\d{6,9})", f.stem)
        build(int(m.group(1)) if m else 900_000_000 + zlib.crc32(raw) % 99_999_999, sd, starts)
    try:
        sl = _slates(a.sport)
    except Exception as exc:                                   # noqa: BLE001
        log.warning("no DraftKings slate list (%s)", str(exc)[:80])
        sl = pd.DataFrame(columns=["draft_group", "starts", "suffix", "contests"])
    sl = sl[sl["starts"] <= horizon]
    # DraftKings rate-limits by IP (403s), so this run asks for few files:
    # the busiest candidate per start time, at most MAX_FETCH, spaced out.
    sl = sl[sl["contests"] >= MIN_CONTESTS].drop_duplicates(["starts", "suffix"])
    fetched = 0
    for r in sl.itertuples():
        if len(keep) >= MAX_BOARDS or fetched >= MAX_FETCH:
            break
        dg = int(r.draft_group)
        if fetched:
            time.sleep(2.0)
        fetched += 1
        try:
            raw = ND._get(ND.DK_SALARY_CSV.replace("contestTypeId={ct}&", "").format(dg=dg))
            sd = SD.parse_salaries(raw)
        except Exception as exc:                               # noqa: BLE001
            if "403" in str(exc):
                log.warning("DraftKings refused (403) - stopping here, try again later")
                break
            log.info("draft group %s: not a showdown board (%s)", dg, str(exc)[:70])
            continue
        build(dg, sd, r.starts, r.suffix)
    if not a.soon:
        now = datetime.now().astimezone()
        for old in DATA.glob(f"{a.sport}_dk_showdown_*.json"):
            if old.name in keep:
                continue
            try:
                d = json.loads(old.read_text())
                locked = d.get("locks") and pd.Timestamp(d["locks"]) <= pd.Timestamp(now)
            except Exception:                                  # noqa: BLE001
                d, locked = {}, True
            if locked:
                dest = DATA / "archive" / ((d.get("generated_at") or "undated")[:10])
                dest.mkdir(parents=True, exist_ok=True)
                old.replace(dest / old.name)
    try:
        import manifest
        manifest.main([])
    except Exception as exc:                                   # noqa: BLE001
        log.warning("manifest not rebuilt here (%s)", str(exc)[:60])
    log.info("%d %s showdown board(s) written", len(keep), a.sport)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
