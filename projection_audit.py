"""How good are the published projections? Every sport, every graded night.

For each night with final box scores (data/actuals), every player on that
night's archived lock-time boards is matched to what he actually scored.
The published projection is then compared with what it has to beat:

  dkppg    DraftKings' own season average for the player
  salary   a straight line through salary, fitted on earlier nights only
  blend    the walk-forward stack this file fits (see `blend_fit`)

Reported per sport and position: MAE, correlation with the actual score,
bias (actual minus projection), and the share of the night's top scorers
the projection had in its own top group ("hit").

    python projection_audit.py              # every sport with actuals
    python projection_audit.py --sport nba --rows out.csv.gz
"""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import grade_nightly as GN

ROOT = Path(__file__).resolve().parent
ACT = ROOT / "data" / "actuals"
ARCH = ROOT / "docs" / "data" / "archive"
FEATS = ["proj", "med", "mean", "ceil", "dkppg", "props", "model", "own", "pp",
         "implied", "spread", "min", "toi", "pptoi", "line", "ppu"]


def boards(sport: str, day: str) -> list[dict]:
    """Every archived board for `sport` locking on `day` (Eastern)."""
    out = []
    d0 = date.fromisoformat(day)
    for folder in (d0 - timedelta(days=1), d0, d0 + timedelta(days=1)):
        for f in (ARCH / folder.isoformat()).glob(f"{sport}_dk_classic_*.json"):
            try:
                b = json.loads(f.read_text())
                on = datetime.fromisoformat(b["locks"]).astimezone(GN.ET).date().isoformat()
            except Exception:                                   # noqa: BLE001
                continue
            if on == day:
                out.append(b)
    for f in (ROOT / "docs" / "data").glob(f"{sport}_dk_classic_*.json"):   # not yet archived
        try:
            b = json.loads(f.read_text())
            if datetime.fromisoformat(b["locks"]).astimezone(GN.ET).date().isoformat() == day:
                out.append(b)
        except Exception:                                       # noqa: BLE001
            continue
    return out


NFL_REFRESH = False


def nfl_actuals() -> dict[str, dict]:
    """{Eastern game date: {"name key|team": {"dk": points}}} from nflverse
    weekly stats (data/nfl), for every NFL board date. Skill players only:
    team defences are not graded here."""
    import nfl_data as D
    P, _, G = D.load(refresh_current=NFL_REFRESH)
    pg = D.player_games(P).merge(G[["game_id", "gameday"]], on="game_id", how="left")
    out: dict = {}
    for r in pg.itertuples():
        if isinstance(r.gameday, str):
            out.setdefault(r.gameday, {})[f"{GN.key(r.name)}|{r.team}"] = {"dk": float(r.fp)}
    return out


def nfl_days() -> list[str]:
    days = set()
    for f in list(ARCH.glob("*/nfl_dk_classic_*.json")) + list((ROOT / "docs" / "data").glob("nfl_dk_classic_*.json")):
        try:
            b = json.loads(f.read_text())
            days.add(datetime.fromisoformat(b["locks"]).astimezone(GN.ET).date().isoformat())
        except Exception:                                       # noqa: BLE001
            continue
    return sorted(days)


def _actual(sport: str, p: dict, act: dict):
    if sport == "nfl":
        return act.get(f"{GN.key(p['name'])}|{p.get('team')}")
    if sport == "mlb":                         # {"name": points}
        v = act.get(GN.key(p["name"]))
        return None if v is None else {"dk": float(v)}
    return GN.match(sport, p, act)


def _nights(sport: str):
    """(day, actuals) for every night that can be graded."""
    if sport == "nfl":
        acts = nfl_actuals()
        for day in nfl_days():
            if acts.get(day):
                yield day, acts[day]
        return
    # dated nightly files only (college actuals are kept by week; that
    # sport is graded in projection_calibration.py)
    for f in sorted((ACT / sport).glob("20??-??-??.json")):
        yield f.stem, json.loads(f.read_text())


def rows(sport: str) -> pd.DataFrame:
    out, goalie_days = [], set()
    for day, act in _nights(sport):
        if not act or not isinstance(act, dict):
            continue
        if any(isinstance(v, dict) and "started" in v for v in act.values()):
            goalie_days.add(day)
        seen = {}
        # newest board wins when a player sits on several slates
        for b in sorted(boards(sport, day), key=lambda b: b.get("generated_at", "")):
            for p in b.get("players", []):
                if not p.get("salary"):
                    continue
                seen[(p["name"], p.get("team"))] = p
        for p in seen.values():
            hit = _actual(sport, p, act)
            if hit is None:
                continue
            r = {"sport": sport, "day": day, "name": p["name"], "team": p.get("team"),
                 "pos": p.get("pos"), "salary": p["salary"], "status": p.get("status"),
                 "actual": float(hit.get("dk") or 0.0),
                 "act_min": hit.get("min", hit.get("toi"))}
            for k in FEATS:
                v = p.get(k)
                r[k] = v if isinstance(v, (int, float)) and not isinstance(v, bool) else (
                    v if k == "line" else np.nan)
            if r["proj"] is None or (isinstance(r["proj"], float) and np.isnan(r["proj"])):
                r["proj"] = p.get("med")
            out.append(r)
    df = pd.DataFrame(out)
    if len(df) and "pos" in df:
        # NHL actuals before Nov 23 came from skater-only history (a goalie
        # there is a skater row worth 0): grade goalies only on nights whose
        # file carries goalie starts.
        if sport == "nhl":
            df = df[(df["pos"] != "G") | df["day"].isin(goalie_days)]
    if len(df):
        df["proj"] = pd.to_numeric(df["proj"], errors="coerce")
    return df


def blend_fit(tr: pd.DataFrame, cols: list[str]):
    """Least squares of actual on [1, cols], ridge-shrunk toward 'proj'."""
    X = np.column_stack([np.ones(len(tr))] + [tr[c].fillna(0).to_numpy(float) for c in cols])
    y = tr["actual"].to_numpy(float)
    lam = 5.0 * len(tr) / 1000.0
    prior = np.zeros(X.shape[1])
    if "proj" in cols:
        prior[1 + cols.index("proj")] = 1.0
    A = X.T @ X + lam * np.eye(X.shape[1])
    A[0, 0] -= lam                                   # no shrink on intercept
    return np.linalg.solve(A, X.T @ y + lam * prior)


def blend_pred(te: pd.DataFrame, cols: list[str], k) -> np.ndarray:
    X = np.column_stack([np.ones(len(te))] + [te[c].fillna(0).to_numpy(float) for c in cols])
    return X @ k


def walk_forward(df: pd.DataFrame, cols: list[str], min_days: int = 7, by_pos=True) -> pd.Series:
    """Predict each night from a fit on every earlier night only."""
    pred = pd.Series(np.nan, index=df.index)
    days = sorted(df["day"].unique())
    for d in days[min_days:]:
        tr, te = df[df["day"] < d], df[df["day"] == d]
        groups = te.groupby("pos") if by_pos else [(None, te)]
        for pos, g in groups:
            t = tr[tr["pos"] == pos] if by_pos else tr
            if len(t) < 150:
                t = tr
            k = blend_fit(t, cols)
            pred.loc[g.index] = blend_pred(g, cols, k)
    return pred


def score(df: pd.DataFrame, col: str) -> dict:
    d = df.dropna(subset=[col])
    if len(d) < 30:
        return {}
    e = d["actual"] - d[col]
    hits = []
    for _, g in d.groupby("day"):
        n = max(3, len(g) // 10)
        top = set(g.nlargest(n, "actual").index)
        hits.append(len(top & set(g.nlargest(n, col).index)) / n)
    return {"n": len(d), "mae": round(float(e.abs().mean()), 3),
            "corr": round(float(np.corrcoef(d[col], d["actual"])[0, 1]), 3),
            "bias": round(float(e.mean()), 2), "hit": round(float(np.mean(hits)), 3)}


def audit(sport: str, df: pd.DataFrame) -> dict:
    # Only players the board expected to play: the page hides the rest.
    df = df[(df["status"] != "out") & (df["proj"] > 0)].copy()
    df["sal_k"] = df["salary"] / 1000.0
    df["salary_line"] = walk_forward(df, ["sal_k"])
    have = [c for c in ["proj", "sal_k", "dkppg", "props", "model", "own"]
            if df[c].notna().mean() > 0.5]
    df["blend"] = walk_forward(df, have)
    graded = df.dropna(subset=["blend"])
    rep = {"sport": sport, "nights": int(df["day"].nunique()),
           "graded_nights": int(graded["day"].nunique()), "blend_inputs": have, "all": {}, "pos": {}}
    for c in ["proj", "dkppg", "salary_line", "props", "model", "blend"]:
        s = score(graded, c)
        if s:
            rep["all"][c] = s
    for pos, g in graded.groupby("pos"):
        rep["pos"][pos] = {c: score(g, c) for c in ["proj", "dkppg", "salary_line", "blend"] if score(g, c)}
    # Bias by projection size: where the projection is systematically off.
    graded["bucket"] = pd.qcut(graded["proj"], 5, duplicates="drop")
    rep["by_proj"] = {str(k): {"n": len(g), "proj": round(g["proj"].mean(), 2),
                               "actual": round(g["actual"].mean(), 2)}
                      for k, g in graded.groupby("bucket", observed=True)}
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sport", action="append")
    ap.add_argument("--rows", help="write the matched rows here (csv.gz)")
    ap.add_argument("--out", help="write the per-sport report here (json)")
    ap.add_argument("--refresh-nfl", action="store_true",
                    help="refetch this season's nflverse stats first")
    a = ap.parse_args(argv)
    global NFL_REFRESH
    NFL_REFRESH = a.refresh_nfl
    reports = {}
    sports = a.sport or [s.name for s in sorted(ACT.iterdir()) if s.is_dir()] + ["nfl"]
    allrows = []
    for s in sports:
        df = rows(s)
        if df.empty:
            print(f"{s}: no matched rows")
            continue
        allrows.append(df)
        try:
            reports[s] = audit(s, df)
        except Exception as exc:                               # noqa: BLE001
            print(f"{s}: not enough graded nights yet ({exc})")
            continue
        print(json.dumps(reports[s], indent=1, default=str))
    if a.out:
        Path(a.out).write_text(json.dumps({"updated": datetime.now().astimezone().isoformat(timespec="minutes"),
                                           "sports": reports}, indent=1, default=str) + "\n")
    if a.rows and allrows:
        pd.concat(allrows).to_csv(a.rows, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
