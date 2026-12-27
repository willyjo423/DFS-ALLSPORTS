"""NFL DraftKings projections: opportunity x efficiency x the betting market.

For each skill player:

  volume    team plays of each kind (targets, carries, pass attempts), from
            the team's own recent games
  share     his recent share of each, renormalised over who is actually
            playing - the volume of an injured starter goes to the players
            left, in proportion to the roles they already had
  per-opp   his DraftKings points per opportunity, shrunk toward his
            position's average until he has enough of them to trust
  market    scaled by the team's implied total against its usual scoring

Defences: points from the opponent's implied total, fitted on history.

Spreads come from the walk-forward residuals by position (see `fit`), so a
running back's 90th percentile is what running backs projected like him
actually reached, not a normal curve.

    python nfl_model.py            # walk-forward backtest + write params
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

import nfl_data as D

log = logging.getLogger("nfl_model")
HERE = Path(__file__).resolve().parent
PARAMS_PATH = HERE / "data" / "nfl_model.json"
QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9, 0.97]

DEFAULTS = {
    "halflife": 4.0,        # games, for a player's own usage and efficiency
    "team_halflife": 6.0,   # games, for team volume and scoring
    "shrink_opps": 40.0,    # pseudo-opportunities at the position average
    "vacated_fill": 0.85,   # share of an absent player's volume redistributed
    "vegas_a": 0.9,         # exponent on implied / usual points
    "recent_w": 0.0,        # weight on his plain recent DK average
    "share_norm_down": 1.0,  # team target/carry shares over 100%: scale down fully
    "share_norm_up": 0.25,   # ... under 100%: a quarter of the way up
    "rb_next_up": 0.85,      # absent back's carries/targets to the top available back
    "dst_a": 12.4, "dst_b": -0.26,   # DST pts = a + b * opponent implied
}
# Points per opportunity counts targets at 1.6x a carry for backs, which is
# about what a target is worth in PPR; quarterbacks count attempts + carries.
# A missing player only frees volume if he had a real role.
ABSENT_MIN_OPPS = 8.0
TARGET_WEIGHT = {"QB": 1.0, "RB": 1.6, "WR": 1.0, "TE": 1.0}


def params() -> dict:
    p = dict(DEFAULTS)
    if PARAMS_PATH.exists():
        p.update(json.loads(PARAMS_PATH.read_text()).get("params", {}))
    return p


# ------------------------------------------------------------- features
def _opps(df: pd.DataFrame) -> pd.Series:
    tw = df["position"].map(TARGET_WEIGHT).fillna(1.0)
    qb = df["position"].eq("QB")
    return np.where(qb, df["attempts"] + df["carries"], df["carries"] + tw * df["targets"])


def team_games(pg: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Team-game volume and points scored, oldest first."""
    t = (pg.groupby(["game_id", "team", "t"], as_index=False)
           [["targets", "carries", "attempts"]].sum())
    pts = {}
    for r in games.dropna(subset=["home_score"]).itertuples():
        pts[(r.game_id, r.home_team)] = r.home_score
        pts[(r.game_id, r.away_team)] = r.away_score
    t["pts"] = [pts.get((g, tm), np.nan) for g, tm in zip(t["game_id"], t["team"])]
    return t.sort_values("t").reset_index(drop=True)


def _ewm_prior(df, by, cols, halflife):
    """EWM of each column over a group's PREVIOUS rows (never the row itself)."""
    out = pd.DataFrame(index=df.index)
    g = df.groupby(by, sort=False)
    for c in cols:
        out[c] = g[c].transform(lambda s: s.shift(1).ewm(halflife=halflife,
                                                         ignore_na=True).mean())
    return out


def features(pg: pd.DataFrame, games: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Per player-game, everything known BEFORE that game."""
    df = pg.copy()
    df["opps"] = _opps(df)
    df = df.sort_values(["player_id", "t"])
    e = _ewm_prior(df, "player_id", ["targets", "carries", "attempts", "fp", "opps"],
                   p["halflife"])
    for c in e:
        df["e_" + c] = e[c]
    df["n_prior"] = df.groupby("player_id").cumcount()
    df["opps_prior"] = df.groupby("player_id")["opps"].cumsum() - df["opps"]
    df["fp_prior"] = df.groupby("player_id")["fp"].cumsum() - df["fp"]

    tg = team_games(df, games)
    te = _ewm_prior(tg, "team", ["targets", "carries", "attempts", "pts"],
                    p["team_halflife"])
    for c in te:
        tg["te_" + c] = te[c]
    df = df.merge(tg[["game_id", "team"] + [c for c in tg if c.startswith("te_")]],
                  on=["game_id", "team"], how="left")
    return df


RETURN_MIN_GAMES = 2      # shared games needed before a "with him" share is trusted
# Missed his team's last game = returning. A 3-game window scored 0.006
# better in the 2025-26 backtest (noise), but on the 2026-12-13 board it cut
# backs whose roles had grown since the games they shared with the returner
# (Jonah Coleman 15.5 -> 11.8, props 16.3); the props blend covers the rest.
RETURN_WINDOW = 1
GROUP = {"RB": "RB", "WR": "REC", "TE": "REC"}


RETURN_MIN_OPPS = ABSENT_MIN_OPPS   # 4 and 5 scored worse in the 2025-26 backtest


def mark_returning(rows: pd.DataFrame, hist: pd.DataFrame, window: int = RETURN_WINDOW,
                   min_opps: float = RETURN_MIN_OPPS) -> pd.Series:
    """True for an available back or receiver with a real role (EWM opps)
    who missed any of his team's last `window` games before this one."""
    played = set(zip(hist["player_id"], hist["t"]))
    team_ts = {t: sorted(set(g["t"])) for t, g in hist.groupby("team")}
    out = pd.Series(False, index=rows.index)
    cand = rows[rows["avail"].eq(1) & rows["position"].isin(list(GROUP))
                & (rows["e_opps"] >= min_opps)]
    for r in cand.itertuples():
        ts = [x for x in team_ts.get(r.team, []) if x < r.t][-window:]
        out[r.Index] = any((r.player_id, x) not in played for x in ts)
    return out


def with_returners(rows: pd.DataFrame, hist: pd.DataFrame, p: dict) -> pd.DataFrame:
    """A regular back from a missed game takes his role back, and the players
    who filled it go back to theirs: for teammates in his group (backs with a
    back, receivers with a receiver), shares come from the games they played
    WITH him, not from the recent games he missed.

    rows: one team-game per (game_id, team) with `features` columns, `avail`
          and `returning` (bool). hist: player-games with `opps` (any t).
    Returns rows with e_targets / e_carries replaced where that applies."""
    rows = rows.copy()
    if "returning" not in rows or not rows["returning"].any():
        return rows
    hl = p["halflife"]
    tv = hist.groupby(["game_id", "team"])[["targets", "carries"]].sum()
    for (gid, team), g in rows[rows["returning"] & rows["avail"].eq(1)].groupby(["game_id", "team"]):
        t0 = int(g["t"].iloc[0])
        h = hist[(hist["team"] == team) & (hist["t"] < t0)]
        for r in g.itertuples():
            grp = GROUP.get(r.position)
            if not grp:
                continue
            his = set(h.loc[h["player_id"] == r.player_id, "game_id"])
            mates = rows[(rows["game_id"] == gid) & (rows["team"] == team) & rows["avail"].eq(1)
                         & (rows["player_id"] != r.player_id) & ~rows["returning"]
                         & rows["position"].map(GROUP).eq(grp)]
            for m in mates.itertuples():
                mine = h[(h["player_id"] == m.player_id) & h["game_id"].isin(his)].sort_values("t")
                if len(mine) < RETURN_MIN_GAMES:
                    continue
                vol = tv.loc[list(zip(mine["game_id"], mine["team"]))].to_numpy()
                w = 0.5 ** ((len(mine) - 1 - np.arange(len(mine))) / hl)
                for j, k in enumerate(("targets", "carries")):
                    den = (w * vol[:, j]).sum()
                    if den > 0:
                        share = (w * mine[k].to_numpy()).sum() / den
                        rows.loc[m.Index, "e_" + k] = share * rows.loc[m.Index, "te_" + k]
    return rows


def position_eff(df: pd.DataFrame) -> dict:
    d = df[df["opps"] > 0]
    return (d.groupby("position")["fp"].sum() / d.groupby("position")["opps"].sum()).to_dict()


def project(rows: pd.DataFrame, p: dict, pos_eff: dict) -> pd.Series:
    """Projected DraftKings points for rows carrying `features` columns plus
    `avail` (1 plays) and `implied` (team implied points, NaN if no line).

    Rows must contain every recent player of each team in the game, available
    or not, so an absent player's share can be handed to the rest."""
    r = rows.copy()
    key = ["game_id", "team"]
    for k, team_col in (("targets", "te_targets"), ("carries", "te_carries"),
                        ("attempts", "te_attempts")):
        share = (r["e_" + k] / r[team_col].replace(0, np.nan)).fillna(0).clip(0, 1)
        if k == "attempts":
            # One quarterback throws. The likeliest available passer gets the
            # team's attempts; the rest keep only what they did as backups.
            avail_qb = r["avail"].eq(1) & r["position"].eq("QB")
            top = (share.where(avail_qb, -1).groupby([r[c] for c in key])
                   .transform("max"))
            starter = avail_qb & (share == top) & (top > 0)
            share = np.where(starter, 1.0, share * 0.1)
            share = pd.Series(share, index=r.index)
        else:
            grp = [r[c] for c in key]
            out_share = share.where(r["avail"].eq(0), 0).groupby(grp).transform("sum")
            nu = p.get("rb_next_up", 0.0)
            if nu:
                # Next man up: an absent back's carries and targets go mostly
                # to the team's top available back, not pro rata. Samaje
                # Perine 2026-12-26 (Chase Brown out): projected 9.2, scored
                # 34.6. Pro-rata fill left the top backup -4.2 pts short.
                rb, av = r["position"].eq("RB"), r["avail"].eq(1)
                out_rb = share.where(rb & ~av, 0).groupby(grp).transform("sum")
                top = share.where(rb & av, -1).groupby(grp).transform("max")
                is_top = rb & av & (share == top) & (top >= 0)
                has_top = is_top.groupby(grp).transform("any")
                moved = np.where(has_top, nu * out_rb, 0.0)
                share = share + np.where(is_top, moved, 0.0)
                out_share = out_share - moved
            in_share = share.where(r["avail"].eq(1), 0).groupby(grp).transform("sum")
            boost = 1 + p["vacated_fill"] * out_share / in_share.replace(0, np.nan)
            share = share * boost.fillna(1.0).clip(upper=2.5)
            # The players taking the field can't have more than all of the
            # team's volume (a returning starter and his fill-in both carry
            # their recent shares) nor much less: pull the total toward 1.
            dn, up = p.get("share_norm_down", 0.0), p.get("share_norm_up", 0.0)
            if dn or up:
                tot = share.where(r["avail"].eq(1), 0).groupby([r[c] for c in key]).transform("sum")
                f = (1.0 / tot.replace(0, np.nan)).fillna(1.0).clip(0.5, 2.0)
                share = share * np.where(f < 1, f ** dn, f ** up)
        r["v_" + k] = share * r[team_col]
    tw = r["position"].map(TARGET_WEIGHT).fillna(1.0)
    qb = r["position"].eq("QB")
    opps = np.where(qb, r["v_attempts"] + r["v_carries"], r["v_carries"] + tw * r["v_targets"])
    prior = r["position"].map(pos_eff).fillna(0.6)
    k = p["shrink_opps"]
    eff = (r["fp_prior"].fillna(0) + k * prior) / (r["opps_prior"].fillna(0) + k)
    base = opps * eff
    usual = r["te_pts"].where(r["te_pts"] > 0)
    mkt = (r["implied"] / usual).where(r["implied"].notna() & usual.notna(), 1.0)
    proj = base * mkt.clip(0.6, 1.6) ** p["vegas_a"]
    w = p.get("recent_w", 0.0)
    if w:
        proj = (1 - w) * proj + w * r["e_fp"].fillna(proj) * mkt.clip(0.6, 1.6) ** p["vegas_a"]
    return proj.where(r["avail"].eq(1), 0.0).fillna(0.0)


# ------------------------------------------------------------- backtest
def _game_rows(F: pd.DataFrame, implied: pd.DataFrame) -> pd.DataFrame:
    """Backtest rows: each game's players, plus the team's recent regulars
    who did NOT play it (avail 0), the way an injury report would read."""
    F = F.copy()
    F["avail"] = 1
    # Absent regulars: played the team's previous game with a real role and
    # are missing this one - a fresh absence, which is what an injury report
    # names. Longer absences are already in everyone else's recent shares.
    tg_ = (F.drop_duplicates(["game_id", "team"])[["game_id", "team", "t"]]
           .sort_values("t"))
    tg_["t_prev"] = tg_.groupby("team")["t"].shift(1)
    regs = F[F["opps"] >= ABSENT_MIN_OPPS][["team", "t", "player_id"]]
    cand = tg_.dropna(subset=["t_prev"]).merge(
        regs.rename(columns={"t": "t_prev"}), on=["team", "t_prev"])
    played = pd.MultiIndex.from_frame(F[["game_id", "player_id"]])
    gone = ~pd.MultiIndex.from_frame(cand[["game_id", "player_id"]]).isin(played)
    miss = list(cand.loc[gone, ["game_id", "team", "t", "player_id"]]
                .itertuples(index=False, name=None))
    if miss:
        M = pd.DataFrame(miss, columns=["game_id", "team", "t", "player_id"]).drop_duplicates()
        lastf = F.sort_values("t")
        M = pd.merge_asof(M.sort_values("t"), lastf.drop(columns=["game_id", "team"]),
                          on="t", by="player_id", direction="backward",
                          allow_exact_matches=False)
        # Usage carried from his last game played; team columns from this game.
        tcols = [c for c in F if c.startswith("te_")]
        tg = F.drop_duplicates(["game_id", "team"])[["game_id", "team"] + tcols]
        M = M.drop(columns=tcols).merge(tg, on=["game_id", "team"], how="left")
        M["avail"] = 0
        F = pd.concat([F, M.dropna(subset=["position"])], ignore_index=True)
    F = F.merge(implied[["game_id", "team", "implied"]], on=["game_id", "team"], how="left")
    return F


PROJ_BUCKETS = [4.0, 8.0, 12.0, 16.0, 20.0, 26.0]


def residual_quantiles(proj: np.ndarray, actual: np.ndarray, pos: np.ndarray) -> dict:
    """actual/projection quantiles by position AND projection size: a 6-point
    receiver can triple, a 25-point back rarely doubles. {pos: {"at": bucket
    centres, "q": [[ratios] per bucket]}}, interpolated in `ratio_grid`."""
    out = {}
    for ps in np.unique(pos):
        at, qq = [], []
        for lo, hi in zip(PROJ_BUCKETS, PROJ_BUCKETS[1:] + [99.0]):
            m = (pos == ps) & (proj >= lo) & (proj < hi)
            if m.sum() < 150:
                continue
            ratio = actual[m] / proj[m]
            at.append(round(float(np.median(proj[m])), 2))
            qq.append([round(float(np.quantile(ratio, q)), 4) for q in QUANTILES])
        if at:
            out[str(ps)] = {"at": at, "q": qq}
    return out


def ratio_grid(cfg_pos: dict, cond: float) -> list[float]:
    at, qq = cfg_pos["at"], np.array(cfg_pos["q"])
    return [float(np.interp(cond, at, qq[:, k])) for k in range(qq.shape[1])]


def dst_fit(dst: pd.DataFrame, implied: pd.DataFrame) -> tuple[float, float, list]:
    d = dst.merge(implied[["game_id", "team", "opp"]], on=["game_id", "team"])
    d = d.merge(implied[["game_id", "team", "implied"]].rename(
        columns={"team": "opp", "implied": "opp_implied"}), on=["game_id", "opp"])
    b, a = np.polyfit(d["opp_implied"], d["fp"], 1)
    res = d["fp"] - (a + b * d["opp_implied"])
    q = [round(float(np.quantile(res, x)), 3) for x in QUANTILES]
    return float(a), float(b), q


def backtest(first_eval: int = 2025, grid: bool = True) -> dict:
    P, T, G = D.load()
    pg = D.player_games(P)
    implied = D.implied_totals(G)
    p = dict(DEFAULTS)

    def run(pp):
        F = features(pg, G, pp)
        rows = _game_rows(F[F["season"] >= first_eval - 1], implied)
        rows["returning"] = mark_returning(rows, F)
        rows = with_returners(rows, F, pp)
        eff = position_eff(F[F["season"] < first_eval])
        rows["proj"] = project(rows, pp, eff).to_numpy()
        ev = rows[(rows["season"] >= first_eval) & (rows["avail"] == 1)
                  & (rows["n_prior"] >= 3) & (rows["week"] >= 3)]
        return ev, eff

    best = None
    candidates = [p]
    if grid:
        candidates = []
        for hl in (3.0, 4.0, 6.0):
            for vf in (0.0, 0.3, 0.6):
                for va in (0.5, 0.9):
                    for k in (40.0, 120.0):
                        for w in (0.0, 0.3):
                            candidates.append(dict(p, halflife=hl, vacated_fill=vf,
                                                   vegas_a=va, shrink_opps=k,
                                                   recent_w=w))
    for c in candidates:
        ev, eff = run(c)
        mae = float((ev["proj"] - ev["fp"]).abs().mean())
        if best is None or mae < best[0]:
            best = (mae, c, ev, eff)
    mae, p, ev, eff = best
    rel = ev
    base = (rel["e_fp"] - rel["fp"]).abs().mean()
    log.info("walk-forward %d+: %d player-games, MAE %.2f (recent average "
             "alone %.2f), corr %.3f", first_eval, len(rel), mae, base,
             np.corrcoef(rel["proj"], rel["fp"])[0, 1])
    for ps, g in rel.groupby("position"):
        log.info("  %s: n %d, MAE %.2f vs %.2f, bias %+.2f", ps, len(g),
                 (g["proj"] - g["fp"]).abs().mean(), (g["e_fp"] - g["fp"]).abs().mean(),
                 (g["proj"] - g["fp"]).mean())
    dst = D.dst_points(T, G)
    a, b, dq = dst_fit(dst, implied)
    p.update(dst_a=round(a, 3), dst_b=round(b, 4))
    out = {"params": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.items()},
           "pos_eff": {k: round(v, 4) for k, v in eff.items()},
           "ratio_q": residual_quantiles(rel["proj"].to_numpy(), rel["fp"].to_numpy(),
                                         rel["position"].to_numpy()),
           "dst_resid_q": dq, "quantiles": QUANTILES,
           "eval": {"from": first_eval, "n": int(len(rel)), "mae": round(mae, 3),
                    "mae_recent_avg": round(float(base), 3)}}
    return out


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    out = backtest()
    PARAMS_PATH.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
