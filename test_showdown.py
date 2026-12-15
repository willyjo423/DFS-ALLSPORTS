"""Showdown engine: legal lineups, one CPT at 1.5x, ownership caps."""
import io

import numpy as np

from engine import showdown as SD


def _players(n_per_team=10):
    out = []
    for t, o in (("AAA", "BBB"), ("BBB", "AAA")):
        for k in range(n_per_team):
            proj = 25 - 2 * k
            sal = 3000 + 900 * (n_per_team - k)
            out.append({"name": f"{t} P{k}", "team": t, "opp": o, "pos": "WR" if k else "QB",
                        "game": "AAA@BBB", "start": None, "salary": sal, "cpt_salary": int(1.5 * sal),
                        "did": str(1000 + len(out)), "cpt_did": str(2000 + len(out)), "flex_slot": "FLEX",
                        "proj": float(proj), "med": float(proj), "ceil": proj * 1.7, "q": None, "pp": 1.0,
                        "status": "clear", "news": None, "dkppg": None})
    out[3]["status"], out[3]["proj"] = "out", 0.0
    return out


def test_lineups_are_legal():
    pl = _players()
    pay = SD.payload("nfl", 1, None, "t", pl)
    assert pay and pay["lineups"]
    P, k = pay["players"], len(pl)
    assert pay["roster"]["slots"] == ["CPT"] + ["FLEX"] * 5
    for L in pay["lineups"][:100]:
        assert P[L["p"][0]]["pos"] == "CPT" and all(P[i]["pos"] == "FLEX" for i in L["p"][1:])
        names = [P[i]["name"] for i in L["p"]]
        assert len(set(names)) == 6
        assert L["sal"] <= 50000
        assert len({P[i]["team"] for i in L["p"]}) == 2
        assert pl[3]["name"] not in names
    top = pay["lineups"][0]
    assert abs(top["proj"] - (P[top["p"][0]]["proj"] + sum(P[i]["proj"] for i in top["p"][1:]))) < 0.05


def test_ownership_caps():
    pl = _players()
    f, c = SD._ownership(pl)
    assert abs(f.sum() - 5) < 1e-6 and abs(c.sum() - 1) < 1e-6
    assert (f + c).max() <= 0.97 + 1e-9


def test_parse_salaries():
    rows = ["Position,Name + ID,Name,ID,Roster Position,Salary,Game Info,TeamAbbrev,AvgPointsPerGame",
            "QB,x,Joe A,11,CPT,15000,AAA@BBB 12/18/2026 08:15PM ET,AAA,20",
            "QB,x,Joe A,12,FLEX,10000,AAA@BBB 12/18/2026 08:15PM ET,AAA,20",
            "WR,x,Bo B,21,CPT,9000,AAA@BBB 12/18/2026 08:15PM ET,BBB,10",
            "WR,x,Bo B,22,FLEX,6000,AAA@BBB 12/18/2026 08:15PM ET,BBB,10"]
    sd = SD.parse_salaries("\n".join(rows).encode())
    r = sd.set_index("name")
    assert r.loc["Joe A", "did"] == "12" and r.loc["Joe A", "cpt_did"] == "11"
    assert r.loc["Bo B", "opp"] == "AAA" and r.loc["Joe A", "game"] == "AAA@BBB"


if __name__ == "__main__":
    test_lineups_are_legal(); test_ownership_caps(); test_parse_salaries(); print("ok")
