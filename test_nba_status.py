"""nba_publish._status: an injury listing never carries over to a namesake."""
import nba_publish as NP
from availability import name_keys


def main():
    inj = {}
    for nm, tm, st in [("Seth Curry", "GS", "Out"), ("Davion Mitchell", "MIA", "Out"),
                       ("Keegan Murray", "SAC", "Out"), ("Josh Green", "CHA", "Out"),
                       ("Nic Claxton", "BKN", "Doubtful")]:
        for k in name_keys(nm):
            inj[k] = {"status": st, "team": tm, "name": nm}
    st = lambda nm, tm: NP._status({"name": nm, "team": tm, "dk_status": ""}, inj)
    assert st("Stephen Curry", "GS")[0] == 1.0          # same team, other first name
    assert st("Donovan Mitchell", "CLE")[0] == 1.0      # other team
    assert st("Kris Murray", "POR")[0] == 1.0
    assert st("Jalen Green", "PHX")[0] == 1.0
    assert st("Seth Curry", "GS")[0] == 0.0
    assert st("Davion Mitchell", "MIA")[0] == 0.0
    assert st("Nicolas Claxton", "BKN")[1] == "doubtful"  # abbreviated first name still matches
    assert NP._status({"name": "Stephen Curry", "team": "GS", "dk_status": "O"}, inj)[0] == 0.0
    # A team's "ruled out" beats an expected lineup; a bare listing does not.
    led = {"status": "Out", "team": "PHI", "name": "LeBron James",
           "note": "James (back) has been ruled out for Sunday's game."}
    assert NP._ruled_out(NP._espn_rep({"name": "LeBron James", "team": "PHI"},
                                      {k: led for k in name_keys("LeBron James")}))
    assert not NP._ruled_out({"status": "Out", "note": "Champagnie (ankle) is out."})
    assert not NP._ruled_out(None)
    print("ok")


if __name__ == "__main__":
    main()


def test_dotted_initials_and_namesakes():
    from availability import name_keys
    assert name_keys("P.J. Washington") & name_keys("PJ Washington")
    assert name_keys("J.K. Dobbins") & name_keys("JK Dobbins")
    assert NP._ordered("Stephen Curry")[0] == "stephen curry"


if __name__ == "__main__":
    test_dotted_initials_and_namesakes()
