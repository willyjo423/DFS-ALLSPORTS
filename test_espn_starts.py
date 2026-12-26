"""espn_starts.attach: fills starts by team, maps aliases, never raises."""
import espn_starts as E


def main():
    E.starts_for = lambda sport, day: {"CHW": "2026-07-01T23:10Z", "NYY": "2026-07-02T02:05Z"}
    p = {"locks": "2026-07-01T23:00:00+00:00", "players": [
        {"team": "CWS"}, {"team": "NYY"}, {"team": "XXX"}, {"team": "BOS", "start": "2026-07-01T17:00Z"}]}
    assert E.attach(p, "mlb") == 3
    assert p["players"][0]["start"] == "2026-07-01T23:10Z"
    assert "start" not in p["players"][2]
    assert E.attach({"kind": "showdown", "locks": "x", "players": [{}]}, "mlb") == 0
    def boom(*a):
        raise RuntimeError("offline")
    E.starts_for = boom
    assert E.attach({"locks": "2026-07-01T23:00:00+00:00", "players": [{"team": "A"}]}, "cfb") == 0
    print("ok")


if __name__ == "__main__":
    main()
