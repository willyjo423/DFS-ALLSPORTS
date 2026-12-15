"""Rebuild docs/data/manifest.json from the board files on disk.

Every publish workflow rewrites the manifest, then rebases onto main with
-X ours. When two sports finish together, the rebase keeps the other run's
manifest and drops this run's slate from the page (12-14: tonight's 8pm NBA
board was on main but not listed). Each workflow runs this after its rebase,
so the manifest always lists exactly the boards that are there.

    python manifest.py            # rewrite the manifest
    python manifest.py --commit   # ... and commit it if it changed
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

DATA = Path(__file__).resolve().parent / "docs" / "data"


def slates(data: Path = DATA) -> list[dict]:
    out = []
    for f in sorted(data.glob("*_dk_*.json")):
        try:
            d = json.loads(f.read_text())
        except Exception:                                      # noqa: BLE001
            continue
        out.append({"sport": d.get("sport", "?"), "site": d.get("site", "dk"),
                    "kind": d.get("kind", "classic"), "label": d.get("label", ""),
                    "file": f"data/{f.name}", "locks": d.get("locks")})
    return out


def rebuild(data: Path = DATA) -> bool:
    """Rewrite the manifest; True when its slate list changed."""
    path = data / "manifest.json"
    try:
        old = json.loads(path.read_text()).get("slates")
    except Exception:                                          # noqa: BLE001
        old = None
    new = slates(data)
    if new == old:
        return False
    path.write_text(json.dumps({"updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                "slates": new}, indent=1))
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", action="store_true")
    a = ap.parse_args(argv)
    if rebuild() and a.commit:
        subprocess.run(["git", "add", str(DATA / "manifest.json")], check=True)
        subprocess.run(["git", "commit", "-q", "-m", "manifest: list every board on disk"], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
