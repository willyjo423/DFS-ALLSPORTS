"""Run every test_*.py in the repo and report one pass/fail summary.

Most test files are plain scripts that exit non-zero on failure; those run
as `python test_x.py`. A file that only defines test_* functions, with no
`if __name__ == "__main__":` block, does nothing when run that way, so it runs
under pytest instead. Each file gets its own interpreter, several at a time.
Output of a failing file is printed in full; passing files print one line.

    python run_tests.py                 # everything
    python run_tests.py nhl cfb         # only files whose name contains nhl or cfb
    python run_tests.py --skip lineup   # everything except matching files
    python run_tests.py -j 1 -v         # one at a time, all output shown

Tests are expected to be offline: anything that would reach DraftKings,
FanDuel, ESPN or the odds API is stubbed in the test itself.
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures as cf
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def is_pytest_style(path: Path) -> bool:
    """test_* functions and no __main__ block: running it as a script would
    define the tests and call none of them."""
    tree = ast.parse(path.read_text())
    has_tests = any(isinstance(n, ast.FunctionDef) and n.name.startswith("test")
                    for n in tree.body)
    has_main = any(isinstance(n, ast.If) and "__main__" in ast.unparse(n.test)
                   for n in tree.body)
    return has_tests and not has_main


def command(path: Path) -> list[str]:
    if is_pytest_style(path):
        return [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                path.name]
    return [sys.executable, path.name]


def run_one(path: Path, timeout: int) -> tuple[Path, int | None, float, str]:
    start = time.monotonic()
    env = dict(os.environ, PYTHONUNBUFFERED="1", MPLBACKEND="Agg")
    try:
        r = subprocess.run(command(path), cwd=ROOT, env=env,
                           capture_output=True, text=True, timeout=timeout)
        code, out = r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired as exc:
        code = None
        out = ((exc.stdout or b"").decode(errors="replace")
               + (exc.stderr or b"").decode(errors="replace"))
    return path, code, time.monotonic() - start, out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("only", nargs="*",
                    help="run only test files whose name contains one of these")
    ap.add_argument("--skip", action="append", default=[],
                    help="skip test files whose name contains this (repeatable)")
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--timeout", type=int, default=900,
                    help="seconds before one file counts as failed")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="print the output of passing files too")
    a = ap.parse_args(argv)

    files = sorted(ROOT.glob("test_*.py"))
    if a.only:
        files = [f for f in files if any(k in f.name for k in a.only)]
    files = [f for f in files if not any(k in f.name for k in a.skip)]
    if not files:
        print("no test files matched")
        return 1

    n_py = sum(is_pytest_style(f) for f in files)
    if n_py:
        try:
            import pytest  # noqa: F401
        except ImportError:
            print(f"{n_py} test files need pytest: pip install pytest")
            return 1
    print(f"running {len(files)} test files ({n_py} under pytest), "
          f"{a.jobs} at a time\n", flush=True)
    failed = []
    t0 = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=max(a.jobs, 1)) as pool:
        futures = [pool.submit(run_one, f, a.timeout) for f in files]
        for fut in cf.as_completed(futures):
            path, code, secs, out = fut.result()
            status = ("ok" if code == 0
                      else "TIMEOUT" if code is None else f"FAIL ({code})")
            print(f"  {status:<10} {secs:6.1f}s  {path.name}", flush=True)
            if code != 0:
                failed.append(path.name)
            if code != 0 or a.verbose:
                print("    " + out.rstrip().replace("\n", "\n    ") + "\n",
                      flush=True)

    print(f"\n{len(files) - len(failed)} of {len(files)} files passed "
          f"in {time.monotonic() - t0:.0f}s")
    if failed:
        print("failed: " + ", ".join(sorted(failed)))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
