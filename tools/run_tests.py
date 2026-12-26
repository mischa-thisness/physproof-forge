#!/usr/bin/env python3
"""Runs the unit tests with one process for each test file, several at a time.

The tests are the same as with ``python -m unittest discover -s tests``. The run fails if a test fails, if a process
dies, or if a file runs no tests.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# These check how many milliseconds a proof kernel needs, so they run last and one at a time.
TIMED = {
    "test_conjecture_falsifier.py",
    "test_landauer_erasure_cert.py",
    "test_magic_polytope_cert.py",
    "test_werner_holevo_cic0.py",
    "test_ym_cic0_campaign.py",
}


def run_file(path: Path) -> tuple[int, str]:
    """Runs one test file. Returns the number of tests that ran (0 if anything went wrong) and the output."""
    cmd = [sys.executable, "-m", "unittest", "discover", "-s", str(path.parent), "-p", path.name, "-v"]
    start = time.monotonic()
    proc = subprocess.run(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
    ran = re.findall(r"^Ran (\d+) tests? in", proc.stdout, re.MULTILINE)
    count = int(ran[-1]) if ran and proc.returncode == 0 else 0
    skipped = re.search(r"skipped=\d+", proc.stdout.rsplit("\n\n", 1)[-1])
    note = f", {skipped[0]}" if skipped else ""
    print(f"{'ok  ' if count else 'FAIL'} {path.name}: {count} tests{note}, {time.monotonic() - start:.1f} s", flush=True)
    return count, proc.stdout


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    workers = parser.parse_args().workers
    sys.stdout.reconfigure(encoding="utf-8")

    # Large files first, because they tend to run longest.
    files = sorted((REPO / "tests").glob("test*.py"), key=lambda p: (p.name in TIMED, -p.stat().st_size))
    timed = [p for p in files if p.name in TIMED]
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(run_file, files[: len(files) - len(timed)]))
    results += map(run_file, timed)

    for path, (count, output) in zip(files, results):
        if not count:
            print(f"\n===== {path.name} =====\n{output}")
    failed = [path.name for path, (count, _) in zip(files, results) if not count]
    print(f"{sum(count for count, _ in results)} tests in {len(files)} files, {len(failed)} files failed {failed or ''}")
    return 1 if failed or not files else 0


if __name__ == "__main__":
    raise SystemExit(main())
