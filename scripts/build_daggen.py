"""Build daggen from the pristine download plus our patch (docs/SCOPE.md section 4.3).

third_party/daggen/ stays exactly as downloaded. This script copies it to
third_party/daggen-patched/, applies third_party/patches/daggen-seed-and-datasize.patch
(adds --seed and prints each task's data size) and compiles it. `-fcommon` is needed because
daggen defines a global variable in a header, which GCC 10+ rejects by default.

Usage:  .venv/bin/python scripts/build_daggen.py
"""
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "third_party" / "daggen"
BUILD = ROOT / "third_party" / "daggen-patched"
PATCH = ROOT / "third_party" / "patches" / "daggen-seed-and-datasize.patch"
BINARY = BUILD / "daggen"


def build():
    if not SOURCE.exists():
        raise SystemExit("third_party/daggen is missing; run scripts/fetch_data.py first")
    if BUILD.exists():
        shutil.rmtree(BUILD)
    shutil.copytree(SOURCE, BUILD)
    with open(PATCH) as patch_file:
        subprocess.run(["patch", "-p1", "--quiet"], stdin=patch_file, cwd=BUILD, check=True)
    subprocess.run(["make", "--quiet", "CFLAGS=-fcommon"], cwd=BUILD, check=True)


def check_reproducible():
    """The same seed must give the same graph (the first two lines are a timestamped header)."""
    command = [str(BINARY), "-n", "10", "--seed", "7"]
    runs = [subprocess.run(command, capture_output=True, text=True, check=True).stdout for _ in range(2)]
    bodies = ["\n".join(run.splitlines()[2:]) for run in runs]
    if bodies[0] != bodies[1]:
        raise SystemExit("daggen output differs between runs with the same seed")


if __name__ == "__main__":
    build()
    check_reproducible()
    print("built and checked:", BINARY.relative_to(ROOT))
