"""What every saved run records next to its results: its config, the model's parameters, the software, the code
version and the data and third-party code versions (CLAUDE.md, "Data and experiments")."""
import datetime
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Dict

from .. import parameters

ROOT = Path(__file__).resolve().parents[3]


def code_version() -> str:
    """The commit, flagged when the working tree has changes that aren't committed."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return commit + (" with uncommitted changes" if dirty else "")


def run_record(config: Dict, started: datetime.datetime, seconds: float, software: Dict[str, str]) -> Dict:
    """`software` adds library versions to Python's and the machine's."""
    return {
        "started_utc": started.isoformat(timespec="seconds"),
        "seconds": round(seconds, 1),
        "config": config,
        "parameters": {name: getattr(parameters, name) for name in dir(parameters) if name.isupper()},
        "software": dict(python=sys.version.split()[0], machine=platform.processor() or platform.machine(), **software),
        "code": code_version(),
        "data": json.loads((ROOT / "data" / "raw" / "provenance.json").read_text()),
        "third_party": json.loads((ROOT / "third_party" / "provenance.json").read_text()),
    }
