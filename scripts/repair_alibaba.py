"""Repair the Alibaba call graphs with CASPER (docs/SCOPE.md sections 4.3 and 18; Huye et al., ICPE'24).

Runs CASPER's `rebuild` mode, unmodified, on each reshuffled trace file in data/raw/alibaba/, and
writes its output to data/processed/alibaba/casper/<file>/: repaired rows in Alibaba's format
(output-rebuild/*.csv) and per-request error statistics (output-rebuild/error-stats/). Files run in
parallel, one process each, driving trace_builder the same way CASPER's own process_traces.py does.

CASPER needs the pandas it was released with: pandas 3.x silently turns some of its in-place updates
into no-ops. It therefore runs in its own environment (requirements-casper.txt).

Usage:  .venv-casper/bin/python scripts/repair_alibaba.py [--force]
"""
import argparse
import contextlib
import shutil
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "data" / "raw" / "alibaba"
OUTPUT_DIR = ROOT / "data" / "processed" / "alibaba" / "casper"
CASPER_DIR = ROOT / "third_party" / "casper"


def repair(trace_file, out_dir):
    """One CASPER run (rebuild mode, CSV output, 2021 format) on one reshuffled trace file."""
    sys.path.insert(0, str(CASPER_DIR))
    import trace_builder  # third-party, unmodified
    warnings.simplefilter("ignore", FutureWarning)  # pandas 2.2 deprecation notices about CASPER's code
    out_dir.mkdir(parents=True)
    with open(out_dir / "casper.log", "w") as log, contextlib.redirect_stdout(log):
        builder = trace_builder.AlibabaTraceBuilder(**{"mode": ["rebuild"], "output-mode": ["csv"]})
        builder.set_year("2021")
        builder.set_trace_files([str(trace_file)])
        builder.set_thread_counter(0)
        builder.init_file_counter(0)
        builder.set_output_dir(str(out_dir) + "/")
        builder.build_traces()
    return trace_file.name


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="repair files that already have output")
    args = parser.parse_args()
    if not (CASPER_DIR / "trace_builder.py").exists():
        raise SystemExit("third_party/casper is missing; run scripts/fetch_data.py first")
    trace_files = sorted(INPUT_DIR.glob("partition_id=*.csv.gz"))
    if not trace_files:
        raise SystemExit("no reshuffled trace files in data/raw/alibaba; run scripts/fetch_data.py first")

    todo = {}
    for trace_file in trace_files:
        out_dir = OUTPUT_DIR / trace_file.name[:-len(".csv.gz")]
        if out_dir.exists():
            if not args.force:
                print("exists, skipping:", out_dir.relative_to(ROOT))
                continue
            shutil.rmtree(out_dir)  # CASPER appends to its output files, so start clean
        todo[trace_file] = out_dir
    with ProcessPoolExecutor(max_workers=max(len(todo), 1)) as pool:
        for name in pool.map(repair, todo, todo.values()):
            print("repaired:", name)


if __name__ == "__main__":
    main()
