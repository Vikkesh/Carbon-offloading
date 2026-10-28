"""Checks for Alibaba jobs: CASPER output reading, the call-tree rules and call and return (SCOPE.md 4.3, 18)."""
import csv
import json

import numpy as np

from carbon_offloading.workloads import alibaba, daggen

A, B, C, D, E, F, G = (letter * 64 for letter in "abcdef0")  # service names are 64-character hashes
PROXY = "(?)"

# One usable request exercising every rule: (rpcid, caller, type, callee, rt).
REQUEST = [
    ("0", PROXY, "http", A, 30),          # entry: the front proxy forwards the user's request to A
    ("0.1", A, "rpc", B, 12),             # A calls B: the caller's record ...
    ("0.1", A, "rpc", B, -9),             # ... and the callee's record of the same call
    ("0.1.1", B, "mc", "c" * 64, 0),      # cache lookup: folded into B
    ("0.1.2", B, "userDefined", B, 2),    # B calling itself: folded into B
    ("0.1.2.1", B, "rpc", C, 3),          # recorded under the folded call, so it is B's call
    ("0.2", A, "mq", D, -4),              # message queue: left out ...
    ("0.2.1", D, "rpc", E, 5),            # ... with everything below it
    ("0.3", A, "UNKNOWN", F, 0),          # a call CASPER filled into a gap: a two-way call
    ("0.3.1", F, "http", G, 6),
]


def write_casper_output(root, requests, unrecoverable=(), start=None):
    """Lay out requests the way scripts/repair_alibaba.py leaves CASPER's output; `start` maps a trace id to
    its first timestamp, later rows following 1 ms apart and filled-in (UNKNOWN) rows at 0, as in CASPER's."""
    run_dir = root / "partition_id=1" / "output-rebuild"
    (run_dir / "error-stats").mkdir(parents=True)
    with open(run_dir / "0-rebuild-0.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["traceid", "timestamp", "rpcid", "um", "rpctype", "dm", "interface", "rt"])
        for trace_id, rows in requests.items():
            for i, (rpcid, caller, kind, callee, rt) in enumerate(rows):
                time = 0 if start is None or kind == "UNKNOWN" else start[trace_id] + i
                writer.writerow([trace_id, time, rpcid, caller, kind, callee, "", rt])
    errors = {trace_id: {"METADATA": {"unrecoverable_rpcids": int(trace_id in unrecoverable)}}
              for trace_id in requests}
    (run_dir / "error-stats" / "0-errors-0.json").write_text(json.dumps(errors))


def calls_of(rows):
    calls = {}
    for rpcid, caller, kind, _, _ in rows:
        calls.setdefault(rpcid, (kind, caller))
    return calls


def test_call_tree_applies_the_step_rules():
    entry, children = alibaba.call_tree(calls_of(REQUEST))
    assert entry == "0"
    assert children == {"0": ["0.1", "0.3"], "0.1": ["0.1.2.1"], "0.1.2.1": [], "0.3": ["0.3.1"], "0.3.1": []}


def test_build_job_by_call_and_return():
    job = alibaba.build_job(alibaba.call_tree(calls_of(REQUEST)), np.random.default_rng(0), 2048, 11264)
    # steps: 0 A start, 1 B start, 2 C, 3 B finish, 4 F start, 5 G, 6 F finish, 7 A finish
    assert job.n_steps == 8
    assert [(p, c) for p, c, _ in job.edges] == [(0, 1), (0, 4), (1, 2), (2, 3), (3, 7), (4, 5), (5, 6), (6, 7)]
    assert job.pairs == ((0, 7), (1, 3), (4, 6))
    # each calling service's work is split in half between its start and finish steps
    for start, finish in job.pairs:
        assert job.work[start] == job.work[finish]
    # arrows carry their parent's data size^2 x 8; the job's input and output use the entry's size
    size = {(p, c): b for p, c, b in job.edges}
    assert size[0, 1] == size[0, 4] == job.input_bytes[0] == job.output_bytes[7]
    assert size[1, 2] == size[3, 7] and size[4, 5] == size[6, 7]
    data_sizes = np.sqrt(np.array(list(size.values())) / 8)
    assert np.all(data_sizes % 1024 == 0) and np.all((data_sizes >= 2048) & (data_sizes < 11264))
    assert list(np.nonzero(job.input_bytes)[0]) == [0] and list(np.nonzero(job.output_bytes)[0]) == [7]


def test_entry_can_sit_behind_a_second_proxy():
    deeper = [("0.1" + rpcid[1:], caller, kind, callee, rt) for rpcid, caller, kind, callee, rt in REQUEST]
    entry, children = alibaba.call_tree(calls_of(deeper))
    assert entry == "0.1" and children["0.1"] == ["0.1.1", "0.1.3"]


def test_unusable_requests_are_rejected():
    internal = [("0.1", A, "rpc", B, 5)]  # starts with a call from a named service, not the proxy
    two_entries = [("0.1", PROXY, "http", A, 5), ("0.2", PROXY, "http", B, 5)]
    below_cache = [("0", PROXY, "http", A, 9), ("0.1", A, "mc", "c" * 64, 0), ("0.1.1", "c" * 64, "rpc", B, 3)]
    for rows in (internal, two_entries, below_cache):
        assert alibaba.call_tree(calls_of(rows)) is None


def test_load_jobs_keeps_usable_completely_repaired_requests(tmp_path):
    requests = {"t1": REQUEST, "t2": REQUEST, "t3": [("0.1", A, "rpc", B, 5)]}
    write_casper_output(tmp_path, requests, unrecoverable={"t2"})
    jobs = alibaba.load_jobs(seed=1, mindata=2048, maxdata=11264, casper_dir=tmp_path)
    assert list(jobs) == ["t1"]
    again = alibaba.load_jobs(seed=1, mindata=2048, maxdata=11264, casper_dir=tmp_path)
    other_seed = alibaba.load_jobs(seed=2, mindata=2048, maxdata=11264, casper_dir=tmp_path)
    assert np.array_equal(jobs["t1"].work, again["t1"].work)
    assert not np.array_equal(jobs["t1"].work, other_seed["t1"].work)


def test_sizes_use_daggen_rules():
    rng_a, rng_b = np.random.default_rng(5), np.random.default_rng(5)
    job = alibaba.build_job(("0", {"0": []}), rng_a, 2048, 11264)
    data_size, work = daggen.draw_task_size(rng_b, 2048, 11264)
    assert job.work[0] == work and job.input_bytes[0] == daggen.arrow_bytes(data_size)


def test_start_times_skip_rows_casper_filled_in(tmp_path):
    # REQUEST's filled-in call (type UNKNOWN) carries timestamp 0, which must not count as the start
    write_casper_output(tmp_path, {"t1": REQUEST, "t2": REQUEST}, start={"t1": 5000, "t2": 900})
    assert alibaba.start_times(tmp_path) == {"t1": 5000.0, "t2": 900.0}
