"""Jobs from Alibaba call graphs repaired by CASPER (docs/SCOPE.md section 4.3; decisions in section 18).

Input is CASPER's rebuild output for the reshuffled 2021 trace (scripts/repair_alibaba.py): rows in
Alibaba's call-graph format, contiguous per request, plus per-request error statistics.

- Only requests CASPER repairs completely are used (`unrecoverable_rpcids` == 0).
- A request must start with one http call from an unnamed caller: the front proxy that forwards a
  user's request to the first service (Alibaba trace README). The user device takes its place.
- rpc and http calls, and calls CASPER filled into gaps (type UNKNOWN), become steps. Cache, database
  and user-defined calls are folded into the step that made them. A message-queue call and everything
  below it are left out: it is one-way background work the user doesn't wait for.
- Call and return: a service that calls others becomes a start step and a finish step, which split its
  work in half and always share a site (Job.pairs). A service that calls nothing is one step.
- Sizes follow daggen's rules, one draw per call (daggen.draw_task_size). Each arrow carries its
  parent's data size^2 x 8 bytes; the job's input and output use the entry service's data size.
"""
import csv
import json
import re
import zlib
from itertools import groupby
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from .daggen import MAXDATA, MINDATA, arrow_bytes, draw_task_size
from .job import Job

CASPER_OUTPUT = Path(__file__).resolve().parents[3] / "data" / "processed" / "alibaba" / "casper"

STEP_TYPES = {"rpc", "http", "UNKNOWN"}
FOLDED_TYPES = {"mc", "db", "userDefined"}
NAMED = re.compile(r"^[0-9a-f]{64}$")  # service names are hashes; '(?)', '' or NAN mean unknown

Calls = Dict[str, Tuple[str, str]]  # rpcid -> (call type, caller name)
CallTree = Tuple[str, Dict[str, List[str]]]  # (entry rpcid, step calls made by each step call)


def parent_id(rpcid: str) -> Optional[str]:
    """`0.1.3` -> `0.1`. CASPER's renamed calls (`0.1-<callee>-1`) keep their position in the tree."""
    return rpcid.rsplit(".", 1)[0] if "." in rpcid else None


def _run_dirs(casper_dir: Path) -> List[Path]:
    return sorted(p / "output-rebuild" for p in casper_dir.iterdir() if p.is_dir())


def read_requests(casper_dir: Path = CASPER_OUTPUT) -> Iterator[Tuple[str, Calls]]:
    """Yield (trace id, calls) for each request CASPER repaired completely, streaming its output."""
    for run_dir in _run_dirs(casper_dir):
        complete = set()
        for stats in sorted((run_dir / "error-stats").glob("*-errors-*.json")):
            complete.update(trace_id for trace_id, errors in json.loads(stats.read_text()).items()
                            if errors["METADATA"]["unrecoverable_rpcids"] == 0)
        for table in sorted(run_dir.glob("*-rebuild-*.csv")):
            with open(table, newline="") as f:
                for trace_id, rows in groupby(csv.DictReader(f), key=lambda row: row["traceid"]):
                    if trace_id in complete:
                        calls: Calls = {}
                        for row in rows:  # a two-way call has a caller row and a callee row
                            calls.setdefault(row["rpcid"], (row["rpctype"], row["um"]))
                        yield trace_id, calls


def start_times(casper_dir: Path = CASPER_OUTPUT) -> Dict[str, float]:
    """Each request's start, in ms into the trace: the earliest timestamp among the trace's own rows. Rows
    CASPER filled into gaps (type UNKNOWN) carry no real time, so they are skipped (SCOPE.md section 7)."""
    starts: Dict[str, float] = {}
    for run_dir in _run_dirs(casper_dir):
        for table in sorted(run_dir.glob("*-rebuild-*.csv")):
            with open(table, newline="") as f:
                for row in csv.DictReader(f):
                    if row["rpctype"] != "UNKNOWN":
                        trace_id, time = row["traceid"], float(row["timestamp"])
                        starts[trace_id] = min(starts.get(trace_id, time), time)
    return starts


def call_tree(calls: Calls) -> Optional[CallTree]:
    """The tree of step calls under the request's entry call, or None if the request isn't usable.

    Not usable: the request doesn't start with exactly one http call from an unnamed caller, or a
    step call sits below a cache or database call (a cache can't call a service, so such a record
    is inconsistent).
    """
    tops = [rpcid for rpcid in calls if parent_id(rpcid) not in calls]
    if len(tops) != 1:
        return None
    entry = tops[0]
    kind, caller = calls[entry]
    if kind != "http" or NAMED.match(caller):
        return None
    children: Dict[str, List[str]] = {entry: []}
    for rpcid in sorted(calls):  # a parent's rpcid is a prefix of its children's, so it comes first
        if rpcid == entry or calls[rpcid][0] not in STEP_TYPES:
            continue
        ancestor = parent_id(rpcid)
        while calls[ancestor][0] in FOLDED_TYPES:
            if calls[ancestor][0] != "userDefined":
                return None
            ancestor = parent_id(ancestor)
        if ancestor in children:  # otherwise it sits below a message-queue call and is left out
            children[ancestor].append(rpcid)
            children[rpcid] = []
    return entry, children


def build_job(tree: CallTree, rng: np.random.Generator, mindata: int = MINDATA, maxdata: int = MAXDATA,
              complexity: int = 0) -> Job:
    """Turn a call tree into a Job by call and return, numbering steps in topological order."""
    entry, children = tree
    work: List[float] = []
    edges: List[Tuple[int, int, float]] = []
    pairs: List[Tuple[int, int]] = []

    def add(rpcid: str) -> Tuple[int, int, int]:
        """Add the steps of one call and everything below it; return (first step, last step, data size)."""
        data_size, call_work = draw_task_size(rng, mindata, maxdata, complexity)
        first = len(work)
        if not children[rpcid]:
            work.append(call_work)
            return first, first, data_size
        work.append(call_work / 2)
        replies = []
        for child in children[rpcid]:
            child_first, child_last, child_size = add(child)
            edges.append((first, child_first, arrow_bytes(data_size)))
            replies.append((child_last, child_size))
        last = len(work)
        work.append(call_work / 2)
        edges.extend((child_last, last, arrow_bytes(child_size)) for child_last, child_size in replies)
        pairs.append((first, last))
        return first, last, data_size

    first, last, data_size = add(entry)
    input_bytes = np.zeros(len(work))
    output_bytes = np.zeros(len(work))
    input_bytes[first] = arrow_bytes(data_size)
    output_bytes[last] = arrow_bytes(data_size)
    job = Job(work=np.array(work), input_bytes=input_bytes, output_bytes=output_bytes,
              edges=tuple(sorted(edges)), pairs=tuple(sorted(pairs)))
    job.validate()
    return job


def load_jobs(seed: int, mindata: int = MINDATA, maxdata: int = MAXDATA, complexity: int = 0,
              casper_dir: Path = CASPER_OUTPUT) -> Dict[str, Job]:
    """Every usable request as a Job, keyed by trace id. Sizes depend only on the seed and the trace id."""
    jobs = {}
    for trace_id, calls in read_requests(casper_dir):
        tree = call_tree(calls)
        if tree is not None:
            rng = np.random.default_rng([seed, zlib.crc32(trace_id.encode())])
            jobs[trace_id] = build_job(tree, rng, mindata, maxdata, complexity)
    return jobs
