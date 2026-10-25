"""Synthetic jobs from daggen (docs/SCOPE.md section 4.3, parameter rows in section 5.3).

Runs the patched daggen binary (scripts/build_daggen.py) and converts its plain-text output
into a Job. daggen writes, per task, its work in operations and its data size (in elements, a
field added by our patch), and per arrow the bytes sent, computed as parent data size^2 x 8.

Job input and output sizes follow the approved rule (SCOPE.md section 5.4, option 1): a first
step's input and a last step's result reuse daggen's arrow formula on that step's data size.

draw_task_size copies daggen's size rules, to size job shapes daggen didn't generate (Alibaba call
graphs, SCOPE.md section 5.4).
"""
import math
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .job import Job

BINARY = Path(__file__).resolve().parents[3] / "third_party" / "daggen-patched" / "daggen"

# Shape values used across MRLCO's dataset: the daggen command recorded in each of its 3,400 .gv files
# varies fat over 0.4-0.8 and density over 0.4-0.9, always with regular 0.5 and daggen's default jump of 1.
MRLCO_FAT = (0.4, 0.5, 0.6, 0.7, 0.8)
MRLCO_DENSITY = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
MRLCO_REGULAR = 0.5

# daggen's default size range, in elements (daggen_commons.c); complexity 0 is its random mix of cost models.
MINDATA, MAXDATA = 2048, 11264


def arrow_bytes(data_size: int) -> float:
    """daggen's transfer size for a task of the given data size (daggen.c: data_size^2 * 8)."""
    return float(data_size) ** 2 * 8


def draw_task_size(rng: np.random.Generator, mindata: int, maxdata: int,
                   complexity: int = 0) -> Tuple[int, float]:
    """One task's data size (elements) and work (operations), drawn as daggen.c lines 235-259 do.

    daggen's getRandomNumberBetween(x, y) is uniform on [x, y), as Generator.uniform is. complexity 0
    picks one of the three cost models at random, as `--ccr 0` does; 1, 2 and 3 fix it to N_2,
    N_LOG_N and N_3 (daggen_commons.h).
    """
    data_size = int(rng.uniform(mindata, maxdata)) // 1024 * 1024
    op = rng.uniform(64.0, 512.0)
    if complexity == 0:
        complexity = int(rng.uniform(mindata, maxdata)) % 3 + 1
    if complexity == 1:
        return data_size, op * data_size ** 2
    if complexity == 2:
        return data_size, 2 * op * data_size ** 2 * math.log2(data_size)
    return data_size, float(data_size) ** 3


def draw_shape(seed: int) -> Dict[str, float]:
    """A job's daggen shape, drawn uniformly from the values used across MRLCO's dataset."""
    rng = np.random.default_rng(seed)
    return {"fat": float(rng.choice(MRLCO_FAT)), "regular": MRLCO_REGULAR,
            "density": float(rng.choice(MRLCO_DENSITY))}


def run_daggen(n: int, seed: int, mindata: int, maxdata: int, shape: Dict[str, float],
               complexity: int = 0, binary: Path = BINARY) -> str:
    """Return daggen's plain-text output for one DAG. complexity 0 mixes daggen's three cost models."""
    command = [str(binary), "-n", str(n), "--seed", str(seed), "--mindata", str(mindata),
               "--maxdata", str(maxdata), "--ccr", str(complexity)]
    for name, value in shape.items():
        command += ["--" + name, str(value)]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


def parse_daggen(text: str) -> Job:
    """Convert daggen's plain format (ROOT / COMPUTATION / TRANSFER / END lines) into a Job."""
    computations: List[Tuple[int, List[int], float, int]] = []  # (node id, children, work, data size)
    transfers: Dict[int, Tuple[int, float]] = {}  # transfer node id -> (child node id, bytes)
    root_children: List[int] = []
    end_id = None
    for line in text.splitlines():
        fields = line.split()
        if not fields or fields[0] != "NODE":
            continue
        node_id, children, kind = int(fields[1]), fields[2], fields[3]
        if kind == "ROOT":
            root_children = [int(c) for c in children.split(",")]
        elif kind == "COMPUTATION":
            computations.append((node_id, [int(c) for c in children.split(",")],
                                 float(fields[4]), int(fields[6])))
        elif kind == "TRANSFER":
            transfers[node_id] = (int(children), float(fields[4]))
        elif kind == "END":
            end_id = node_id

    step_of = {node_id: step for step, (node_id, _, _, _) in enumerate(computations)}
    n = len(computations)
    work = np.array([c[2] for c in computations])
    input_bytes = np.zeros(n)
    output_bytes = np.zeros(n)
    # daggen's parent search occasionally picks the same parent twice for a child (about 0.5% of
    # arrows); both copies carry the same data, so keyed storage keeps one arrow per pair.
    edges: Dict[Tuple[int, int], float] = {}
    for step, (node_id, children, _, data_size) in enumerate(computations):
        if node_id in root_children:
            input_bytes[step] = arrow_bytes(data_size)
        for child in children:
            if child == end_id:
                output_bytes[step] = arrow_bytes(data_size)
            else:
                target, size = transfers[child]
                edges[(step, step_of[target])] = size
    job = Job(work=work, input_bytes=input_bytes, output_bytes=output_bytes,
              edges=tuple(sorted((p, c, size) for (p, c), size in edges.items())))
    job.validate()
    return job


def generate(n: int, seed: int, mindata: int = MINDATA, maxdata: int = MAXDATA, complexity: int = 0) -> Job:
    """One reproducible synthetic job with n steps; the seed also draws its shape (draw_shape)."""
    return parse_daggen(run_daggen(n, seed, mindata, maxdata, draw_shape(seed), complexity))
