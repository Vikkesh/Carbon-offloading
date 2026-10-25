"""Checks for the daggen wrapper: parsing, the input/output rule (SCOPE.md 5.4, option 1), seeding
and the copied size rules."""
import math

import numpy as np
import pytest

from carbon_offloading.workloads import daggen

# Output of: daggen -n 6 --seed 1  (patched build; header lines removed)
SAMPLE = """\
NODE_COUNT 12
NODE 0 1,2 ROOT 0.0 0.0
NODE 1 11 COMPUTATION 426064568133 0.15 10240
NODE 2 3 COMPUTATION 5237486798 0.13 4096
NODE 3 4 TRANSFER 134217728 0.0
NODE 4 5,6 COMPUTATION 134217728000 0.18 5120
NODE 5 7 TRANSFER 209715200 0.0
NODE 6 8 TRANSFER 209715200 0.0
NODE 7 11 COMPUTATION 368293445632 0.12 7168
NODE 8 9 COMPUTATION 724831403 0.16 2048
NODE 9 10 TRANSFER 33554432 0.0
NODE 10 11 COMPUTATION 53270343278 0.02 3072
NODE 11 - END 0.0 0.0
"""

needs_binary = pytest.mark.skipif(not daggen.BINARY.exists(), reason="run scripts/build_daggen.py first")


def test_parse_sample():
    job = daggen.parse_daggen(SAMPLE)
    assert job.n_steps == 6
    assert job.work[0] == 426064568133
    # steps: 0=node1, 1=node2, 2=node4, 3=node7, 4=node8, 5=node10
    assert job.edges == ((1, 2, 134217728.0), (2, 3, 209715200.0), (2, 4, 209715200.0), (4, 5, 33554432.0))
    # first steps (ROOT children) get input; last steps (END parents) send output; option 1 formula
    assert list(np.nonzero(job.input_bytes)[0]) == [0, 1]
    assert list(np.nonzero(job.output_bytes)[0]) == [0, 3, 5]
    assert job.input_bytes[1] == daggen.arrow_bytes(4096) == 134217728.0
    assert job.output_bytes[3] == daggen.arrow_bytes(7168)


def test_duplicate_arrow_is_kept_once():
    duplicated = SAMPLE.replace("NODE 2 3 COMPUTATION", "NODE 2 3,12 COMPUTATION").replace(
        "NODE 11 - END", "NODE 12 4 TRANSFER 134217728 0.0\nNODE 11 - END")
    job = daggen.parse_daggen(duplicated)
    assert job.edges == daggen.parse_daggen(SAMPLE).edges


def test_arrow_formula_matches_daggen_transfers():
    # Each TRANSFER in the sample equals its parent's data size^2 * 8.
    assert daggen.arrow_bytes(5120) == 209715200.0
    assert daggen.arrow_bytes(2048) == 33554432.0


@needs_binary
def test_same_seed_same_job():
    a = daggen.generate(n=20, seed=3, mindata=2048, maxdata=11264)
    b = daggen.generate(n=20, seed=3, mindata=2048, maxdata=11264)
    assert np.array_equal(a.work, b.work) and a.edges == b.edges
    assert np.array_equal(a.input_bytes, b.input_bytes) and np.array_equal(a.output_bytes, b.output_bytes)


@needs_binary
def test_generated_jobs_are_valid_dags():
    for seed in range(30):
        n = 10 + (seed % 5) * 10
        job = daggen.generate(n=n, seed=seed, mindata=2048, maxdata=11264)
        assert job.n_steps == n
        pairs = [(p, c) for p, c, _ in job.edges]
        assert len(pairs) == len(set(pairs)), "duplicate arrows"


def cost_model(data_size, work):
    """Which of daggen's three cost models (daggen.c lines 247-259) produced this work, if any."""
    if abs(work - float(data_size) ** 3) <= 1:  # daggen prints work rounded to an integer
        return "N_3"
    if 64 <= work / data_size ** 2 < 512:
        return "N_2"
    if 64 <= work / (2 * data_size ** 2 * math.log2(data_size)) < 512:
        return "N_LOG_N"
    return None


@needs_binary
def test_daggen_binary_follows_the_copied_cost_models():
    seen = set()
    for seed in range(10):
        for line in daggen.run_daggen(30, seed, 2048, 11264, daggen.draw_shape(seed)).splitlines():
            fields = line.split()
            if len(fields) > 3 and fields[3] == "COMPUTATION":
                work, data_size = float(fields[4]), int(fields[6])
                assert data_size % 1024 == 0 and 2048 <= data_size < 11264
                seen.add(cost_model(data_size, work))
    assert seen == {"N_2", "N_LOG_N", "N_3"}


def test_draw_task_size_follows_daggen_rules():
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(300):
        data_size, work = daggen.draw_task_size(rng, 2048, 11264)
        assert data_size % 1024 == 0 and 2048 <= data_size < 11264
        seen.add(cost_model(data_size, work))
    assert seen == {"N_2", "N_LOG_N", "N_3"}
    for complexity, model in ((1, "N_2"), (2, "N_LOG_N"), (3, "N_3")):
        assert cost_model(*daggen.draw_task_size(rng, 2048, 11264, complexity)) == model


def test_shapes_cover_mrlco_values():
    shapes = [daggen.draw_shape(seed) for seed in range(200)]
    assert daggen.draw_shape(7) == daggen.draw_shape(7)
    assert {s["fat"] for s in shapes} == set(daggen.MRLCO_FAT)
    assert {s["density"] for s in shapes} == set(daggen.MRLCO_DENSITY)
    assert {s["regular"] for s in shapes} == {daggen.MRLCO_REGULAR}
