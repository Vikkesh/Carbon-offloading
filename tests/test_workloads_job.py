"""Checks for Job validation of paired steps (SCOPE.md 5.1, "Paired steps")."""
import numpy as np
import pytest

from carbon_offloading.workloads.job import Job


def call_and_return(pairs):
    """Step 0 (start) calls steps 1 and 2, whose replies go to step 3 (finish)."""
    return Job(work=np.ones(4), input_bytes=np.array([1.0, 0, 0, 0]), output_bytes=np.array([0, 0, 0, 1.0]),
               edges=((0, 1, 1.0), (0, 2, 1.0), (1, 3, 1.0), (2, 3, 1.0)), pairs=pairs)


def test_valid_pair():
    call_and_return(((0, 3),)).validate()


@pytest.mark.parametrize("pairs", [
    ((3, 0),),          # finish before start
    ((1, 2),),          # no path from start to finish
    ((0, 3), (1, 3)),   # a step in two pairs
    ((0, 4),),          # no such step
])
def test_invalid_pairs(pairs):
    with pytest.raises(ValueError):
        call_and_return(pairs).validate()
