"""Skips for tests that need downloaded or built inputs, so the other tests run in a fresh clone."""
import pytest

from carbon_offloading.data import carbon, latency
from carbon_offloading.workloads import alibaba, daggen

needs_data = pytest.mark.skipif(not (carbon.DEFAULT_PATH.exists() and latency.DEFAULT_PATH.exists()),
                                reason="run scripts/fetch_data.py first")
needs_daggen = pytest.mark.skipif(not daggen.BINARY.exists(), reason="run scripts/build_daggen.py first")
needs_alibaba = pytest.mark.skipif(not alibaba.CASPER_OUTPUT.exists(), reason="run scripts/repair_alibaba.py first")
