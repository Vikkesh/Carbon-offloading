"""Checks the summary of GiPH's runs-per-job check (SCOPE.md 6.2, change 7) on a hand-computed example.

Training carbon-x, two cases. Case 0: HEFT emits 10 g and the starting plan 4 g; the best of 1, 2 and 5 runs emits
4.0, 3.5 and 3.0 g, so saves 60, 65 and 70 points against HEFT and gains 0, 5 and 10 over the start. Case 1: HEFT
20 g, start 10 g, runs 9.0, 9.0 and 8.0 g: savings 55, 55 and 60, gains 5, 5 and 10. The median saving of two cases
is their mean: 57.5, 60 and 65; the mean gains are 2.5, 5 and 10. Both cases' makespans are 11, 10.5 and 10 s
against HEFT's 10 s and a start of 11 s: gains of 0, 5 and 10 points. So 1 and 5 runs add -2.5 and +5 points over 2.
"""
import pandas as pd
import pytest

from carbon_offloading.analysis.giph_runs import extra_runs, summarise_runs


def rows(training, cases):
    return pd.DataFrame([{"training": training, "case": case, "runs": runs, "carbon": carbon, "makespan": makespan,
                          "heft_carbon": heft, "heft_makespan": 10.0, "start_carbon": start, "start_makespan": 11.0}
                         for case, (heft, start, carbons) in enumerate(cases)
                         for runs, carbon, makespan in zip((1, 2, 5), carbons, (11.0, 10.5, 10.0))])


X = rows("carbon-x", [(10.0, 4.0, (4.0, 3.5, 3.0)), (20.0, 10.0, (9.0, 9.0, 8.0))])
Y = rows("carbon-y", [(10.0, 4.0, (4.05, 4.0, 3.9))])  # savings 59.5, 60 and 61: -0.5 and +1 over 2 runs


def test_summary_by_hand():
    summary = summarise_runs(X).set_index("runs")
    assert summary["median_saving"].tolist() == pytest.approx([57.5, 60.0, 65.0])
    assert summary["mean_gain"].tolist() == pytest.approx([2.5, 5.0, 10.0])
    assert summary["mean_makespan_gain"].tolist() == pytest.approx([0.0, 5.0, 10.0])


def test_extra_runs_are_averaged_over_the_given_trainings_only():
    summary = summarise_runs(pd.concat([X, Y, rows("makespan-z", [(10.0, 4.0, (1.0, 1.0, 1.0))])]))
    assert extra_runs(summary, ["carbon-x"]).tolist() == pytest.approx([-2.5, 0.0, 5.0])
    assert extra_runs(summary, ["carbon-x", "carbon-y"]).tolist() == pytest.approx([-1.5, 0.0, 3.0])
