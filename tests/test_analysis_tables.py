"""Hand-computed checks for the paper's tables (SCOPE.md section 18, "Figures and tables")."""
import json

import pandas as pd
import pytest

from carbon_offloading.analysis.tables import (RULE, by_model, c1, c2, c3_verdict, critical_path, gain_over_whole_job,
                                               model_of, optimum_record, training, verdict)


def summary(rows, setting="main"):
    """Summary rows (test_set, method, median_saving[, off_critical_share]) for all job types pooled."""
    return pd.DataFrame([dict(row, setting=setting, job_type="all") for row in rows])


def test_model_of():
    assert [model_of(m) for m in ("giph-seed1", "giph-carbon-blind-seed2", "giph-original-seed0", "whole-job")] == [
        "giph", "giph-carbon-blind", "giph-original", "whole-job"]


def test_seeds_are_pooled_into_their_model():
    rows = summary([dict(test_set="daggen", method="giph-seed{}".format(k), median_saving=v, median_seconds=s)
                    for k, (v, s) in enumerate([(0.60, 1.0), (0.62, 2.0), (0.67, 3.0)])]
                   + [dict(test_set="daggen", method="whole-job", median_saving=0.55, median_seconds=0.1)])
    table = by_model(rows, ["median_saving", "median_seconds"]).set_index("model")
    giph = table.loc["giph"]
    assert giph["median_saving"] == pytest.approx(0.63) and giph["median_seconds"] == pytest.approx(2.0)
    assert (giph["seeds"], giph["lowest"], giph["highest"]) == (3, 0.60, 0.67)
    assert table.loc["whole-job", "seeds"] == 1 and table.loc["whole-job", "lowest"] == 0.55


def test_verdict_needs_every_seed_beyond_a_point():
    assert verdict([1.5, 2.0, 1.1]) == "beats"
    assert verdict([1.5, 2.0, 0.4]) == "matches"  # one seed within a point
    assert verdict([-1.2, -2.5, -1.8]) == "trails"
    assert verdict([-0.45, -3.14, 1.09]) == "matches"  # seeds on both sides
    assert verdict([-1.0, -2.0, -3.0]) == "matches"  # exactly a point is not more than a point


def test_c3_verdict_by_hand():
    rows = [dict(test_set=t, method=RULE, median_saving=0.65) for t in ("daggen", "alibaba")]
    seeds = {"daggen": (0.68, 0.67, 0.70), "alibaba": (0.64, 0.66, 0.60)}  # +3, +2, +5 and -1, +1, -5 points
    rows += [dict(test_set=t, method="giph-seed{}".format(k), median_saving=v)
             for t, values in seeds.items() for k, v in enumerate(values)]
    table = c3_verdict({"E2": summary(rows)}, {"E2": "main"}).set_index("test_set")
    assert table.loc["daggen", ["giph-seed0", "giph-seed1", "giph-seed2"]].tolist() == pytest.approx([3.0, 2.0, 5.0])
    assert table.loc["daggen", "verdict"] == "beats" and table.loc["alibaba", "verdict"] == "matches"
    assert table.loc["alibaba", "mean"] == pytest.approx(-5 / 3)


def test_c1_by_hand():
    # daggen: the rule's median 70%, the whole-job rule's 66%: Z = 4 points. Of four cases the rule saves more in
    # two and ties in two.
    rows = []
    for test_set in ("daggen", "alibaba"):
        rows += [dict(test_set=test_set, method=RULE, median_saving=0.70, off_critical_share=0.6),
                 dict(test_set=test_set, method="slack-greedy", median_saving=0.40, off_critical_share=0.8),
                 dict(test_set=test_set, method="whole-job", median_saving=0.66, off_critical_share=0.5)]
    cases = pd.DataFrame([dict(test_set=t, position=p, job_type="balanced", setup=-1, method=m, saving=s)
                          for t in ("daggen", "alibaba") for m, savings in
                          (("whole-job", (0.5, 0.6, 0.7, 0.8)), (RULE, (0.5, 0.65, 0.7, 0.85)))
                          for p, s in enumerate(savings)])
    row = c1(summary(rows), cases).set_index("test_set").loc["daggen"]
    assert (row["x"], row["x_prime"], row["whole_job"]) == pytest.approx((70.0, 40.0, 66.0))
    assert row["z"] == pytest.approx(4.0) and (row["improved"], row["tied"]) == (50.0, 50.0)
    assert (row["w"], row["w_prime"]) == pytest.approx((60.0, 80.0))


def test_critical_path_split_keeps_each_seed():
    # the rule: a mean saving of 60% of HEFT's carbon, 40 points of it from steps off the critical path; two seeds
    # stay on their own rows
    split = critical_path(summary([
        dict(test_set="daggen", method=RULE, mean_saving=0.60, mean_saving_off_critical=0.40, off_critical_share=2 / 3),
        dict(test_set="daggen", method="giph-seed0", mean_saving=0.50, mean_saving_off_critical=0.35,
             off_critical_share=0.7),
        dict(test_set="daggen", method="giph-seed1", mean_saving=0.70, mean_saving_off_critical=0.49,
             off_critical_share=0.7)])).set_index("method")
    assert split.loc[RULE, ["mean_saving", "on", "off", "off_share"]].tolist() == pytest.approx([60, 20, 40, 200 / 3])
    assert split.loc["giph-seed1", ["on", "off"]].tolist() == pytest.approx([21, 49])
    assert len(split) == 3


def test_c2_change_across_network_energy():
    by_e_net = {e: summary([dict(test_set=t, method=m, median_saving=v) for t in ("daggen", "alibaba")
                            for m, v in ((RULE, rule), ("slack-greedy", single))])
                for e, rule, single in ((0.0, 0.70, 0.45), (0.008, 0.66, 0.37), (0.06, 0.60, 0.20))}
    row = c2(by_e_net).set_index(["test_set", "method"]).loc[("daggen", RULE)]
    assert (row["saving_at_0"], row["saving_at_0.008"], row["saving_at_0.06"]) == pytest.approx((70.0, 66.0, 60.0))
    assert row["change"] == pytest.approx(10.0)


def test_gain_over_whole_job_is_a_mean_of_case_differences():
    cases = pd.DataFrame([dict(test_set="daggen", position=p, job_type="balanced", setup=-1, method=m, saving=s)
                          for m, savings in (("whole-job", (0.5, 0.6, 0.7)), (RULE, (0.5, 0.66, 0.73)))
                          for p, s in enumerate(savings)])
    row = gain_over_whole_job({"E2": cases}, [RULE]).iloc[0]
    assert row["mean_gain"] == pytest.approx(100 * (0 + 0.06 + 0.03) / 3)  # 3 points


def test_optimum_record_by_hand():
    cases = pd.DataFrame(dict(test_set="small-10", method="exact-optimum", saving=0.5, proven_optimal=[True] * 4,
                              within_allowance=[True, True, True, False], seconds=[1.0, 2.0, 3.0, 10.0]))
    row = optimum_record(cases).iloc[0]
    assert (row["cases"], row["proven_optimal"], row["within_allowance"]) == (4, 100.0, 75.0)
    assert (row["median_seconds"], row["longest_seconds"]) == (2.5, 10.0)


def write_training(root, name, checks, runs, record=None):
    folder = root / name
    folder.mkdir()
    lines = [dict(run=r, mean_gain=g) for r, g in checks] + [dict(run=r, gain=0.0) for r in range(runs)]
    (folder / "log.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    if record:
        (folder / "run.json").write_text(json.dumps(record))
    return folder


def test_training_history_reads_how_each_training_ended(tmp_path):
    finished = write_training(tmp_path, "carbon-lr0.003-seed1", [(0, 0.7), (1000, 4.1)], 6000,
                              dict(kept=dict(run=1000, mean_gain=4.1, training_runs=6000), invalid_numbers=None))
    crashed = write_training(tmp_path, "makespan-lr0.03-seed0", [(0, 4.3)], 4678,
                             dict(kept=dict(run=0, mean_gain=4.3, training_runs=4678), invalid_numbers=dict(run=4678)))
    stopped = write_training(tmp_path, "carbon-lr0.01-seed0-without-carbon-change", [(0, 0.7), (1000, 0.4)], 1500)
    row = training(finished, "ours", 20000)
    assert (row["objective"], row["learning_rate"], row["seed"], row["what_if_input"]) == ("carbon", 0.003, 1, True)
    assert (row["kept_run"], row["kept_gain"], row["runs"], row["ended"]) == (1000, 4.1, 6000,
                                                                              "five checks without a new best")
    assert training(crashed, "ours", 20000)["ended"] == "invalid numbers at run 4678"
    row = training(stopped, "ours", 20000)
    assert (row["what_if_input"], row["kept_gain"], row["runs"], row["ended"]) == (False, 0.7, 1500,
                                                                                   "stopped by the author")
