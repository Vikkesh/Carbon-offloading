"""The paper's figures, read from the result files only (docs/SCOPE.md section 18, "Figures and tables").

Each method keeps one colour in every figure, taken in order from a reference palette validated for colour-blind
readers (blue, orange, aqua, yellow, magenta, green, violet); every figure's set of colours passes the palette
checks (dev_logs/methods.md, section 23). Lines are 1.5 pt with markers ringed in the surface colour, grids are
solid hairlines, text is in ink colours and never a series colour, and every figure has a table with its numbers
(analysis/tables.py). Savings are in percent of HEFT's carbon; GiPH's seeds are shown as their mean with the lowest
and highest (SCOPE.md section 7).
"""
import json
from pathlib import Path
from typing import Dict, Iterable, Sequence, Tuple

import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .tables import HEADLINE, RULE, by_model, model_of, percent

COLOURS = {RULE: "#2a78d6", "giph": "#eb6834", "whole-job": "#1baf7a", "slack-greedy": "#eda100",
           "carbon-greedy": "#e87ba4", "exact-optimum": "#008300", "giph-carbon-blind": "#6250d6"}
NAMES = {RULE: "slack-greedy from the whole-job plan", "giph": "GiPH-carbon", "whole-job": "whole job, greenest site",
         "slack-greedy": "slack-greedy from HEFT's plan", "carbon-greedy": "carbon-greedy (no limit)",
         "exact-optimum": "exact optimum", "giph-carbon-blind": "GiPH's carbon-blind twin"}
MARKERS = {RULE: "o", "giph": "D", "whole-job": "s", "slack-greedy": "^", "carbon-greedy": "v",
           "exact-optimum": "*", "giph-carbon-blind": "P"}
INK, SECOND_INK, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"
LINE, MARKER, RING = 1.5, 6.0, 1.2  # points: line width, marker size, the surface ring around a marker
SETS = {"daggen": "daggen jobs (20 steps)", "alibaba": "Alibaba jobs (10-50 steps)",
        "small-10": "small jobs, 10 steps", "small-15": "small jobs, 15 steps"}
JOB_TYPES = ("compute-heavy", "balanced", "data-heavy")
WIDTH = 7.0  # inches: a two-column page


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": SECOND_INK, "axes.titlecolor": INK,
        "axes.titlelocation": "left", "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": MUTED,
        "ytick.labelcolor": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "legend.frameon": False, "lines.linewidth": LINE, "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round", "pdf.fonttype": 42, "axes.axisbelow": True})


def quantile_curve(values: Iterable[float], points: int = 501) -> Tuple[np.ndarray, np.ndarray]:
    """The empirical distribution as `points` quantiles: each value, and the share of cases at or below it."""
    shares = np.linspace(0, 1, points)
    return np.quantile(np.asarray(list(values), dtype=float), shares), 100 * shares


def medians(summaries: Dict[float, pd.DataFrame], test_set: str, setting: str = "main",
            job_type: str = "all") -> pd.DataFrame:
    """Per condition value x and method, with GiPH's seeds pooled: the median saving and the lowest and highest
    seed (percent)."""
    parts = []
    for x, summary in summaries.items():
        rows = summary[(summary["test_set"] == test_set) & (summary["setting"] == setting)
                       & (summary["job_type"] == job_type)]
        parts.append(by_model(rows, ["median_saving"]).assign(x=x))
    return percent(pd.concat(parts, ignore_index=True), ["median_saving", "lowest", "highest"])


def critical_split(summary: pd.DataFrame, test_set: str) -> pd.DataFrame:
    """Per method: its mean saving split into the parts from steps on and off HEFT's critical path (percent of HEFT's
    carbon; SCOPE.md 5.4, "Saving split by step"), with GiPH's seeds pooled."""
    rows = summary[(summary["test_set"] == test_set) & (summary["setting"] == "main") & (summary["job_type"] == "all")]
    split = by_model(rows, ["mean_saving", "mean_saving_off_critical"])
    return split.assign(off=100 * split["mean_saving_off_critical"],
                        on=100 * (split["mean_saving"] - split["mean_saving_off_critical"]))


def gap_medians(gap: pd.DataFrame, test_set: str, groups: int = 5) -> pd.DataFrame:
    """E6b per method and group of cases by carbon gap: the median saving (percent), with GiPH's seeds pooled as their
    mean and the lowest and highest seed."""
    rows = gap[(gap["test_set"] == test_set) & (gap["job_type"] == "all")]
    long = pd.concat([rows[["method"]].assign(test_set=test_set, group=g,
                                              median_saving=rows["median_saving_{}".format(g)])
                      for g in range(1, groups + 1)], ignore_index=True)
    out = [by_model(part, ["median_saving"]).assign(group=g) for g, part in long.groupby("group")]
    return percent(pd.concat(out, ignore_index=True), ["median_saving", "lowest", "highest"])


def checks(folder: Path) -> pd.DataFrame:
    """A GiPH training's validation checks: the run and the mean gain over the starting plan, the kept one marked."""
    with open(folder / "log.jsonl") as lines:
        rows = pd.DataFrame([line for line in map(json.loads, lines) if "mean_gain" in line])
    record = folder / "run.json"
    if record.exists():
        kept = json.loads(record.read_text())["kept"]["run"]
    else:  # stopped by the author: the best check it made
        kept = rows.loc[rows["mean_gain"].idxmax(), "run"]
    return rows[["run", "mean_gain"]].assign(kept=rows["run"] == kept)


def series(ax, table: pd.DataFrame, models: Sequence[str], x: str = "x", positions: Dict = None) -> None:
    """One line per method over `x`, markers ringed in the surface colour, GiPH's seed range as a thin bar."""
    for model in models:
        rows = table[table["model"] == model].reset_index(drop=True)
        if rows.empty:
            continue
        where = (rows[x].map(positions) if positions else rows[x]).sort_values()
        rows = rows.loc[where.index]
        ax.plot(where, rows["median_saving"], color=COLOURS[model], marker=MARKERS[model], markersize=MARKER,
                markeredgecolor=SURFACE, markeredgewidth=RING, label=NAMES[model], zorder=3)
        if (rows["seeds"] > 1).any():
            ax.vlines(where, rows["lowest"], rows["highest"], color=COLOURS[model], linewidth=0.9, zorder=2)


SEEDS = {"giph": " (mean of 3 seeds; bar: lowest to highest)"}  # how series() shows GiPH's seeds
POOLED = {"giph": " (3 seeds pooled)", "giph-carbon-blind": " (3 seeds pooled)"}  # in a distribution


def legend_below(fig, axes, models: Sequence[str]) -> None:
    handles = [plt.Line2D([], [], color=COLOURS[m], marker=MARKERS[m], markersize=MARKER, markeredgecolor=SURFACE,
                          markeredgewidth=RING, linewidth=LINE, label=NAMES[m] + SEEDS.get(m, "")) for m in models]
    fig.legend(handles=handles, loc="lower center", ncol=3 if len(handles) == 3 else 2, bbox_to_anchor=(0.5, 0.0),
               handlelength=2.2, columnspacing=1.6)


def saving_axis(ax, label: bool = True) -> None:
    if label:
        ax.set_ylabel("median saving vs HEFT (%)")


def savings_spread(cases: pd.DataFrame, models: Sequence[str]):
    """F1 (E2): each method's per-case savings as a distribution, GiPH's seeds pooled."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0), sharey=True)
    for ax, test_set in zip(axes, HEADLINE):
        rows = cases[cases["test_set"] == test_set]
        for model in models:
            x, y = quantile_curve(100 * rows.loc[rows["method"].map(model_of) == model, "saving"])
            ax.plot(x, y, color=COLOURS[model], zorder=3)
            if model == "giph-carbon-blind":  # labelled on its own tail, as its violet sits close to the rule's blue
                ax.text(-48, np.interp(-40, x, y) + 3, "carbon-blind twin", color=SECOND_INK, fontsize=7)
        ax.axvline(0, color=MUTED, linewidth=0.6, zorder=1)
        ax.text(1, 97, "HEFT", color=MUTED, fontsize=7, va="top")
        ax.set_xlim(-50, 100)
        ax.set_ylim(0, 100)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_title(SETS[test_set])
        ax.set_xlabel("saving vs HEFT (%)")
    axes[0].set_ylabel("share of cases with this saving or less (%)")
    handles = [plt.Line2D([], [], color=COLOURS[m], linewidth=LINE, label=NAMES[m] + POOLED.get(m, "")) for m in models]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    return fig


def job_types(summary: pd.DataFrame, models: Sequence[str]):
    """F2 (E4): median saving per job type, with the share of jobs that fit on the phone in time."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0), sharey=True)
    positions = {job_type: i for i, job_type in enumerate(JOB_TYPES)}
    for ax, test_set in zip(axes, HEADLINE):
        table = pd.concat([medians({job_type: summary}, test_set, job_type=job_type) for job_type in JOB_TYPES])
        series(ax, table, models, positions=positions)
        phone = summary[(summary["test_set"] == test_set) & (summary["setting"] == "main")
                        & (summary["method"] == "all-local")].set_index("job_type")["within_allowance"]
        ax.set_xticks(range(len(JOB_TYPES)))
        ax.set_xticklabels(["{}\n(CCR {})".format(t, ccr) for t, ccr in zip(JOB_TYPES, ("0.1", "1", "10"))])
        ax.set_xlim(-0.4, len(JOB_TYPES) - 0.6)
        ax.set_title("{}\njobs that fit on the phone in time: {}".format(
            SETS[test_set], " / ".join("{:.0f}%".format(100 * phone[t]) for t in JOB_TYPES)))
    saving_axis(axes[0])
    legend_below(fig, axes, models)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    return fig


def condition_panels(summaries: Dict[float, pd.DataFrame], optimum: Dict[float, pd.DataFrame], models: Sequence[str],
                     xlabel: str, ticks: Sequence[str] = None, numeric: bool = False, reference: str = None):
    """F3 and F4: median saving against a condition (network energy or allowance), for the headline test sets and,
    with the exact optimum, for the small-job sets; `reference` is a method drawn as a flat line, the same at every
    value."""
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.2), sharex=True)
    values = sorted(summaries)
    positions = None if numeric else {value: i for i, value in enumerate(values)}
    for ax, test_set in zip(axes.flat, list(HEADLINE) + ["small-10", "small-15"]):
        table = medians(summaries, test_set)
        if test_set.startswith("small"):
            table = pd.concat([table, medians(optimum, test_set)])
        series(ax, table, list(models) + (["exact-optimum"] if test_set.startswith("small") else []),
               positions=positions)
        if reference:
            level = table.loc[table["model"] == reference, "median_saving"].iloc[0]
            ax.axhline(level, color=COLOURS[reference], linewidth=1.0, zorder=2)
            ax.text(0.62, level + 1, NAMES[reference], transform=ax.get_yaxis_transform(), color=SECOND_INK,
                    fontsize=7, va="bottom", ha="left")
        ax.set_title(SETS[test_set])
        if not numeric:
            ax.set_xticks(range(len(values)))
            ax.set_xticklabels(ticks or [str(value) for value in values])
        else:
            ax.set_xticks(values)
            ax.set_xticklabels(ticks or [str(value) for value in values])
    for ax in axes[:, 0]:
        saving_axis(ax)
    for ax in axes[1]:
        ax.set_xlabel(xlabel)
    legend_below(fig, axes, list(models) + ["exact-optimum"])
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def break_even(table: pd.DataFrame, estimates: Sequence[float]):
    """F3b (C2): each job type's break-even network energy against the published estimates (log scale)."""
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    offsets = {"daggen": 0.12, "alibaba": -0.12}
    fills = {"daggen": SECOND_INK, "alibaba": SURFACE}
    for test_set, offset in offsets.items():
        rows = table[table["test_set"] == test_set].set_index("job_type").loc[list(JOB_TYPES)]
        where = np.arange(len(JOB_TYPES)) + offset
        ax.hlines(where, rows["e_star_q25"], rows["e_star_q75"], color=SECOND_INK, linewidth=1.0)
        ax.plot(rows["e_star_median"], where, linestyle="none", marker="o", markersize=MARKER, color=SECOND_INK,
                markerfacecolor=fills[test_set], markeredgewidth=1.0, label=SETS[test_set])
    for estimate in estimates:
        ax.axvline(estimate, color=MUTED, linewidth=0.8)
        ax.text(estimate, -0.48, " {:g} kWh/GB".format(estimate), color=SECOND_INK, fontsize=7, va="bottom")
    ax.set_xscale("log")
    ax.set_yticks(range(len(JOB_TYPES)))
    ax.set_yticklabels(JOB_TYPES)
    ax.set_ylim(-0.6, len(JOB_TYPES) - 0.4)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_xlabel("break-even network energy e* (kWh/GB, log scale): median and interquartile range of steps")
    fig.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def carbon_gap(gap: pd.DataFrame, models: Sequence[str]):
    """F5 (E6b): median saving in each fifth of cases ordered by the carbon gap within reach."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0), sharey=True)
    for ax, test_set in zip(axes, HEADLINE):
        table = gap_medians(gap, test_set).rename(columns={"group": "x"})
        series(ax, table, models)
        ranges = gap[(gap["test_set"] == test_set) & (gap["job_type"] == "all")].iloc[0]
        ax.set_xticks(range(1, 6))
        ax.set_xticklabels([ranges["gap_{}".format(g)] for g in range(1, 6)])
        ax.set_xlabel("carbon gap within reach (fifths of cases)")
        ax.set_title(SETS[test_set] + ", random setups")
    saving_axis(axes[0])
    legend_below(fig, axes, models)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    return fig


def scale(setups: Dict[int, pd.DataFrame], sizes: Dict[int, pd.DataFrame], bands: pd.DataFrame,
          models: Sequence[str]):
    """F6 (E9): median saving against the number of edge sites (and as many cloud regions), and against job size."""
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.2))
    for ax, test_set in zip(axes[0], HEADLINE):
        series(ax, medians(setups, test_set, setting="random"), models)
        ax.set_xticks(sorted(setups))
        ax.set_xlabel("edge sites in the setup (and as many cloud regions)")
        ax.set_title(SETS[test_set] + ", random setups")
    ax = axes[1, 0]
    series(ax, pd.concat([medians({steps: summary}, test_set) for steps, (test_set, summary) in sizes.items()]),
           models)
    ax.set_xticks(sorted(sizes))
    ax.set_xlabel("daggen job size (steps)")
    ax.set_title("daggen jobs by size")
    ax = axes[1, 1]
    labels = sorted(bands["test_set"].unique())
    series(ax, pd.concat([medians({i: bands}, label) for i, label in enumerate(labels)]), models)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([label.replace("alibaba ", "") for label in labels])
    ax.set_xlabel("Alibaba job size (steps)")
    ax.set_title("Alibaba jobs by size")
    for ax in axes[:, 0]:
        saving_axis(ax)
    legend_below(fig, axes, models)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def training(runs: Dict[str, Dict[str, Sequence[Path]]]):
    """F7: each GiPH model's validation checks against training runs, our version and the original, the kept check
    of each training marked."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0))
    units = {"giph": "validation gain (points of carbon)", "giph-carbon-blind": "validation gain (points of makespan)"}
    for ax, (model, versions) in zip(axes, runs.items()):
        for version, folders in versions.items():
            for folder in folders:
                rows = checks(folder)
                ax.plot(rows["run"], rows["mean_gain"], color=COLOURS[model], linewidth=1.0,
                        linestyle="-" if version == "ours" else (0, (3, 2)), zorder=3)
                kept = rows[rows["kept"]]
                ax.plot(kept["run"], kept["mean_gain"], linestyle="none", marker="o", markersize=MARKER - 1,
                        color=COLOURS[model], markerfacecolor=COLOURS[model] if version == "ours" else SURFACE,
                        markeredgewidth=1.0, zorder=4)
        ax.set_title(NAMES[model])
        ax.set_xlabel("training runs")
        ax.set_ylabel(units[model])
    handles = [plt.Line2D([], [], color=SECOND_INK, linewidth=1.0, label="our version (3 seeds), kept check filled"),
               plt.Line2D([], [], color=SECOND_INK, linewidth=0.9, linestyle=(0, (3, 2)),
                          label="GiPH's own update (3 seeds), kept check open")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def critical_path(summary: pd.DataFrame, models: Sequence[str]):
    """F8 (C1's W): each method's mean saving split into steps on and off HEFT's critical path, off-critical share
    at the bar's end."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4), sharey=True)
    for ax, test_set in zip(axes, HEADLINE):
        split = critical_split(summary, test_set).set_index("model").loc[list(models)]
        where = np.arange(len(models))
        ax.barh(where, split["on"], height=0.45, color=AXIS, edgecolor=SURFACE, linewidth=1.5, label="on the path")
        ax.barh(where, split["off"], left=split["on"], height=0.45, color=SECOND_INK, edgecolor=SURFACE,
                linewidth=1.5, label="off the path")
        for y, (on, off) in enumerate(zip(split["on"], split["off"])):
            ax.text(on + off + 1, y, "{:.0f}% off the path".format(100 * off / (on + off)), va="center",
                    color=SECOND_INK, fontsize=7)
        ax.set_yticks(where)
        ax.set_yticklabels([NAMES[m] + (" (mean of 3 seeds)" if m == "giph" else "") for m in models])
        ax.set_xlim(0, 100)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_xlabel("mean saving vs HEFT (%)")
        ax.set_title(SETS[test_set])
    axes[0].invert_yaxis()  # the axis is shared, so flipping it once puts the first method on top
    swatches = [matplotlib.patches.Patch(color=AXIS, label="from steps on HEFT's critical path"),
                matplotlib.patches.Patch(color=SECOND_INK, label="from steps off it")]
    fig.legend(handles=swatches, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig
