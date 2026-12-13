"""Visualisations: reliability diagrams, score distributions, metric comparison."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import expected_calibration_error, reliability_table

VARIANTS = ["Uncalibrated", "Platt", "Isotonic"]
COLORS = {"Uncalibrated": "#d62728", "Platt": "#1f77b4", "Isotonic": "#2ca02c"}


def plot_reliability_grid(probs: dict, y_true, model_names: list[str],
                          n_bins: int, path: Path, subtitle: str = "test set") -> None:
    """Rows = models, columns = variants; each panel is a reliability diagram
    with a count histogram underneath."""
    fig, axes = plt.subplots(
        2 * len(model_names), len(VARIANTS), figsize=(13, 5.2 * len(model_names)),
        gridspec_kw={"height_ratios": [3, 1] * len(model_names)}, sharex=True,
    )
    for r, model in enumerate(model_names):
        for c, variant in enumerate(VARIANTS):
            ax, ax_hist = axes[2 * r, c], axes[2 * r + 1, c]
            p = probs[(model, variant)]
            t = reliability_table(y_true, p, n_bins)
            ece = expected_calibration_error(y_true, p, n_bins)
            ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
            ax.plot(t["mean_predicted"], t["fraction_positive"], "o-",
                    color=COLORS[variant], label=variant)
            ax.set_title(f"{model}\n{variant}  (ECE = {ece:.3f})", fontsize=10)
            ax.set_ylim(0, 1); ax.set_xlim(0, 1)
            ax.grid(alpha=0.3)
            if c == 0:
                ax.set_ylabel("Observed fraction of positives")
            ax.legend(loc="upper left", fontsize=8)
            ax_hist.hist(p, bins=n_bins, range=(0, 1), color=COLORS[variant], alpha=0.7)
            ax_hist.set_yscale("log")
            if c == 0:
                ax_hist.set_ylabel("Count (log)")
            if r == len(model_names) - 1:
                ax_hist.set_xlabel("Mean predicted probability")
    fig.suptitle(f"Reliability diagrams: uncalibrated vs calibrated ({subtitle})",
                 fontsize=14, y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_before_after_overlay(probs: dict, y_true, model_names: list[str],
                              n_bins: int, path: Path) -> None:
    """One panel per model: all three reliability curves overlaid for direct comparison."""
    fig, axes = plt.subplots(1, len(model_names), figsize=(5.2 * len(model_names), 5),
                             sharey=True)
    for ax, model in zip(np.atleast_1d(axes), model_names):
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect")
        for variant in VARIANTS:
            t = reliability_table(y_true, probs[(model, variant)], n_bins)
            ax.plot(t["mean_predicted"], t["fraction_positive"], "o-",
                    color=COLORS[variant], label=variant)
        ax.set_title(model)
        ax.set_xlabel("Mean predicted probability")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("Observed fraction of positives")
    np.atleast_1d(axes)[0].legend()
    fig.suptitle("Uncalibrated vs calibrated reliability curves", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_score_distributions(probs: dict, model_names: list[str], path: Path) -> None:
    """Histogram of predicted probabilities before / after calibration."""
    fig, axes = plt.subplots(1, len(model_names), figsize=(5.2 * len(model_names), 4),
                             sharey=True)
    for ax, model in zip(np.atleast_1d(axes), model_names):
        for variant in VARIANTS:
            ax.hist(probs[(model, variant)], bins=30, range=(0, 1), alpha=0.45,
                    color=COLORS[variant], label=variant)
        ax.set_title(model)
        ax.set_xlabel("Predicted probability")
        ax.set_yscale("log")
    np.atleast_1d(axes)[0].set_ylabel("Count (log)")
    np.atleast_1d(axes)[0].legend()
    fig.suptitle("Distribution of predicted probabilities", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_metric_comparison(summary: pd.DataFrame, path: Path) -> None:
    """Grouped bars of mean ECE and Brier score per model/variant, with +/- 1 std error bars."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, metric in zip(axes, ["ECE", "Brier"]):
        mean = summary.pivot(index="Model", columns="Variant", values=f"{metric}_mean")[VARIANTS]
        std = summary.pivot(index="Model", columns="Variant", values=f"{metric}_std")[VARIANTS]
        mean = mean.loc[list(dict.fromkeys(summary["Model"]))]
        std = std.loc[mean.index]
        mean.plot.bar(ax=ax, yerr=std, capsize=3, rot=15,
                      color=[COLORS[v] for v in VARIANTS])
        ax.set_title(f"{metric} (mean $\\pm$ std over repeats; lower is better)", fontsize=10)
        ax.set_xlabel("")
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
