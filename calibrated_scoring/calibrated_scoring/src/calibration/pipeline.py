"""End-to-end experiment: repeated splits -> train -> calibrate -> evaluate -> plot."""
import numpy as np
import pandas as pd

from . import plotting
from .config import Config
from .data import load_dataset, split_dataset
from .metrics import evaluate
from .models import build_base_models, fit_all

METRIC_COLUMNS = ["ECE", "MCE", "Brier", "LogLoss", "ROC_AUC", "Mean_Pred", "Base_Rate"]


def run_repeat(X, y, cfg: Config, seed: int):
    """One full train/calibrate/test cycle. Returns (per-variant metrics, test labels, test probs)."""
    s = split_dataset(X, y, cfg, seed)
    fitted = fit_all(build_base_models(seed), s.X_train, s.y_train, s.X_calib, s.y_calib)
    probs = {key: est.predict_proba(s.X_test)[:, 1] for key, est in fitted.items()}
    rows = [
        {"Model": m, "Variant": v, "Seed": seed, **evaluate(s.y_test, p, cfg.n_bins)}
        for (m, v), p in probs.items()
    ]
    return rows, s.y_test, probs


def summarise(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of every metric across repeats."""
    grouped = per_seed.groupby(["Model", "Variant"], sort=False)[METRIC_COLUMNS]
    summary = grouped.mean().add_suffix("_mean").join(grouped.std().add_suffix("_std"))
    return summary.reset_index()


def run_experiment(cfg: Config) -> pd.DataFrame:
    cfg.figure_dir.mkdir(parents=True, exist_ok=True)
    X, y = load_dataset(cfg)
    print(f"[{cfg.dataset}] rows={len(y)}  features={X.shape[1]}  "
          f"positive rate={y.mean():.3f}  repeats={cfg.n_repeats}")

    all_rows, pooled_y, pooled_probs = [], [], {}
    for i in range(cfg.n_repeats):
        rows, y_test, probs = run_repeat(X, y, cfg, cfg.random_state + i)
        all_rows += rows
        pooled_y.append(y_test)
        for key, p in probs.items():
            pooled_probs.setdefault(key, []).append(p)

    per_seed = pd.DataFrame(all_rows)
    summary = summarise(per_seed)
    per_seed.to_csv(cfg.output_dir / "metrics_per_seed.csv", index=False)
    summary.to_csv(cfg.output_dir / "metrics_summary.csv", index=False)

    # Reliability plots use predictions pooled over all repeats: smoother curves
    # than a single (possibly tiny) test set.
    y_all = np.concatenate(pooled_y)
    probs_all = {k: np.concatenate(v) for k, v in pooled_probs.items()}
    names = list(dict.fromkeys(per_seed["Model"]))
    suffix = f"{cfg.dataset}, {cfg.n_repeats} repeated splits pooled"
    plotting.plot_reliability_grid(probs_all, y_all, names, cfg.n_bins,
                                   cfg.figure_dir / "reliability_grid.png", suffix)
    plotting.plot_before_after_overlay(probs_all, y_all, names, cfg.n_bins,
                                       cfg.figure_dir / "before_after_overlay.png")
    plotting.plot_score_distributions(probs_all, names,
                                      cfg.figure_dir / "score_distributions.png")
    plotting.plot_metric_comparison(summary, cfg.figure_dir / "metric_comparison.png")
    return summary
