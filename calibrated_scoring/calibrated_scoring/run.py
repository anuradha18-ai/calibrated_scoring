"""Entry point.

    python run.py                          # both datasets
    python run.py --dataset breast_cancer  # one dataset
    python run.py --repeats 30             # more repeated splits
"""
import argparse

import pandas as pd

from src.calibration.config import DATASETS, preset
from src.calibration.pipeline import run_experiment


def format_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Compact 'mean ± std' table for the console."""
    out = summary[["Model", "Variant"]].copy()
    for m in ["ECE", "Brier", "LogLoss", "ROC_AUC"]:
        out[m] = [f"{a:.4f} ± {b:.4f}" for a, b in
                  zip(summary[f"{m}_mean"], summary[f"{m}_std"])]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=[*DATASETS, "all"], default="all")
    parser.add_argument("--repeats", type=int, default=None,
                        help="number of repeated random splits (default depends on dataset)")
    args = parser.parse_args()

    pd.set_option("display.width", 200)
    datasets = DATASETS if args.dataset == "all" else (args.dataset,)
    for name in datasets:
        cfg = preset(name, args.repeats)
        summary = run_experiment(cfg)
        print(f"\n=== {name}: mean ± std over {cfg.n_repeats} splits ===")
        print(format_summary(summary).to_string(index=False))
        print(f"Artifacts written to {cfg.output_dir}\n")


if __name__ == "__main__":
    main()
