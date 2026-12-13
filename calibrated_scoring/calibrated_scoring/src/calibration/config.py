"""Central configuration so experiments are reproducible and easy to tweak."""
from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "outputs"
REPORT_DIR = ROOT / "reports"

DATASETS = ("breast_cancer", "synthetic")


@dataclass(frozen=True)
class Config:
    dataset: str = "breast_cancer"
    random_state: int = 42        # base seed; repeat i uses random_state + i
    n_repeats: int = 20           # repeated random splits -> mean +/- std
    test_size: float = 0.30
    calib_size: float = 0.25      # share of the *remaining* data kept for calibration
    n_bins: int = 5               # reliability / ECE bins

    # synthetic-data settings (ignored for real datasets)
    n_samples: int = 30_000
    n_features: int = 20
    n_informative: int = 8
    n_redundant: int = 4
    positive_rate: float = 0.20
    label_noise: float = 0.03

    @property
    def output_dir(self) -> Path:
        return OUTPUT_ROOT / self.dataset

    @property
    def figure_dir(self) -> Path:
        return self.output_dir / "figures"


def preset(dataset: str, n_repeats: int | None = None) -> Config:
    """Sensible defaults per dataset (small real data -> fewer bins, more repeats)."""
    if dataset == "breast_cancer":
        cfg = Config(dataset=dataset, n_repeats=20, n_bins=5)
    elif dataset == "synthetic":
        cfg = Config(dataset=dataset, n_repeats=5, n_bins=10)
    else:
        raise ValueError(f"Unknown dataset {dataset!r}; choose from {DATASETS}")
    return replace(cfg, n_repeats=n_repeats) if n_repeats else cfg
