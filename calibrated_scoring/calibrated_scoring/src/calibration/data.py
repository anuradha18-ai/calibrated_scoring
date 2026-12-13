"""Dataset loading and train / calibration / test splitting."""
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.model_selection import train_test_split

from .config import Config


class Splits(NamedTuple):
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_calib: pd.DataFrame
    y_calib: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray


def load_breast_cancer_data() -> tuple[pd.DataFrame, np.ndarray]:
    """Wisconsin diagnostic breast-cancer data (bundled with scikit-learn, no download).

    Target is flipped so that 1 = malignant, the clinically relevant "event"
    whose probability we want to estimate (37% of cases).
    """
    data = load_breast_cancer(as_frame=True)
    return data.data, (1 - data.target.to_numpy()).astype(int)


def make_synthetic_data(cfg: Config) -> tuple[pd.DataFrame, np.ndarray]:
    """Imbalanced binary problem resembling churn / fraud scoring."""
    X, y = make_classification(
        n_samples=cfg.n_samples,
        n_features=cfg.n_features,
        n_informative=cfg.n_informative,
        n_redundant=cfg.n_redundant,
        weights=[1 - cfg.positive_rate, cfg.positive_rate],
        flip_y=cfg.label_noise,
        class_sep=0.9,
        random_state=cfg.random_state,
    )
    columns = [f"feature_{i:02d}" for i in range(cfg.n_features)]
    return pd.DataFrame(X, columns=columns), y


def load_dataset(cfg: Config) -> tuple[pd.DataFrame, np.ndarray]:
    if cfg.dataset == "breast_cancer":
        return load_breast_cancer_data()
    if cfg.dataset == "synthetic":
        return make_synthetic_data(cfg)
    raise ValueError(f"Unknown dataset {cfg.dataset!r}")


def split_dataset(X: pd.DataFrame, y: np.ndarray, cfg: Config, seed: int) -> Splits:
    """Three-way stratified split.

    The calibration set is *disjoint* from the training set: calibrating on
    data the model has already seen would hide the very over/under-confidence
    we are trying to correct.
    """
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=cfg.test_size, stratify=y, random_state=seed
    )
    X_train, X_calib, y_train, y_calib = train_test_split(
        X_rest, y_rest, test_size=cfg.calib_size, stratify=y_rest, random_state=seed
    )
    return Splits(X_train, y_train, X_calib, y_calib, X_test, y_test)
