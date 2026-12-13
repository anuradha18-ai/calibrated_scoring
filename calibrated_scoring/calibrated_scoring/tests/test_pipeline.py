import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.calibration.config import preset
from src.calibration.data import load_dataset, split_dataset
from src.calibration.models import PostHocCalibrator
from src.calibration.pipeline import run_repeat


@pytest.fixture(scope="module")
def cancer():
    cfg = preset("breast_cancer", n_repeats=1)
    X, y = load_dataset(cfg)
    return cfg, X, y


def test_splits_are_disjoint_and_stratified(cancer):
    cfg, X, y = cancer
    s = split_dataset(X, y, cfg, seed=0)
    idx = [set(d.index) for d in (s.X_train, s.X_calib, s.X_test)]
    assert not (idx[0] & idx[1]) and not (idx[0] & idx[2]) and not (idx[1] & idx[2])
    assert sum(len(i) for i in idx) == len(y)
    assert abs(s.y_train.mean() - y.mean()) < 0.03


def test_run_repeat_returns_all_variants_with_valid_metrics(cancer):
    cfg, X, y = cancer
    rows, y_test, probs = run_repeat(X, y, cfg, seed=0)
    assert len(rows) == 9  # 3 models x 3 variants
    for r in rows:
        assert 0 <= r["ECE"] <= 1 and 0.5 < r["ROC_AUC"] <= 1
    for p in probs.values():
        assert p.shape == y_test.shape and np.all((p >= 0) & (p <= 1))


def test_platt_is_monotone_so_auc_unchanged(cancer):
    cfg, X, y = cancer
    rows, _, _ = run_repeat(X, y, cfg, seed=1)
    auc = {(r["Model"], r["Variant"]): r["ROC_AUC"] for r in rows}
    for model in {m for m, _ in auc}:
        assert auc[(model, "Platt")] == pytest.approx(auc[(model, "Uncalibrated")])


def test_platt_stays_finite_on_perfectly_separable_data():
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(-5, 1, (100, 2)), rng.normal(5, 1, (100, 2))]
    y = np.r_[np.zeros(100), np.ones(100)].astype(int)
    base = LogisticRegression().fit(X, y)
    cal = PostHocCalibrator(base, "platt").fit(X, y)
    assert np.isfinite(cal.platt_a_) and np.isfinite(cal.platt_b_)
    assert np.all(np.isfinite(cal.predict_proba(X)))
