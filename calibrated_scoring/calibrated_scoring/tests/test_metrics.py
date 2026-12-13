import numpy as np
import pytest

from src.calibration.metrics import expected_calibration_error, reliability_table
from src.calibration.models import PostHocCalibrator
from sklearn.linear_model import LogisticRegression


def test_ece_zero_for_perfectly_calibrated_bins():
    # 10 samples at p=0.3 with exactly 3 positives -> zero gap
    y = np.array([1, 1, 1] + [0] * 7)
    p = np.full(10, 0.3)
    assert expected_calibration_error(y, p) == pytest.approx(0.0)


def test_ece_known_value():
    # always predicts 0.9 but only 50% positive -> ECE = 0.4
    y = np.array([1, 0] * 50)
    p = np.full(100, 0.9)
    assert expected_calibration_error(y, p) == pytest.approx(0.4)


def test_reliability_handles_probability_one():
    t = reliability_table(np.array([1, 0]), np.array([1.0, 0.0]), n_bins=10)
    assert t["count"].sum() == 2


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_calibrator_outputs_valid_probabilities(method):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3))
    y = (X[:, 0] + rng.normal(size=500) > 0).astype(int)
    base = LogisticRegression().fit(X[:250], y[:250])
    cal = PostHocCalibrator(base, method).fit(X[250:], y[250:])
    p = cal.predict_proba(X)
    assert p.shape == (500, 2)
    assert np.all((p >= 0) & (p <= 1))
    assert np.allclose(p.sum(axis=1), 1)


def test_unknown_method_raises():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 2)); y = (X[:, 0] > 0).astype(int)
    base = LogisticRegression().fit(X, y)
    with pytest.raises(ValueError):
        PostHocCalibrator(base, "bogus").fit(X, y)
