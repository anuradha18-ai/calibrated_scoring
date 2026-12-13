"""Base classifiers and post-hoc calibrators (Platt scaling, isotonic regression)."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_FIT_EPS = 1e-6      # logit clip while *fitting*: stops a few extreme scores dominating the fit
_PREDICT_EPS = 1e-12  # logit clip while *predicting*: small, so ranking is not collapsed into ties
_ISOTONIC_CLIP = 1e-3  # isotonic steps can hit exactly 0/1; avoid infinite log loss


def build_base_models(random_state: int) -> dict[str, BaseEstimator]:
    """Models with deliberately different calibration behaviour."""
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=random_state
        ),
        "Gaussian Naive Bayes": GaussianNB(),
    }


def _to_logit(p: np.ndarray, eps: float) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def _fit_platt(scores: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit p = sigmoid(a * logit(score) + b) by minimising log loss.

    Two-parameter logistic fit written directly with SciPy so it does not depend
    on LogisticRegression's version-specific parameters. Uses Platt's (1999)
    smoothed targets, which keep the fit finite when the calibration set is
    perfectly separable (common with small, easy datasets).
    """
    z = _to_logit(scores, _FIT_EPS)
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    y = np.where(y == 1, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))

    def neg_log_likelihood(params):
        a, b = params
        t = a * z + b
        # log(1 + exp(t)) - y*t, computed stably
        return np.mean(np.logaddexp(0.0, t) - y * t)

    result = minimize(neg_log_likelihood, x0=np.array([1.0, 0.0]), method="BFGS")
    return float(result.x[0]), float(result.x[1])


class PostHocCalibrator(BaseEstimator, ClassifierMixin):
    """Calibrate an already-fitted classifier on a held-out calibration set.

    Parameters
    ----------
    estimator : fitted classifier exposing ``predict_proba``.
    method : ``"platt"`` (sigmoid on the logit score) or ``"isotonic"``.

    Implemented explicitly (rather than via ``CalibratedClassifierCV``) so the
    behaviour is identical across scikit-learn versions and the mechanics are
    transparent.
    """

    def __init__(self, estimator, method: str = "platt"):
        self.estimator = estimator
        self.method = method

    def _score(self, X) -> np.ndarray:
        return self.estimator.predict_proba(X)[:, 1]

    def fit(self, X_calib, y_calib):
        scores = self._score(X_calib)
        if self.method == "platt":
            self.platt_a_, self.platt_b_ = _fit_platt(scores, np.asarray(y_calib))
        elif self.method == "isotonic":
            self.calibrator_ = IsotonicRegression(y_min=0.0, y_max=1.0,
                                                  out_of_bounds="clip")
            self.calibrator_.fit(scores, y_calib)
        else:
            raise ValueError(f"Unknown calibration method: {self.method!r}")
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X) -> np.ndarray:
        scores = self._score(X)
        if self.method == "platt":
            p = expit(self.platt_a_ * _to_logit(scores, _PREDICT_EPS) + self.platt_b_)
        else:
            p = np.clip(self.calibrator_.predict(scores), _ISOTONIC_CLIP, 1 - _ISOTONIC_CLIP)
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def fit_all(models: dict, X_train, y_train, X_calib, y_calib) -> dict[str, BaseEstimator]:
    """Return ``{"<model> (<variant>)": fitted_estimator}`` for every combination."""
    fitted = {}
    for name, model in models.items():
        base = clone(model).fit(X_train, y_train)
        fitted[(name, "Uncalibrated")] = base
        for method, label in (("platt", "Platt"), ("isotonic", "Isotonic")):
            fitted[(name, label)] = PostHocCalibrator(base, method).fit(X_calib, y_calib)
    return fitted
