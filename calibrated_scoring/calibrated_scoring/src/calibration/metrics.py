"""Calibration and discrimination metrics."""
import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def reliability_table(y_true, y_prob, n_bins: int = 10) -> dict[str, np.ndarray]:
    """Equal-width binning of predictions.

    Returns per-bin mean predicted probability, observed positive fraction and
    sample count (empty bins are dropped).
    """
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # digitize against interior edges -> indices 0..n_bins-1 (1.0 falls in last bin)
    bin_ids = np.digitize(y_prob, edges[1:-1])
    counts = np.bincount(bin_ids, minlength=n_bins)
    sum_prob = np.bincount(bin_ids, weights=y_prob, minlength=n_bins)
    sum_true = np.bincount(bin_ids, weights=y_true, minlength=n_bins)
    keep = counts > 0
    return {
        "mean_predicted": sum_prob[keep] / counts[keep],
        "fraction_positive": sum_true[keep] / counts[keep],
        "count": counts[keep],
    }


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """ECE = sum_b (n_b / N) * |acc_b - conf_b|."""
    t = reliability_table(y_true, y_prob, n_bins)
    weights = t["count"] / t["count"].sum()
    return float(np.sum(weights * np.abs(t["fraction_positive"] - t["mean_predicted"])))


def maximum_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """MCE = worst-case bin gap."""
    t = reliability_table(y_true, y_prob, n_bins)
    return float(np.max(np.abs(t["fraction_positive"] - t["mean_predicted"])))


def evaluate(y_true, y_prob, n_bins: int = 10) -> dict[str, float]:
    """Full metric bundle for one set of probability predictions."""
    y_prob = np.clip(y_prob, 1e-12, 1 - 1e-12)
    return {
        "ECE": expected_calibration_error(y_true, y_prob, n_bins),
        "MCE": maximum_calibration_error(y_true, y_prob, n_bins),
        "Brier": brier_score_loss(y_true, y_prob),
        "LogLoss": log_loss(y_true, y_prob),
        "ROC_AUC": roc_auc_score(y_true, y_prob),
        # calibration-in-the-large: expected vs actual number of positives
        "Mean_Pred": float(np.mean(y_prob)),
        "Base_Rate": float(np.mean(y_true)),
    }
