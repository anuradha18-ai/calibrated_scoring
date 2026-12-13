# Calibrated Probability Scoring Model

Trains several classifiers, calibrates their probabilities (Platt scaling and
isotonic regression), and compares them using reliability diagrams, ECE, Brier
score and log loss.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
python run.py          # both datasets (about 1-2 minutes)
python run.py --dataset breast_cancer      # real data only (about 15 s)
python run.py --repeats 30                 # more repeated splits
pytest -q              # unit tests
```

## Layout
```
run.py                       entry point
src/calibration/config.py    seeds, split sizes, paths
src/calibration/data.py      synthetic data + train/calibration/test split
src/calibration/models.py    base models + PostHocCalibrator (Platt / isotonic)
src/calibration/metrics.py   reliability table, ECE, MCE, Brier, log loss, AUC
src/calibration/plotting.py  reliability grid, overlay, distributions, error-bar charts
src/calibration/pipeline.py  end-to-end experiment
tests/                       pytest unit tests
outputs/<dataset>/           metrics_summary.csv, metrics_per_seed.csv, figures/ (generated)
reports/report.md            written findings
```

## Design notes
- Calibrators are fitted on a **separate calibration split**, never on training data.
- Calibration is implemented explicitly (not via `CalibratedClassifierCV`) so it
  behaves the same across scikit-learn versions.
- Two datasets: the real Wisconsin breast-cancer data (bundled with scikit-learn,
  no download) and a larger synthetic churn/fraud-like set.
- Every experiment is repeated over several random splits; results are reported
  as mean ± std, and reliability plots pool the test predictions.
- All metrics are computed on held-out **test sets**; seeds are in `config.py`.
- To use your own data, add a loader to `data.py` returning `(DataFrame, labels)`
  and register it in `load_dataset` and `config.preset`.
