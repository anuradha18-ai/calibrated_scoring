# Calibrated Probability Scoring: Findings Report

## 1. Setup
Two datasets are used so that the conclusions are not an artefact of one problem:

| | Real: Wisconsin breast cancer | Synthetic: churn/fraud-like |
|---|---|---|
| Rows / features | 569 / 30 | 30,000 / 20 |
| Positive class | malignant (37%) | event (21%), 3% label noise |
| Repeated random splits | 20 | 5 |
| Reliability / ECE bins | 5 (small data) | 10 |

- **Splits (stratified, repeated):** 55% train / 17.5% calibration / 30% test. The calibration set is disjoint from the training set, and every metric is computed on the test set only. Each repeat uses a different seed; tables show **mean ± std** over repeats.
- **Models:** Logistic Regression (LR), Random Forest (RF), Gaussian Naive Bayes (NB).
- **Calibrators:** Platt scaling (sigmoid on the logit score, with Platt's smoothed targets) and isotonic regression, each fitted on the calibration set only.
- **Metrics:** Expected Calibration Error (ECE), Brier score, log loss, ROC-AUC (full list in `metrics_summary.csv`).
- **Figures** (per dataset, in `outputs/<dataset>/figures/`): reliability grid, before/after overlay, score distributions, metric comparison with error bars. Reliability plots pool test predictions across repeats, which gives smoother curves than a single small test set.

## 2. Results

### Synthetic data (30,000 rows): the classic picture
| Model | Variant | ECE | Brier | Log loss | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | Uncalibrated | 0.0223 ± 0.0040 | 0.1375 | 0.4411 | 0.7413 |
| | Platt | 0.0222 ± 0.0037 | 0.1374 | 0.4412 | 0.7413 |
| | Isotonic | **0.0123 ± 0.0036** | 0.1371 | 0.4410 | 0.7395 |
| Random Forest | Uncalibrated | 0.0629 ± 0.0035 | 0.0672 | 0.2449 | 0.9419 |
| | Platt | 0.0162 ± 0.0046 | 0.0601 | 0.2219 | 0.9419 |
| | Isotonic | **0.0078 ± 0.0016** | 0.0597 | 0.2159 | 0.9408 |
| Naive Bayes | Uncalibrated | 0.0935 ± 0.0056 | 0.1499 | 0.5092 | 0.7735 |
| | Platt | **0.0138 ± 0.0046** | 0.1339 | 0.4259 | 0.7735 |
| | Isotonic | 0.0148 ± 0.0043 | 0.1341 | 0.4294 | 0.7727 |

### Real data (569 rows): a more nuanced picture
| Model | Variant | ECE | Brier | Log loss | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | Uncalibrated | **0.0206 ± 0.0047** | 0.0220 | 0.0829 | 0.9943 |
| | Platt | 0.0489 ± 0.0173 | 0.0274 | 0.1087 | 0.9943 |
| | Isotonic | 0.0258 ± 0.0169 | 0.0263 | 0.1372 | 0.9829 |
| Random Forest | Uncalibrated | 0.0401 ± 0.0120 | 0.0360 | 0.1447 | 0.9888 |
| | Platt | 0.0540 ± 0.0191 | 0.0397 | 0.1579 | 0.9888 |
| | Isotonic | **0.0331 ± 0.0146** | 0.0408 | 0.1747 | 0.9779 |
| Naive Bayes | Uncalibrated | 0.0542 ± 0.0115 | 0.0535 | 0.5494 | 0.9862 |
| | Platt | **0.0339 ± 0.0099** | 0.0427 | 0.1589 | 0.9862 |
| | Isotonic | 0.0359 ± 0.0158 | 0.0468 | 0.2072 | 0.9722 |

Per-repeat ECE is computed on only ~171 test rows and is therefore biased upward, so compare variants against each other rather than against the synthetic table. Pooled over all repeats the uncalibrated LR ECE is under 0.01.

## 3. What we observed
1. **Ranking and calibration are different properties.** On the synthetic data RF has by far the best AUC (0.94) yet an ECE of 0.063; on both datasets NB is the worst calibrated despite a high AUC.
2. **Each model fails in a characteristic way.** RF is under-confident (averaging many trees pulls scores away from 0 and 1, producing an S-shaped reliability curve). NB is over-confident (its independence assumption multiplies correlated evidence; its mean prediction on the real data, 0.353, undershoots the 0.374 base rate before calibration and 0.378 after Platt). LR is already close to calibrated because it optimises log loss directly.
3. **With enough calibration data, calibration works well.** On the synthetic data, ECE falls by roughly 85-90% for RF and NB (e.g. NB 0.094 → 0.014 with Platt), and Brier score and log loss improve at the same time.
4. **Calibration is not free, and a small calibration set can hurt.** On the 569-row dataset only ~100 rows are available for calibration. NB still benefits (ECE 0.054 → 0.034, log loss 0.55 → 0.16), but for LR and RF, which were already reasonable, Platt scaling *increased* ECE and isotonic was roughly neutral on ECE but worse on log loss and AUC. With ~100 points, calibrators mostly fit noise, and Platt's target smoothing pulls near-certain predictions away from 0/1 even though those predictions are in fact reliable. The practical lesson: always compare against the uncalibrated model on held-out data, and do not calibrate blindly.
5. **Ranking is preserved.** Platt scaling is monotone, so AUC is identical to the uncalibrated model in every case. Isotonic regression can create tied scores, which cost up to ~0.01-0.02 AUC on the small dataset.
6. **Platt vs isotonic.** Isotonic reached the lowest ECE for LR and RF on the large dataset, but it is flexible and needs more data. Platt has two parameters, is smooth and was best for NB on both datasets, whose distortion is roughly sigmoidal. Rule of thumb: Platt for small calibration sets or sigmoid-shaped distortion; isotonic when thousands of calibration rows are available.

## 4. Why calibrated scores matter in decisions
- **Thresholds on cost.** If a retention offer costs $10 and saves a $100 customer, act when P(churn) > 0.10. That rule only works if "0.10" truly means 10%. With raw NB scores the same cutoff would select the wrong people.
- **Expected-value and capacity planning.** Summing probabilities estimates the number of events; a model whose average prediction is off misstates workload.
- **Risk communication and regulation.** Clinicians, underwriters and auditors read probabilities literally ("70% risk"). Miscalibrated scores undermine trust and can breach model-risk guidelines.
- **Combining models.** Probabilities from different models can only be compared, averaged or fed into downstream systems sensibly if they share a scale.

## 5. Limitations and next steps
- ECE depends on the binning and is noisy with few samples; repeated splits and error bars mitigate but do not remove this.
- The real dataset is small and nearly separable, which limits how much any calibrator can help. A larger real dataset (e.g. credit default or churn data) would be a natural extension.
- Calibration can drift when the population changes; calibrators should be monitored and refitted.
- Possible extensions: cross-validated calibration (so no data is sacrificed to a separate split), temperature scaling, adaptive (equal-frequency) bins, gradient-boosted models.
