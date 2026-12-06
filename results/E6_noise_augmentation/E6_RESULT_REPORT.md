# E6 Noise Augmentation Results

With noise-augmented training, mean test Macro-F1 across nine simulated noise conditions rose from **58.14%** (E2 baseline) to **73.37%** (E6), a gain of **15.22 percentage points**. On clean EEG, Macro-F1 fell from **75.08%** to **74.24%**, a drop of **0.84 points**.

## Overall test scores

Scores are five-fold mean Macro-F1 (%) ± sample standard deviation. The noisy score gives each of the nine conditions equal weight within a fold. Differences are calculated before rounding.

| Method | Mean noisy Macro-F1 (%) | Clean Macro-F1 (%) |
|---|---:|---:|
| E2 baseline | 58.14 ± 3.46 | 75.08 ± 4.32 |
| E4 wavelet denoising | 62.93 ± 5.81 | 71.42 ± 5.78 |
| E5 denoising autoencoder | 69.89 ± 7.74 | 73.81 ± 3.61 |
| E6 noise augmentation | 73.37 ± 4.46 | 74.24 ± 4.73 |

## Results by noise condition

Each difference is E6 minus the named method, in percentage points (pp).

| Condition | E6 Macro-F1 (%) | E6 minus E2 (pp) | E6 minus E4 (pp) | E6 minus E5 (pp) |
|---|---:|---:|---:|---:|
| Clean | 74.24 ± 4.73 | -0.84 | +2.82 | +0.43 |
| Gaussian_Low | 73.98 ± 4.49 | -0.47 | +2.97 | +0.72 |
| Gaussian_Medium | 72.53 ± 3.90 | +23.13 | +4.35 | +7.04 |
| Gaussian_High | 70.08 ± 4.42 | +49.98 | +5.53 | +19.34 |
| Drift_Low | 74.23 ± 4.66 | +0.52 | +3.84 | +0.35 |
| Drift_Medium | 74.03 ± 4.62 | +10.00 | +13.55 | +0.49 |
| Drift_High | 73.28 ± 4.52 | +49.83 | +50.54 | -0.35 |
| Burst_Low | 74.20 ± 4.70 | -0.10 | +3.15 | +0.43 |
| Burst_Medium | 74.06 ± 4.53 | +0.79 | +3.94 | +0.93 |
| Burst_High | 73.91 ± 4.62 | +3.33 | +6.06 | +2.36 |

## Mean noisy Macro-F1 differences by fold

| Fold | E6 minus E2 (pp) | E6 minus E4 (pp) | E6 minus E5 (pp) |
|---|---:|---:|---:|
| 1 | +13.84 | +14.29 | +6.63 |
| 2 | +13.31 | +8.46 | -0.48 |
| 3 | +11.84 | +7.29 | +8.39 |
| 4 | +18.26 | +10.49 | +1.23 |
| 5 | +18.87 | +11.65 | +1.62 |

E6 scored above E2 in every fold and above E5 in four of the five folds. The training sets overlap across folds, so these differences describe variation within this evaluation.
