# E5 Denoising Autoencoder Results

Across nine simulated noise conditions, the denoising autoencoder (DAE) reached **69.89% mean test Macro-F1**, 11.75 percentage points above the E2 baseline and 6.96 points above E4 wavelet denoising. On clean EEG, E5 scored **73.81%**, 1.27 points below E2.

## Results by noise condition

Scores are five-fold mean Macro-F1 (%). The E5 column also shows the sample standard deviation. Differences are calculated before rounding and reported in percentage points (pp).

| Condition | E2 baseline | E4 wavelet | E5 DAE | E5 minus E2 (pp) |
|---|---:|---:|---:|---:|
| Clean | 75.08 | 71.42 | 73.81 ± 3.61 | -1.27 |
| Gaussian_Low | 74.45 | 71.01 | 73.26 ± 4.07 | -1.19 |
| Gaussian_Medium | 49.40 | 68.18 | 65.50 ± 12.37 | +16.10 |
| Gaussian_High | 20.10 | 64.55 | 50.74 ± 26.15 | +30.64 |
| Drift_Low | 73.71 | 70.39 | 73.88 ± 3.83 | +0.17 |
| Drift_Medium | 64.03 | 60.49 | 73.54 ± 3.87 | +9.51 |
| Drift_High | 23.45 | 22.74 | 73.63 ± 4.78 | +50.18 |
| Burst_Low | 74.30 | 71.05 | 73.77 ± 3.94 | -0.53 |
| Burst_Medium | 73.26 | 70.11 | 73.13 ± 4.88 | -0.13 |
| Burst_High | 70.58 | 67.85 | 71.54 ± 6.50 | +0.97 |
| Nine-noise average | 58.14 | 62.93 | 69.89 ± 7.74 | +11.75 |

The largest gain over E2 came under strong baseline drift (+50.18 pp). Under medium Gaussian noise, the DAE recovered the waveform with a lower RMSE than wavelet denoising (5.96 vs. 6.76 µV). Wavelet denoising gave the higher sleep-staging Macro-F1 on those same segments (68.18% vs. 65.50%). Under low Gaussian noise, the DAE reduced the signal-to-noise ratio by an average of 4.92 dB.

## Results by fold

The noisy score gives each of the nine noise conditions equal weight within a fold. The selected epoch is the checkpoint chosen on validation data.

| Fold | Training epochs | Selected epoch | Clean Macro-F1 (%) | Mean noisy Macro-F1 (%) |
|---|---:|---:|---:|---:|
| 1 | 7 | 1 | 69.57 | 60.71 |
| 2 | 30 | 30 | 76.18 | 75.86 |
| 3 | 7 | 1 | 70.74 | 62.58 |
| 4 | 30 | 28 | 74.47 | 72.79 |
| 5 | 30 | 26 | 78.11 | 77.49 |

Training and validation across all five folds took 2.38 hours. CPU denoising and classification averaged 0.790 ms per 30-second EEG segment after warm-up, excluding noise generation and disk reads.
