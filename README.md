# Robust EEG Sleep Staging with AttnSleep

**Hong Kong Metropolitan University · COMP 4330SEF · Group 7**

A comparison of EEG denoising and noise-augmented training for automatic sleep staging.

[Live Demo](https://sleep-lab-7qq.pages.dev/) · [Experiment Code](experiments/) · [Results](#results) · [Figures and Data](#figures-and-data) · [Reproduction](#reproduction)

## Overview

How well can a sleep-staging model recognize sleep stages when the EEG gets noisy? We tested AttnSleep on single-channel EEG from Sleep-EDF-20 and compared two approaches. The first cleans the signal before passing it to the original classifier. The second trains a new classifier on both clean and noisy EEG.

We evaluated the methods on the same test segments under nine simulated noise conditions. We also tested each method on clean EEG to see whether improving performance under noise came at a cost.

## Key Findings

- **Noise-augmented training gave the highest average score on noisy EEG.** Mean noisy Macro-F1 rose from 58.14% for the baseline to 73.37% for noise augmentation. This was a gain of **15.22 percentage points**, with a **0.84-point drop** on clean EEG. Differences were calculated from the unrounded scores.
- **The denoising autoencoder performed best when the classifier stayed frozen.** It reached **69.89%** mean noisy Macro-F1, ahead of wavelet denoising (62.93%) and band-pass filtering (55.98%).
- **Waveform recovery and sleep staging sometimes favored different methods.** Under medium Gaussian noise, the autoencoder had a lower reconstruction error than wavelet denoising (5.96 vs. 6.76 µV), but wavelet denoising gave the higher staging Macro-F1 (68.18% vs. 65.50%).

![Clean and mean noisy Macro-F1 across the five methods](figures/images/clean_vs_noisy_macro_f1.png)

## Experimental Design

Each experiment name links to its guide, including the code, required inputs and run instructions.

| Experiment | What we tested |
|---|---|
| [E1 · Clean baseline](docs/E1_clean_baseline.md) | Train one AttnSleep classifier per fold on clean EEG and measure its clean test performance. |
| [E2 · Noisy baseline](docs/E2_noisy_baseline.md) | Add noise to the test EEG and evaluate the same frozen E1 classifier. |
| [E3 · Band-pass filtering](docs/E3_bandpass.md) | Compare four passbands and report the test result for the filter selected from each fold’s validation scores. |
| [E4 · Wavelet denoising](docs/E4_wavelet.md) | Apply wavelet denoising before passing the EEG to the frozen classifier. |
| [E5 · Denoising autoencoder](docs/E5_dae.md) | Train a denoising autoencoder (DAE) on noisy–clean EEG pairs, then classify the reconstructed signal. |
| [E6 · Noise augmentation](docs/E6_noise_augmentation.md) | Train AttnSleep from scratch. In each training epoch, a segment has a 50% chance of staying clean. Otherwise, it receives one of the nine noise conditions. |

E2–E5 use the E1 classifier from the corresponding fold. E6 learns its own classifier, so its result reflects the full training strategy, including initialization and checkpoint selection.

## Dataset and Evaluation

| Item | Setting |
|---|---|
| Dataset | Sleep-EDF-20, a subset of Sleep-EDF Expanded |
| EEG | Single-channel Fpz–Cz |
| Recordings | 39 overnight recordings from 20 participants |
| Test coverage across five folds | 42,308 labeled 30-second EEG segments |
| Sleep stages | Wake, N1, N2, N3 and REM |
| Evaluation | Five subject-wise folds, each with 12 training, 4 validation and 4 test participants |
| Primary metric | Macro-F1, giving equal weight to each of the five sleep stages |

Within each fold, all recordings from one participant stayed in the same split. *Clean* refers to the preprocessed EEG before synthetic noise was added.

### Noise conditions

| Noise type | Low | Medium | High |
|---|---:|---:|---:|
| Gaussian white noise · target SNR | 20 dB | 10 dB | 5 dB |
| Baseline drift · amplitude at 0.5 Hz | 10 µV | 20 µV | 40 µV |
| Oscillatory burst · amplitude scale | 1.75σ | 3.5σ | 7σ |

Here, σ is the standard deviation of the clean EEG segment. Each burst lasted 0.5–2 seconds within a 30-second segment. All methods evaluated under noise received the same noisy test inputs. [Subject splits](configs/fivefold_subject_splits.json) · [Noise settings](configs/noise_conditions_v2.json)

## Results

### Overall performance

| Method | Clean Macro-F1 (%) | Mean noisy Macro-F1 (%) |
|---|---:|---:|
| E1 / E2 · Baseline | **75.08 ± 4.32** | 58.14 ± 3.46 |
| E3 · Band-pass | 63.65 ± 7.77 | 55.98 ± 6.88 |
| E4 · Wavelet | 71.42 ± 5.78 | 62.93 ± 5.81 |
| E5 · DAE | 73.81 ± 3.61 | 69.89 ± 7.74 |
| E6 · Noise augmentation | 74.24 ± 4.73 | **73.37 ± 4.46** |

Values are means ± sample standard deviations across five folds. For each fold, we first averaged Macro-F1 equally across the nine noisy conditions. In the baseline row, E1 supplies the clean score and E2 supplies the noisy score. [Full-precision comparison table](figures/tables/overall_performance.csv)

### Performance across noise conditions

![Change in Macro-F1 relative to E2 across nine noise conditions](figures/images/gain_vs_E2_by_noise_condition.png)

Each cell shows the change in Macro-F1 relative to E2 under the same noise condition, in percentage points. Wavelet denoising gained **44.45 points** under strong Gaussian noise and scored **0.71 points below E2** under strong baseline drift. Under that same drift condition, the DAE gained **50.18 points** over E2. The type of noise mattered when choosing how to clean the signal. [Values behind the heatmap](figures/tables/condition_deltas.csv)

## Figures and Data

| Figure | Image | Plotting code | Source data |
|---|---|---|---|
| One EEG segment under three types of noise | [PNG](figures/images/test_eeg_with_noise.png) | [Python](figures/plots/test_eeg_with_noise.py) | [EEG recording](https://physionet.org/content/sleep-edfx/1.0.0/sleep-cassette/SC4021E0-PSG.edf) · [Stage labels](https://physionet.org/content/sleep-edfx/1.0.0/sleep-cassette/SC4021EH-Hypnogram.edf) · [Segment and noise settings](figures/metadata/test_eeg_with_noise.json) |
| Effect of noise strength on the baseline | [PNG](figures/images/E2_noise_impact.png) | [Python](figures/plots/E2_noise_impact.py) | [Scores by condition](figures/tables/baseline_noise.csv) · [Clean reference](figures/tables/overall_performance.csv) |
| Clean and noisy performance across methods | [PNG](figures/images/clean_vs_noisy_macro_f1.png) | [Python](figures/plots/clean_vs_noisy_macro_f1.py) | [Five-fold means and standard deviations](figures/tables/overall_performance.csv) |
| Gains and losses relative to E2 | [PNG](figures/images/gain_vs_E2_by_noise_condition.png) | [Python](figures/plots/gain_vs_E2_by_noise_condition.py) | [Differences by noise condition](figures/tables/condition_deltas.csv) |
| Wavelet vs. DAE under medium Gaussian noise | [PNG](figures/images/E4_E5_rmse_vs_macro_f1.png) | [Python](figures/plots/E4_E5_rmse_vs_macro_f1.py) | [Reconstruction RMSE and staging Macro-F1](figures/tables/reconstruction_case.csv) |
| F1 by sleep stage under noise | [PNG](figures/images/E2_E5_E6_f1_by_sleep_stage.png) | [Python](figures/plots/E2_E5_E6_f1_by_sleep_stage.py) | [Scores for Wake, N1, N2, N3 and REM](figures/tables/stage_f1.csv) |

[Additional PDF and SVG figures](figures/additional/) · [Original fold-level results](results/)

## Interactive Demo

**[Open Sleep Lab](https://sleep-lab-7qq.pages.dev/)**

Choose a test segment and a noise condition to see how the waveform and predicted sleep stage change. You can overlay the clean signal and compare all six experiment paths on the same segment. The demo includes its own samples and models.

<details>
<summary><strong>Run the demo on your computer</strong></summary>

Download or clone the whole repository. From the repository root, start the local server with Python 3.9 or later:

```bash
python demo/serve.py
```

Open `http://127.0.0.1:8766/` in a modern browser. Windows users can also double-click `demo/start_demo.bat`. [Demo controls and local setup](demo/README.md)

</details>

## Reproduction

Use the individual guides in [Experimental Design](#experimental-design) to run E1–E6. The shared setup and figure commands are below.

<details>
<summary><strong>Set up the environment and prepare the data</strong></summary>

For the Ubuntu experiments, we used Python 3.10.12 on Ubuntu 22.04.5 under WSL, with PyTorch 2.6.0 and CUDA 12.4. The [E4 guide](docs/E4_wavelet.md) also documents the Windows CPU environment used for the original wavelet experiment. The dependency list records our working environment. A fresh installation of the full list still needs independent verification.

```bash
git clone https://github.com/0110NiZ/Sleep.git
cd Sleep
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

- **EEG data.** Place the 39 preprocessed `.npz` recordings in `data/processed/sleep-edf-20/`. [Download and preprocessing code](experiments/support/data_prep/) · [Recording checks](docs/checks/)
- **Model weights.** To reproduce the original E2–E5 predictions, obtain the five E1 checkpoints and matching configs from the group. Place them under `Sleep_Baseline_5fold/`, with one `best_validation_macro_f1.pth` per fold. E5 also uses its trained DAE for each fold. E6 uses its own five trained classifiers.
- **Files shared separately.** The group distributes the full processed EEG, original checkpoints and full prediction bundles separately. The repository contains the fold-level results and comparison tables.

If you downloaded a ZIP and are running E5’s baseline verification, point it to the archived E2 predictions:

```bash
export E2_REFERENCE_CSV=results/E2_noisy_baseline/predictions_with_ids.csv
```

</details>

<details>
<summary><strong>Recreate the figures</strong></summary>

From the repository root, use Python 3.10 and a fresh output directory. The first command sequence generates five charts directly from the saved scores.

```bash
python -m pip install -r figures/requirements.txt
python figures/make_figures.py --out results/local/report-figures
```

To generate all six figures, including the EEG waveform, provide the folder containing the preprocessed recording `SC4021E0.npz`. The example uses segment 100 (zero-based), labeled N1, from test fold 0.

```bash
python figures/make_figures.py --out results/local/report-figures-with-eeg --data-dir data/processed/sleep-edf-20
```

The output contains the PNG images and CSV tables. The six-figure run also saves the waveform’s sample ID and noise settings.

</details>

<details>
<summary><strong>Build a comparison table from the saved results</strong></summary>

This command reads the archived fold scores and writes `overall.csv` and `paired_vs_e2.csv` to a fresh output directory.

```bash
python experiments/support/comparison/summarize_all_experiments.py --e3 results/E3_bandpass/comparison/selected_per_fold.csv --out results/local/analysis-summary
```

For E3, the table uses the passband selected for each fold from its validation scores. The clean baseline uses the E1 CPU recheck that matches E2 Clean. [E3 selection record](results/E3_bandpass/comparison/) · [E1 reproduction record](docs/checks/reproduction/e1_comparison.json)

</details>

## Team and Acknowledgements

We worked on the E1 clean baseline together.

| Member | Main contribution |
|---|---|
| MAI Zilin | E2 · Noise generation and baseline evaluation |
| YAN Xiyu | E3 · Band-pass filtering |
| TANG Wanqiao | E4 · Wavelet denoising |
| NIE Zhidan | E5 · Denoising autoencoder and team coordination |
| LIN Keying | E6 · Noise-augmented training |

Our project builds on [AttnSleep by Eldele et al.](https://doi.org/10.1109/TNSRE.2021.3076234) and uses recordings from the [Sleep-EDF Expanded database on PhysioNet](https://physionet.org/content/sleep-edfx/1.0.0/). The repository includes the [original AttnSleep implementation](AttnSleep/), its [MIT license](AttnSleep/LICENSE) and [our compatibility patch](patches/author_compatibility.patch).
