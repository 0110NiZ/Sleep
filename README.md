# Evaluating and Improving the Robustness of AttnSleep under Simulated EEG Noise

**COMP 4330SEF · Group 7**

[Live Demo](https://sleep-lab-7qq.pages.dev/) · [Experiment Code](experiments/) · [Results](#results) · [Figures and Data](#figures-and-data) · [Reproduction](#reproduction)

## Overview

AttnSleep uses patterns in single-channel EEG to tell sleep stages apart. Noise in an overnight recording can hide those patterns. For our course project, we added Gaussian noise, baseline drift and short bursts of interference to recordings from Sleep-EDF-20 and measured how the model’s predictions changed.

We tried two ways to handle the noise. First, we cleaned the EEG before passing it to the clean-trained E1 classifier. Then we trained a separate AttnSleep model on a mix of clean and noisy EEG. We tested every method on the same segments and compared their Macro-F1 scores on both clean and noisy inputs.

## Key Findings

- **Training with noise helped the most on average.** Across the nine noisy settings, Macro-F1 rose from 58.14% for the baseline to 73.37% for E6. That’s a gain of 15.22 percentage points, with a drop of 0.84 points on clean EEG.
- **When we kept the classifier fixed, the denoising autoencoder scored highest.** Its mean noisy Macro-F1 was 69.89%, compared with 62.93% for wavelet denoising and 55.98% for band-pass filtering.
- **The choice of metric mattered.** Under medium Gaussian noise, the autoencoder came closer to the clean waveform than wavelet denoising did (5.96 vs. 6.76 µV RMSE). On those same segments, wavelet denoising gave the higher sleep-staging score (68.18% vs. 65.50% Macro-F1).

## Experimental Design

Each guide links to the code and explains how we ran that experiment.

| Experiment | What we tested |
|---|---|
| [E1 · Clean baseline](docs/E1_clean_baseline.md) | Trained one AttnSleep model per fold on clean EEG and tested it on clean EEG. |
| [E2 · Noisy baseline](docs/E2_noisy_baseline.md) | Added noise to the test segments and scored the same E1 model again. |
| [E3 · Band-pass filtering](docs/E3_bandpass.md) | Tried four passbands. Each fold’s validation scores determined which filter we reported. |
| [E4 · Wavelet denoising](docs/E4_wavelet.md) | Used wavelets to clean each segment before giving it to the E1 model. |
| [E5 · Denoising autoencoder](docs/E5_dae.md) | Trained a denoising autoencoder (DAE) to recover the clean EEG from a noisy input, then passed its output to E1. |
| [E6 · Noise augmentation](docs/E6_noise_augmentation.md) | Trained a new AttnSleep model from scratch. Each training epoch, a segment had a 50% chance of staying clean. Otherwise, it received one of the nine noise settings. |

E2–E5 all used the same fixed E1 classifier within a fold. For E6, we started with new weights and selected a new checkpoint. Its score reflects that full training setup.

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

We kept each person’s recordings together within a fold. Throughout the project, *clean* means the preprocessed EEG before we added noise.

### Noise conditions

| Noise type | Low | Medium | High |
|---|---:|---:|---:|
| Gaussian white noise · target SNR | 20 dB | 10 dB | 5 dB |
| Baseline drift · amplitude at 0.5 Hz | 10 µV | 20 µV | 40 µV |
| Oscillatory burst · amplitude scale | 1.75σ | 3.5σ | 7σ |

We scaled each burst using the standard deviation (σ) of its clean EEG segment. A burst lasted 0.5–2 seconds within a 30-second segment. [Subject splits](configs/fivefold_subject_splits.json) · [Noise settings](configs/noise_conditions_v2.json)

## Results

### Overall performance

| Method | Clean Macro-F1 (%) | Mean noisy Macro-F1 (%) |
|---|---:|---:|
| E1 / E2 · Baseline | **75.08 ± 4.32** | 58.14 ± 3.46 |
| E3 · Band-pass | 63.65 ± 7.77 | 55.98 ± 6.88 |
| E4 · Wavelet | 71.42 ± 5.78 | 62.93 ± 5.81 |
| E5 · DAE | 73.81 ± 3.61 | 69.89 ± 7.74 |
| E6 · Noise augmentation | 74.24 ± 4.73 | **73.37 ± 4.46** |

For each fold, we averaged Macro-F1 across the nine noisy settings, giving each setting equal weight. The table shows the five-fold mean ± sample standard deviation. E1 gives the clean baseline and E2 gives the noisy baseline. We calculated differences before rounding. [Full-precision comparison table](figures/tables/overall_performance.csv)

### Performance across noise conditions

![Change in Macro-F1 relative to E2 across nine noise conditions](figures/images/gain_vs_E2_by_noise_condition.png)

Each cell shows how many percentage points a method gained or lost compared with E2 on the same noisy segments. Wavelet denoising gained **44.45 points** under strong Gaussian noise. Under strong baseline drift, it fell **0.71 points below E2**, while the DAE gained **50.18 points**. [Values behind the heatmap](figures/tables/condition_deltas.csv)

## Figures and Data

| Figure | Image | Plotting code | Source data |
|---|---|---|---|
| **Report Fig. 4.1** · Three types of noise added to the same N3 segment | [PNG](results/E2_noisy_baseline/figures/eeg_noise_comparison_v2_high.png) | [Python](experiments/support/shared/visualize_noise.py) | [EEG recording](https://physionet.org/files/sleep-edfx/1.0.0/sleep-cassette/SC4001E0-PSG.edf) · [Stage labels](https://physionet.org/files/sleep-edfx/1.0.0/sleep-cassette/SC4001EC-Hypnogram.edf) · [Noise settings](configs/noise_conditions_v2.json) |
| Effect of noise strength on the baseline | [PNG](figures/images/E2_noise_impact.png) | [Python](figures/plots/E2_noise_impact.py) | [Scores by condition](figures/tables/baseline_noise.csv) · [Clean reference](figures/tables/overall_performance.csv) |
| **Report Fig. 4.3** · Clean and noisy performance across methods | [PNG](figures/images/clean_vs_noisy_macro_f1.png) | [Python](figures/plots/clean_vs_noisy_macro_f1.py) | [Five-fold means and standard deviations](figures/tables/overall_performance.csv) |
| Gains and losses relative to E2 | [PNG](figures/images/gain_vs_E2_by_noise_condition.png) | [Python](figures/plots/gain_vs_E2_by_noise_condition.py) | [Differences by noise condition](figures/tables/condition_deltas.csv) |
| **Report Fig. 4.2** · Wavelet vs. DAE under medium Gaussian noise | [PNG](figures/images/E4_E5_rmse_vs_macro_f1.png) | [Python](figures/plots/E4_E5_rmse_vs_macro_f1.py) | [Reconstruction RMSE and staging Macro-F1](figures/tables/reconstruction_case.csv) |
| F1 by sleep stage under noise | [PNG](figures/images/E2_E5_E6_f1_by_sleep_stage.png) | [Python](figures/plots/E2_E5_E6_f1_by_sleep_stage.py) | [Scores for Wake, N1, N2, N3 and REM](figures/tables/stage_f1.csv) |

[Additional comparison figures](figures/additional/) · [Original fold-level results](results/)

### Presentation figures

These are the plots we used for the group presentation. The table above links to the report versions.

| Topic | Figures | Code and data |
|---|---|---|
| E2 baseline under noise | [Sensitivity plot](figures/images/e2_baseline_sensitivity.png) · EEG examples at [low](figures/images/eeg_noise_comparison_low.png), [medium](figures/images/eeg_noise_comparison_medium.png) and [high](figures/images/eeg_noise_comparison_high.png) noise | [Sensitivity script](figures/plots/e2_baseline_sensitivity.py) · [Fold scores](results/E2_noisy_baseline/e2_per_fold.csv) · [Waveform script](experiments/support/shared/visualize_noise.py) |
| Slides 6–7 · Overall scores and gains over E2 | [Mean scores](figures/images/mean_noisy_macro_f1.png) · [Gains by condition](figures/images/noise_condition_gains_presentation.png) | [Plotting script](figures/plots/noisy_method_comparison.py) · [Overall scores](figures/tables/presentation/overall_nine_noisy.csv) · [Condition means](figures/tables/presentation/condition_fivefold_means.csv) |
| Slide 10 · F1 by sleep stage | [PNG](figures/images/stage_f1_presentation.png) | [Plotting script](figures/plots/stage_f1_from_predictions.py) · [Stage means and SDs](figures/tables/presentation/stage_f1_values.csv) · [Scores by fold and condition](figures/tables/presentation/stage_f1_per_condition.csv) · [Prediction checks](figures/metadata/stage_f1_prediction_check.json) |

The E2 sensitivity plot and slides 6–7 use saved scores. For slides 6–7, the presentation CSV rounds the E5 and E6 standard deviations to two decimals. Run the script with `--repo .` to calculate them from the fold results. The EEG examples need a preprocessed recording. To rebuild slide 10 from predictions, pass the folder of 50 original E6 prediction files with `--e6-dir`. The script reads the [E2](results/E2_noisy_baseline/e2_details.json) and [E5](results/E5_dae/) scores from this repository. [Original input hashes](figures/metadata/stage_f1_reference_sources.json)

## Interactive Demo

**[Open Sleep Lab](https://sleep-lab-7qq.pages.dev/)**

Pick a test segment and try strong Gaussian noise. Turn on the clean overlay to see how the waveform changes, then compare the predicted stages. Switch to baseline drift on the same segment to try a different kind of noise. The demo comes with its own samples and models.

### Run the demo on your computer

Download or clone the whole repository. From its root folder, run the following with Python 3.9 or later.

```bash
python demo/serve.py
```

Open `http://127.0.0.1:8766/` in a modern browser. Windows users can also double-click `demo/start_demo.bat`. [Demo controls and local setup](demo/README.md)

## Reproduction

- **Tables and five figures.** You can rebuild these directly from the [saved scores](results/), including report Figs. 4.2 and 4.3.
- **EEG waveform and model predictions.** Report Fig. 4.1 needs one preprocessed recording, `SC4001E0.npz`. To run the models on the full test set, you’ll need the preprocessed EEG and the matching weights for each method and fold.

To run a particular experiment, open its guide in [Experimental Design](#experimental-design).

### Set up the environment and prepare the data

We ran the Ubuntu experiments under WSL with Ubuntu 22.04.5, Python 3.10.12, PyTorch 2.6.0 and CUDA 12.4. We exported `requirements.txt` from that setup. A fresh install of the full list still needs checking. For the Windows CPU setup we used for wavelet denoising, see the [E4 guide](docs/E4_wavelet.md).

```bash
git clone https://github.com/0110NiZ/Sleep.git
cd Sleep
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

- **EEG data.** Place the 39 preprocessed `.npz` recordings in `data/processed/sleep-edf-20/`. [Download and preprocessing code](experiments/support/data_prep/) · [Recording checks](docs/checks/)
- **Model weights.** E2–E5 use the [E1 classifier weights](runs/clean_baseline_5fold/). The experiment guides use `Sleep_Baseline_5fold/`, with the checkpoint and matching config in each fold's folder. The five E5 autoencoders are saved as `best.pth` in `fold0` through `fold4` under [E5 results](results/E5_dae/).
- **Files we share separately.** The full processed EEG and full prediction bundles can be obtained from the group. The five E6 checkpoints are available in the [E6 weights release](https://github.com/0110NiZ/Sleep/releases/tag/e6-weights-v1). Fold-level scores and comparison tables are already in this repository.

If you downloaded a ZIP and are running E5’s baseline verification, point it to the archived E2 predictions:

```bash
export E2_REFERENCE_CSV=results/E2_noisy_baseline/predictions_with_ids.csv
```

The E5 verification records refer to the former `E3-bandpass` branch. Its [original E2 predictions at commit `c2547fb`](https://github.com/0110NiZ/Sleep/blob/c2547fb140e44f608d98067f34ba36536379612b/result/e2_v2/predictions_with_ids.csv) are still available.

### Recreate the figures

From the repository root, use Python 3.10 and choose a new output folder. These commands draw the five charts that use the saved scores.

```bash
python -m pip install -r figures/requirements.txt
python figures/make_figures.py --out results/local/report-figures
```

For **report Fig. 4.1**, place `SC4001E0.npz` in `data/processed/sleep-edf-20/`, or set `SLEEP_DATA_DIR` to the folder containing it. We used epoch index 100 (counting from zero), a 30-second N3 segment. The plot uses the high setting for all three noise types and seed 123. Run the command below from the repository root in Bash.

```bash
python - --file SC4001E0.npz --epoch 100 --level high <<'PY'
from experiments.support.shared import project_paths, visualize_noise

visualize_noise.DATA_DIR = project_paths.DATA_DIR
visualize_noise.OUTPUT_DIR = project_paths.RESULT_ROOT / "report-figures" / "images"
visualize_noise.main()
PY
```

The figure is saved as `results/local/report-figures/images/eeg_noise_comparison_high.png` with the default paths. The optional `--data-dir` flag on `make_figures.py` draws a [separate N1 example](figures/metadata/test_eeg_with_noise.json) from `SC4021E0.npz`.

### Build a comparison table from the saved results

This command reads the saved scores and writes two files to a new folder. Open `overall.csv` for the method averages or `paired_vs_e2.csv` to compare a method with E2 on the same fold and noise setting.

```bash
python experiments/support/comparison/summarize_all_experiments.py --e3 results/E3_bandpass/comparison/selected_per_fold.csv --out results/local/analysis-summary
```

For E3, the table uses the passband selected for each fold from its validation scores. The clean baseline uses the E1 CPU recheck that matches E2 Clean. [E3 selection record](results/E3_bandpass/comparison/) · [E1 reproduction record](docs/checks/reproduction/e1_comparison.json)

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
