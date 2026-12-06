"""Compare final E6 results with recorded E2/E4/E5, never used for selection."""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from experiments.support.shared.e2_reference import verified_e2_table



def load_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    result = {(int(r['fold']), r['condition']): r for r in rows}
    assert len(rows) == len(result) == 50, f'{path}: require 50 unique fold/condition rows'
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=ROOT / 'results/local/e6_noise_augmentation')
    args = ap.parse_args()
    methods = {
        'E2': verified_e2_table(),
        'E4': ROOT / 'results/E4_wavelet/test_per_fold.csv',
        'E5': ROOT / 'results/E5_dae/test_per_fold.csv',
        'E6': args.out / 'test_per_fold.csv'}
    tables = {m:load_csv(p) for m,p in methods.items()}
    conditions = [c['name'] for c in json.loads((ROOT / 'configs/noise_conditions_v2.json').read_text())['conditions']]
    assert all(set(t) == set(tables['E6']) for t in tables.values())
    method_names = {
        'E2': 'E2 baseline',
        'E4': 'E4 wavelet denoising',
        'E5': 'E5 denoising autoencoder',
        'E6': 'E6 noise augmentation',
    }
    noisy_scores = {}
    clean_scores = {}
    for method, table in tables.items():
        noisy_scores[method] = np.array([
            np.mean([float(table[f, c]['macro_f1_pct']) for c in conditions if c != 'Clean'])
            for f in range(5)
        ])
        clean_scores[method] = np.array([float(table[f, 'Clean']['macro_f1_pct']) for f in range(5)])

    noisy_gain = np.mean(noisy_scores['E6'] - noisy_scores['E2'])
    clean_change = np.mean(clean_scores['E6'] - clean_scores['E2'])
    lines = [
        '# E6 Noise Augmentation Results',
        '',
        f"Across nine simulated noise conditions, mean test Macro-F1 was **{np.mean(noisy_scores['E6']):.2f}%** "
        f"with noise augmentation and **{np.mean(noisy_scores['E2']):.2f}%** for the E2 baseline "
        f"({noisy_gain:+.2f} percentage points). On clean EEG, E6 scored **{np.mean(clean_scores['E6']):.2f}%** "
        f"and E2 scored **{np.mean(clean_scores['E2']):.2f}%** ({clean_change:+.2f} points).",
        '',
        '## Overall test scores',
        '',
        'Scores are five-fold mean Macro-F1 (%) ± sample standard deviation. The noisy score gives each '
        'of the nine conditions equal weight within a fold. Differences are calculated before rounding.',
        '',
        '| Method | Mean noisy Macro-F1 (%) | Clean Macro-F1 (%) |',
        '|---|---:|---:|',
    ]
    for method, name in method_names.items():
        noisy = noisy_scores[method]
        clean = clean_scores[method]
        lines.append(
            f'| {name} | {np.mean(noisy):.2f} ± {np.std(noisy, ddof=1):.2f} | '
            f'{np.mean(clean):.2f} ± {np.std(clean, ddof=1):.2f} |'
        )
    lines.extend([
        '',
        '## Results by noise condition',
        '',
        'Each difference is E6 minus the named method, in percentage points (pp).',
        '',
        '| Condition | E6 Macro-F1 (%) | E6 minus E2 (pp) | E6 minus E4 (pp) | E6 minus E5 (pp) |',
        '|---|---:|---:|---:|---:|',
    ])
    delta_rows = []
    for c in conditions:
        values = [float(tables['E6'][f,c]['macro_f1_pct']) for f in range(5)]
        deltas = []
        for m in ['E2','E4','E5']:
            diff = [values[f]-float(tables[m][f,c]['macro_f1_pct']) for f in range(5)]
            deltas.append(np.mean(diff))
            for f,d in enumerate(diff):
                delta_rows.append(dict(reference=m, condition=c, fold=f, delta_macro_f1_pp=d))
        lines.append(f'| {c} | {np.mean(values):.2f} ± {np.std(values,ddof=1):.2f} | ' + ' | '.join(f'{d:+.2f}' for d in deltas) + ' |')
    lines.extend([
        '',
        '## Mean noisy Macro-F1 differences by fold',
        '',
        '| Fold | E6 minus E2 (pp) | E6 minus E4 (pp) | E6 minus E5 (pp) |',
        '|---|---:|---:|---:|',
    ])
    for fold, score in enumerate(noisy_scores['E6']):
        differences = [score - noisy_scores[method][fold] for method in ('E2', 'E4', 'E5')]
        lines.append(f'| {fold + 1} | ' + ' | '.join(f'{value:+.2f}' for value in differences) + ' |')
    lines.extend([
        '',
        'The training sets overlap across folds, so these differences describe variation within this evaluation.',
        '',
    ])
    (args.out / 'E6_RESULT_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    with (args.out / 'paired_differences.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(delta_rows[0])); w.writeheader(); w.writerows(delta_rows)
    print(args.out / 'E6_RESULT_REPORT.md')


if __name__ == '__main__':
    main()
