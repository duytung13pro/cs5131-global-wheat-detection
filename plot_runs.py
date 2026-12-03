"""Compare a few runs on the same split side by side (e.g. with and without augmentation).

    python plot_runs.py --cv "No augmentation" runs/cv/cv_summary.csv loso:arvalis_2 \
        --run "With augmentation" runs/aug/loso_arvalis_2_aug_<time> --out figures/aug.png

--cv takes one row of a crossval cv_summary.csv, --run scores a finished run with evaluate.py.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

KEYS = ['map', 'ap_0.5', 'ap_0.75', 'precision', 'recall']
LABELS = ['Kaggle score', 'AP@0.5', 'AP@0.75', 'Precision', 'Recall']
COLORS = ['blue', 'orange', '#2f7d1f', 'purple']


def cv_row(cv_csv, split):
    df = pd.read_csv(cv_csv)
    rows = df[df['split'] == split]
    if len(rows) != 1:
        raise ValueError(f'{cv_csv} has {len(rows)} rows for {split}')
    return {k: float(rows.iloc[0][k]) for k in KEYS}


def plot(runs, title):
    """runs: [(name, {metric: value})]"""
    plt.style.use('classic')
    fig, ax = plt.subplots(figsize=(9, 6), facecolor='white')
    x = np.arange(len(KEYS))
    width = 0.8 / len(runs)
    for k, (name, metrics) in enumerate(runs):
        pos = x - 0.4 + width * (k + 0.5)
        values = [metrics[key] for key in KEYS]
        ax.bar(pos, values, width, color=COLORS[k % len(COLORS)], label=name)
        for p, v in zip(pos, values):
            ax.text(p, v + 0.01, f'{v:.3f}', ha='center', fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS)
    ax.set_xlim(-0.6, len(KEYS) - 0.4)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.grid(True)
    ax.legend(loc='upper right', fontsize=11)
    fig.tight_layout()
    return fig


def main():
    from evaluate import evaluate_run
    from wheat.annotations import load_marking
    from wheat.splits import load_splits

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--cv', nargs=3, action='append', default=[], metavar=('NAME', 'CV_SUMMARY_CSV', 'SPLIT'))
    parser.add_argument('--run', nargs=2, action='append', default=[], metavar=('NAME', 'RUN_DIR'))
    parser.add_argument('--title', default='')
    parser.add_argument('--root', default='data')
    parser.add_argument('--splits', default='splits/splits.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    runs = [(name, cv_row(csv, split)) for name, csv, split in args.cv]
    marking, splits = load_marking(args.root), load_splits(args.splits)
    runs += [(name, evaluate_run(run_dir, marking, splits)) for name, run_dir in args.run]
    for name, m in runs:
        print(f'{name:30s}', '  '.join(f'{k} {m[k]:.4f}' for k in KEYS))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plot(runs, args.title).savefig(args.out, dpi=150)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
