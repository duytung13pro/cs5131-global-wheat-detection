"""Bar chart of each model's LOSO score on every held-out farm.

    python plot_farms.py --model "Faster R-CNN" runs/cv/cv_summary.csv \
        --model "Classical baseline" runs/baseline_cv/cv_summary.csv --out figures/farms.png
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from crossval import SOURCES  # noqa: E402

COLORS = ['blue', '#c05a00', '#2f7d1f', 'purple']


def fold_scores(cv_csv):
    df = pd.read_csv(cv_csv)
    scores = df.set_index(df['split'].str.replace('loso:', '', regex=False))['map']
    missing = [s for s in SOURCES if s not in scores.index]
    if missing:
        raise ValueError(f'{cv_csv} is missing fold(s) {missing}')
    return [float(scores[s]) for s in SOURCES]


def plot(models):
    """models: [(name, [score per farm in SOURCES order])]"""
    plt.style.use('classic')
    fig, ax = plt.subplots(figsize=(10, 6), facecolor='white')
    x = np.arange(len(SOURCES))
    width = 0.8 / len(models)
    for k, (name, scores) in enumerate(models):
        pos = x - 0.4 + width * (k + 0.5)
        ax.bar(pos, scores, width, color=COLORS[k], label=name)
        for p, v in zip(pos, scores):
            ax.text(p, v + 0.01, f'{v:.2f}', ha='center', fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(SOURCES)
    ax.set_xlim(-0.6, len(SOURCES) - 0.4)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Held-out farm')
    ax.set_ylabel('Kaggle score')
    ax.set_title('LOSO score on each held-out farm')
    ax.grid(True)
    ax.legend(loc='upper left', fontsize=12)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--model', nargs=2, action='append', required=True, metavar=('NAME', 'CV_SUMMARY_CSV'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    models = [(name, fold_scores(csv)) for name, csv in args.model]
    for name, scores in models:
        print(f'{name:30s}', '  '.join(f'{s} {v:.4f}' for s, v in zip(SOURCES, scores)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plot(models).savefig(args.out, dpi=150)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
