"""Bar chart of each model's score on every farm, LOSO and (optionally) naive.

    python plot_farms.py --model "Faster R-CNN" runs/cv/cv_summary.csv runs/leakage/leakage_per_source.csv \
        --model "Classical baseline" runs/baseline_cv/cv_summary.csv runs/leakage_baseline/leakage_per_source.csv \
        --out figures/farms.png

LOSO = the fold score on all images of the held-out farm. Naive = the naive model's score on that
farm's images in the naive val set (leakage.py's naive_on_source). Leave out the third file for LOSO only.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from crossval import SOURCES  # noqa: E402

HATCHES = ['', '//', 'xx', '..']


def fold_scores(cv_csv):
    df = pd.read_csv(cv_csv)
    scores = df.set_index(df['split'].str.replace('loso:', '', regex=False))['map']
    missing = [s for s in SOURCES if s not in scores.index]
    if missing:
        raise ValueError(f'{cv_csv} is missing fold(s) {missing}')
    return [float(scores[s]) for s in SOURCES]


def naive_scores(leakage_csv):
    df = pd.read_csv(leakage_csv)
    if df['source'].duplicated().any():
        raise ValueError(f'{leakage_csv} has more than one seed')
    scores = df.set_index('source')['naive_on_source']
    return [float(scores[s]) for s in SOURCES]


def plot(models, note=None):
    """models: [(name, loso scores, naive scores or None)], scores in SOURCES order"""
    plt.style.use('classic')
    fig, ax = plt.subplots(figsize=(12, 6.5), facecolor='white')
    x = np.arange(len(SOURCES))
    bars = [(f'{name}, LOSO', loso, 'blue', HATCHES[k]) for k, (name, loso, _) in enumerate(models)]
    bars += [(f'{name}, naive', naive, '#2f7d1f', HATCHES[k])
             for k, (name, _, naive) in enumerate(models) if naive is not None]
    bars.sort(key=lambda b: [m[0] for m in models].index(b[0].rsplit(',', 1)[0]))
    width = 0.8 / len(bars)
    for k, (label, scores, color, hatch) in enumerate(bars):
        pos = x - 0.4 + width * (k + 0.5)
        ax.bar(pos, scores, width, color=color, hatch=hatch, edgecolor='black',
               alpha=1.0 if not hatch else 0.55, label=label)
        for p, v in zip(pos, scores):
            ax.text(p, v + 0.01, f'{v:.2f}', ha='center', fontsize=8 if len(bars) > 2 else 10)
    ax.set_xticks(x)
    ax.set_xticklabels(SOURCES)
    ax.set_xlim(-0.6, len(SOURCES) - 0.4)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Held-out farm')
    ax.set_ylabel('Kaggle score')
    ax.set_title('Score on each farm' + (': LOSO vs naive split' if len(bars) > len(models) else ' (LOSO)'))
    ax.grid(True)
    ax.legend(loc='upper left', fontsize=12)
    if note:
        fig.text(0.01, 0.01, note, fontsize=9, va='bottom', wrap=True)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
    else:
        fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--model', nargs='+', action='append', required=True,
                        help='NAME CV_SUMMARY_CSV [LEAKAGE_PER_SOURCE_CSV]')
    parser.add_argument('--note', help='text under the chart')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    models = []
    for m in args.model:
        if len(m) not in (2, 3):
            parser.error('--model takes NAME CV_SUMMARY_CSV [LEAKAGE_PER_SOURCE_CSV]')
        models.append((m[0], fold_scores(m[1]), naive_scores(m[2]) if len(m) == 3 else None))
    for name, loso, naive in models:
        print(f'{name:30s} loso ', '  '.join(f'{v:.4f}' for v in loso))
        if naive:
            print(f'{name:30s} naive', '  '.join(f'{v:.4f}' for v in naive))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plot(models, args.note).savefig(args.out, dpi=150)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
