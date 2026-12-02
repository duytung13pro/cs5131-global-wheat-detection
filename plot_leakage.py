"""Bar chart of LOSO vs naive score for each source.

    python plot_leakage.py --model "Faster R-CNN" --naive runs/leakage/leakage_per_source.csv \
        --loso runs/cv/cv_summary.csv --out figures/leakage.png
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from crossval import SOURCES  # noqa: E402


def load_scores(naive_csv, loso_csv, seed=None):
    naive = pd.read_csv(naive_csv)
    if seed is not None:
        naive = naive[naive['seed'] == seed]
    if naive['source'].duplicated().any():
        raise ValueError(f'{naive_csv} has more than one seed; pick one with --seed')
    naive = naive.set_index('source')['naive_on_source']
    loso = pd.read_csv(loso_csv)
    loso = loso.set_index(loso['split'].str.replace('loso:', '', regex=False))['map']
    missing = [s for s in SOURCES if s not in naive.index or s not in loso.index]
    if missing:
        raise ValueError(f'no score for source(s) {missing}')
    return [float(loso[s]) for s in SOURCES], [float(naive[s]) for s in SOURCES]


def plot(loso, naive, model):
    plt.style.use('classic')
    fig, ax = plt.subplots(figsize=(10, 6), facecolor='white')
    x = np.arange(len(SOURCES))
    width = 0.35
    ax.bar(x - width / 2, loso, width, color='blue', label='LOSO (source not in training)')
    ax.bar(x + width / 2, naive, width, color='#2f7d1f', label='Naive (source in training)')
    ax.set_xticks(x)
    ax.set_xticklabels(SOURCES)
    ax.set_xlim(-0.6, len(SOURCES) - 0.4)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Source')
    ax.set_ylabel('Kaggle score')
    ax.set_title(f'{model}: LOSO vs naive split score by source')
    ax.grid(True)
    ax.legend(loc='upper left', fontsize=12)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--model', required=True, help='model name for the title')
    parser.add_argument('--naive', required=True, help="leakage.py's leakage_per_source.csv")
    parser.add_argument('--loso', required=True, help="crossval.py's cv_summary.csv")
    parser.add_argument('--seed', type=int, help='which naive seed, if the csv has several')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    loso, naive = load_scores(args.naive, args.loso, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plot(loso, naive, args.model).savefig(args.out, dpi=150)
    for s, a, b in zip(SOURCES, loso, naive):
        print(f'{s:10s} loso {a:.4f}  naive {b:.4f}  gap {b - a:+.4f}')
    print('wrote', args.out)


if __name__ == '__main__':
    main()
