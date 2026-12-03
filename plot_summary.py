"""Bar chart of each model's average LOSO score next to its naive split score.

    python plot_summary.py --model "Faster R-CNN" runs/cv/cv_summary.csv runs/<naive run> \
        --model "Classical baseline" runs/baseline_cv/cv_summary.csv runs/baseline_naive/<run> \
        --out figures/summary.png

LOSO = plain mean of the five fold scores (same as crossval.py). Naive = evaluate.py on the
naive run's 523 val images. Both at the fixed 0.5 cutoff. An optional 4th file per model is its
predictions.json on the test set (test.py, or baseline_predictions.py on a test run), which adds
a third bar.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from crossval import SOURCES  # noqa: E402


def loso_mean(cv_csv):
    df = pd.read_csv(cv_csv)
    scores = df.set_index(df['split'].str.replace('loso:', '', regex=False))['map']
    missing = [s for s in SOURCES if s not in scores.index]
    if missing:
        raise ValueError(f'{cv_csv} is missing fold(s) {missing}')
    return float(scores[SOURCES].mean())


def plot(models, note=None):
    """models: [(name, loso score, naive score, test score or None)]"""
    plt.style.use('classic')
    fig, ax = plt.subplots(figsize=(8, 6), facecolor='white')
    x = np.arange(len(models))
    kinds = [('LOSO (mean of 5 held-out farms)', 'blue', 1),
             ('Naive (random 80/20 split)', '#2f7d1f', 2)]
    if any(len(m) > 3 and m[3] is not None for m in models):
        kinds.append(('Final test set (759 images)', 'orange', 3))
    width = 0.7 / len(kinds)
    for k, (label, color, col) in enumerate(kinds):
        pos = x - 0.35 + width * (k + 0.5)
        values = [m[col] if len(m) > col and m[col] is not None else 0.0 for m in models]
        ax.bar(pos, values, width, color=color, label=label)
        for p, v in zip(pos, values):
            if v:
                ax.text(p, v + 0.01, f'{v:.3f}', ha='center', fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in models])
    ax.set_xlim(-0.6, len(models) - 0.4)
    ax.set_ylim(0, 1)
    ax.set_ylabel('Kaggle score')
    ax.set_title('Average score: LOSO vs naive split' + (' vs test set' if len(kinds) == 3 else ''))
    ax.grid(True)
    ax.legend(loc='upper right', fontsize=12)
    if note:
        fig.text(0.01, 0.01, note, fontsize=9, va='bottom', wrap=True)
        fig.tight_layout(rect=(0, 0.09, 1, 1))
    else:
        fig.tight_layout()
    return fig


def main():
    from evaluate import evaluate, evaluate_run, load_checked, split_ids
    from wheat.annotations import load_marking
    from wheat.splits import load_splits

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--model', nargs='+', action='append', required=True,
                        help='NAME CV_SUMMARY_CSV NAIVE_RUN [TEST_PREDICTIONS_JSON]')
    parser.add_argument('--root', default='data')
    parser.add_argument('--splits', default='splits/splits.json')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--note', help='text under the chart')
    args = parser.parse_args()

    marking, splits = load_marking(args.root), load_splits(args.splits)
    models = []
    for m in args.model:
        if len(m) not in (3, 4):
            parser.error('--model takes NAME CV_SUMMARY_CSV NAIVE_RUN [TEST_PREDICTIONS_JSON]')
        name, cv_csv, naive_run = m[:3]
        naive = evaluate_run(naive_run, marking, splits, split='naive')['map']
        test = None
        if len(m) == 4:
            test = evaluate(load_checked(m[3], marking, split_ids(splits, 'test')[1]))['map']
        models.append((name, loso_mean(cv_csv), naive, test))
        print(f'{name:30s} loso {models[-1][1]:.4f}  naive {naive:.4f}  gap {naive - models[-1][1]:+.4f}'
              + (f'  test {test:.4f}' if test is not None else ''))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plot(models, args.note).savefig(args.out, dpi=150)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
