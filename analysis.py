"""Error analysis charts for the final model vs the classical baseline on the test set.

    python analysis.py --final final_test/predictions.json \
        --baseline runs/baseline_raw/baseline_test_<time> --out figures/final

Makes:
  test_scores.png     Kaggle score, AP@0.5, AP@0.75, precision, recall
  iou_curve.png       score at each IoU threshold (0.5 = finds the head, 0.95 = exact box)
  pr_curve.png        precision vs recall as the confidence cutoff moves (IoU 0.5)
  test_by_source.png  score on each test farm
  count_scatter.png   predicted vs labelled heads per image

The baseline's boxes are converted like baseline_predictions.py does (tuned cutoff, rescored above
0.5), so both models are scored at 0.5. The PR curve for the baseline uses all of its boxes.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from baseline_predictions import convert  # noqa: E402
from evaluate import evaluate, image_counts  # noqa: E402
from wheat.metric import calculate_final_score  # noqa: E402

CUTOFF = 0.5
IOUS = np.round(np.arange(0.5, 0.951, 0.05), 2)
COLORS = {'Faster R-CNN': 'blue', 'Classical baseline': '#c05a00'}


def iou_curve(predictions, ious=IOUS, cutoff=CUTOFF):
    return [calculate_final_score(predictions, cutoff, (float(t),)) for t in ious]


def pr_points(predictions, cutoffs):
    """(precision, recall) at IoU 0.5 for each cutoff."""
    out = []
    for c in cutoffs:
        tp = fp = fn = 0
        for p in predictions:
            a, b, d = image_counts(p, c)
            tp, fp, fn = tp + a, fp + b, fn + d
        out.append((tp / (tp + fp) if tp + fp else 1.0, tp / (tp + fn)))
    return out


def by_source(predictions, source_of, cutoff=CUTOFF):
    sources = sorted({source_of[p['image_id']] for p in predictions})
    return {s: calculate_final_score([p for p in predictions if source_of[p['image_id']] == s], cutoff)
            for s in sources}


def counts(predictions, cutoff=CUTOFF):
    return (np.array([len(p['gt_boxes']) for p in predictions]),
            np.array([int((p['scores'] > cutoff).sum()) for p in predictions]))


def new_axes(figsize=(9, 6)):
    plt.style.use('classic')
    fig, ax = plt.subplots(figsize=figsize, facecolor='white')
    ax.grid(True)
    return fig, ax


def grouped_bars(ax, groups, values, names):
    """values[k][i] = model k, group i"""
    x = np.arange(len(groups))
    width = 0.8 / len(names)
    for k, name in enumerate(names):
        pos = x - 0.4 + width * (k + 0.5)
        ax.bar(pos, values[k], width, color=COLORS.get(name, 'gray'), label=name)
        for p, v in zip(pos, values[k]):
            ax.text(p, v + 0.01, f'{v:.3f}', ha='center', fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(0, 1)


def make_charts(models, source_of, out):
    """models: {name: (predictions at the 0.5 cutoff, all predictions for the PR curve)}"""
    out.mkdir(parents=True, exist_ok=True)
    names = list(models)
    results = {name: evaluate(models[name][0], CUTOFF) for name in names}

    fig, ax = new_axes()
    keys = ['map', 'ap_0.5', 'ap_0.75', 'precision', 'recall']
    grouped_bars(ax, ['Kaggle score', 'AP@0.5', 'AP@0.75', 'Precision', 'Recall'],
                 [[results[n][k] for k in keys] for n in names], names)
    ax.set_title('Final test set (arvalis_3 + usask_1, 759 images)')
    ax.legend(loc='upper right', fontsize=11)
    fig.tight_layout(); fig.savefig(out / 'test_scores.png', dpi=150); plt.close(fig)

    fig, ax = new_axes()
    for name in names:
        ax.plot(IOUS, iou_curve(models[name][0]), color=COLORS.get(name, 'gray'), marker='o', lw=2, label=name)
    ax.axvspan(0.5, 0.75, color='yellow', alpha=0.2, label='IoU range in the Kaggle score')
    ax.set_xlim(0.48, 0.97); ax.set_ylim(0, 1)
    ax.set_xlabel('IoU threshold (how tight a box has to be to count)')
    ax.set_ylabel('Score at that threshold')
    ax.set_title('Test set: score vs IoU threshold')
    ax.legend(loc='upper right', fontsize=11)
    fig.tight_layout(); fig.savefig(out / 'iou_curve.png', dpi=150); plt.close(fig)

    fig, ax = new_axes((8, 7))
    for name in names:
        everything = models[name][1]
        scores = np.concatenate([p['scores'] for p in everything])
        cutoffs = np.unique(np.quantile(scores, np.linspace(0, 0.995, 40)))
        points = pr_points(everything, cutoffs)
        ax.plot([r for _, r in points], [p for p, _ in points], color=COLORS.get(name, 'gray'), lw=2, label=name)
        p, r = results[name]['precision'], results[name]['recall']
        ax.plot([r], [p], 'o', color=COLORS.get(name, 'gray'), ms=10)
        ax.annotate('cutoff used', (r, p), xytext=(8, 8), textcoords='offset points', fontsize=10)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel('Recall (labelled heads found)')
    ax.set_ylabel('Precision (boxes that are real heads)')
    ax.set_title('Test set: precision vs recall (IoU 0.5)')
    ax.legend(loc='lower left', fontsize=11)
    fig.tight_layout(); fig.savefig(out / 'pr_curve.png', dpi=150); plt.close(fig)

    per_source = {name: by_source(models[name][0], source_of) for name in names}
    sources = list(per_source[names[0]])
    fig, ax = new_axes((8, 6))
    grouped_bars(ax, sources, [[per_source[n][s] for s in sources] for n in names], names)
    ax.set_ylabel('Kaggle score')
    ax.set_title('Test set: score on each test farm')
    ax.legend(loc='upper right', fontsize=11)
    fig.tight_layout(); fig.savefig(out / 'test_by_source.png', dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, len(names), figsize=(6 * len(names), 6), facecolor='white')
    for ax, name in zip(np.atleast_1d(axes), names):
        true, pred = counts(models[name][0])
        top = max(true.max(), pred.max()) + 5
        ax.scatter(true, pred, s=12, color=COLORS.get(name, 'gray'), alpha=0.5)
        ax.plot([0, top], [0, top], 'k--', label='perfect count')
        ax.set_xlim(0, top); ax.set_ylim(0, top)
        ax.set_xlabel('Labelled heads')
        ax.set_ylabel('Predicted heads')
        ax.set_title(f'{name}: MAE {np.abs(pred - true).mean():.1f}')
        ax.grid(True)
        ax.legend(loc='upper left', fontsize=10)
    fig.tight_layout(); fig.savefig(out / 'count_scatter.png', dpi=150); plt.close(fig)
    return results, per_source


def main():
    from evaluate import load_checked, split_ids
    from wheat.annotations import load_image_table, load_marking
    from wheat.predictions import save_predictions
    from wheat.splits import load_splits

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--final', type=Path, required=True, help="test.py's predictions.json")
    parser.add_argument('--baseline', type=Path, help='baseline.py run on --split test')
    parser.add_argument('--root', default='data')
    parser.add_argument('--splits', default='splits/splits.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    marking = load_marking(args.root)
    test_ids = split_ids(load_splits(args.splits), 'test')[1]
    final = load_checked(args.final, marking, test_ids)
    models = {'Faster R-CNN': (final, final)}
    if args.baseline:
        if json.loads((args.baseline / 'metrics.json').read_text())['args']['split'] != 'test':
            raise SystemExit(f'{args.baseline} is not a test set run')
        rows = pd.read_csv(args.baseline / 'predictions.csv', dtype={'image_id': str})
        cutoff = json.loads((args.baseline / 'params.json').read_text())['score_threshold']
        loaded = []
        for c in (cutoff, -1.0):
            tmp = args.out / f'_baseline_{c}.json'
            args.out.mkdir(parents=True, exist_ok=True)
            save_predictions([{**p, 'gt_boxes': np.zeros((0, 4))} for p in convert(rows, test_ids, c)], tmp)
            loaded.append(load_checked(tmp, marking, test_ids))
            tmp.unlink()
        models['Classical baseline'] = tuple(loaded)

    table = load_image_table(args.root)
    source_of = dict(zip(table['image_id'], table['source']))
    results, per_source = make_charts(models, source_of, args.out)
    for name in models:
        r = results[name]
        print(f"{name:20s} map {r['map']:.4f}  ap.5 {r['ap_0.5']:.4f}  ap.75 {r['ap_0.75']:.4f}  "
              f"P {r['precision']:.3f}  R {r['recall']:.3f}  count mae {r['count_mae']:.2f}  "
              + '  '.join(f'{s} {v:.4f}' for s, v in per_source[name].items()))
        print(f'{name:20s} iou curve', ' '.join(f'{v:.3f}' for v in iou_curve(models[name][0])))
    print('wrote', args.out)


if __name__ == '__main__':
    main()
