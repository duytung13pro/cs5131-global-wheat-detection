"""Error analysis for the report: every reported number, both figures, and bad-error examples.

    python error_analysis.py
    python error_analysis.py --runs runs/cv_20ep --out runs/error_analysis

Reads only the five leave-one-source-out validation folds. The test set is never touched.
Matching and scoring come from evaluate.py and wheat/metric.py (cutoff 0.5).

Writes to --out:
    report_numbers.txt     every number used in the error analysis section
    figure1_examples.png   2x2 example errors
    figure2_miss_rate.png  miss rate by head size and overlap
    examples/              the worst images for missed heads, false positives and loose boxes
    per_image.csv, per_head.csv, per_prediction.csv

Prediction types: tight (matched, IoU >= 0.75), loose_tp (matched, below 0.75), loose_fp
(unmatched, IoU 0.1-0.5 with a missed head), duplicate, partial, background (IoU < 0.1).
Missed-head types: loose (a loose_fp is on it), low_score, covered (at least half inside a kept
box), no_box. The 0.1 and 0.5 limits are our own choices.

"Pooled" counts every head or box once. "Mean of folds" weights the five sources equally.
The score repairs use the true labels, one error type at a time, so each is an upper bound and
they do not add up. The idea follows TIDE (Bolya et al., ECCV 2020); the definitions are ours.
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from crossval import SOURCES, find_fold_runs
from evaluate import (DEFAULT_CUTOFF, draw_detections, load_checked, match_boxes, save_image,
                      split_ids)
from wheat.annotations import load_marking
from wheat.metric import IOU_THRESHOLDS, calculate_final_score
from wheat.splits import load_splits

NEAR_IOU = 0.1
TIGHT_IOU = 0.75
COVERED = 0.5
MISS_TYPES = ['loose', 'low_score', 'covered', 'no_box']
PRED_TYPES = ['tight', 'loose_tp', 'loose_fp', 'duplicate', 'partial', 'background']
FIXES = ['tighten_matched', 'repair_near_misses', 'remove_other_fp', 'add_other_missed', 'all']

# ((image id, crop centre x, y), panel title). Picked by hand as illustrations, not a random sample.
EXAMPLES = [
    (('a119a31fb', 678, 267), '(a) Missed head'),
    (('efe33a573', 409, 683), '(b) False positive'),
    (('7aa682e0f', 772, 751), '(c) Box too tight'),
    (('3a67dc193', 190, 274), '(d) Box too large'),
]


def overlaps(a, b):
    """(IoU, intersection / area of a) for every pair. Same +1 pixel sizes as wheat/metric.py."""
    a, b = a.reshape(-1, 4), b.reshape(-1, 4)
    wh = np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]) + 1
    inter = np.prod(np.clip(wh, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2] + 1, axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2] + 1, axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter), inter / area_a[:, None]


def classify(gt, pred, scores):
    """Return (list of prediction dicts, list of ground-truth dicts) for one image."""
    gt, pred = gt.reshape(-1, 4), pred.reshape(-1, 4)
    m = match_boxes(gt, pred, scores, DEFAULT_CUTOFF, 0.5)
    kept = m['pred_index']
    found = m['gt_matched']
    iou, _ = overlaps(pred, gt)

    preds, loose_gt = [], set()
    for is_tp, i in zip(m['is_tp'], kept):          # highest score first
        best = iou[i].max() if len(gt) else 0.0
        if is_tp:
            # IoU with the head it was matched to is at least 0.5; the best IoU is a close stand-in
            kind = 'tight' if best >= TIGHT_IOU else 'loose_tp'
        else:
            free = [g for g in range(len(gt))
                    if not found[g] and g not in loose_gt and NEAR_IOU <= iou[i, g] < 0.5]
            if free:
                loose_gt.add(max(free, key=lambda g: iou[i, g]))
                kind = 'loose_fp'
            elif best >= 0.5:
                kind = 'duplicate'
            elif best >= NEAR_IOU:
                kind = 'partial'
            else:
                kind = 'background'
        preds.append({'type': kind, 'score': float(scores[i]), 'best_iou': float(best),
                      'box': pred[i]})

    low = np.flatnonzero(scores <= DEFAULT_CUTOFF)
    _, coverage = overlaps(gt, pred[kept])
    gts = []
    for g in range(len(gt)):
        if found[g]:
            kind = 'found'
        elif g in loose_gt:
            kind = 'loose'
        elif len(low) and iou[low, g].max() >= 0.5:
            kind = 'low_score'
        elif len(kept) and coverage[g].max() >= COVERED:
            kind = 'covered'
        else:
            kind = 'no_box'
        gts.append({'type': kind, 'box': gt[g]})
    return preds, gts


def crop(img, box, pad=0):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    return img[max(int(y1) - pad, 0):min(int(np.ceil(y2)) + pad, h),
               max(int(x1) - pad, 0):min(int(np.ceil(x2)) + pad, w)]


def sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var()) if gray.size else np.nan


def collect(root, runs_dir, marking, splits):
    """Per-image, per-head and per-prediction tables, plus each fold's raw predictions."""
    runs = find_fold_runs(runs_dir)
    missing = [s for s in SOURCES if s not in runs]
    if missing:
        raise SystemExit(f'no run for fold(s) {missing} in {runs_dir}')
    images, heads, boxes, folds = [], [], [], {}
    for source in SOURCES:
        folds[source] = load_checked(runs[source] / 'predictions.json', marking,
                                     split_ids(splits, f'loso:{source}')[1])
        print(f'{source}: {len(folds[source])} images', flush=True)
        for p in folds[source]:
            image_id, gt = p['image_id'], p['gt_boxes']
            gray = cv2.imread(str(Path(root, 'train', f'{image_id}.jpg')), cv2.IMREAD_COLOR)
            if gray is None:
                raise SystemExit(f'cannot read image {image_id}')
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
            preds, gts = classify(gt, p['pred_boxes'], p['scores'])

            row = {'source': source, 'image_id': image_id, 'n_gt': len(gt)}
            row.update({f'miss_{t}': sum(g['type'] == t for g in gts) for t in MISS_TYPES})
            row.update({f'pred_{t}': sum(d['type'] == t for d in preds) for t in PRED_TYPES})
            images.append(row)

            neighbour, _ = overlaps(gt, gt)
            np.fill_diagonal(neighbour, 0)
            for k, g in enumerate(gts):
                patch = crop(gray, g['box'])
                x1, y1, x2, y2 = g['box']
                heads.append({'source': source, 'image_id': image_id, 'type': g['type'],
                              'missed': g['type'] != 'found',
                              'size': float(np.sqrt((x2 - x1) * (y2 - y1))),
                              'overlap': float(neighbour[k].max()),
                              'sharpness': sharpness(patch),
                              'brightness': float(patch.mean()) if patch.size else np.nan,
                              'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2})
            for d in preds:
                x1, y1, x2, y2 = d['box']
                boxes.append({'source': source, 'image_id': image_id, 'type': d['type'],
                              'score': d['score'], 'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2})
    return pd.DataFrame(images), pd.DataFrame(heads), pd.DataFrame(boxes), folds


def fixed(p, which):
    """A copy of one image's predictions with the chosen error(s) repaired."""
    gt = p['gt_boxes']
    keep = p['scores'] > DEFAULT_CUTOFF
    boxes, scores = p['pred_boxes'][keep].copy(), p['scores'][keep].copy()
    m = match_boxes(gt, boxes, scores, DEFAULT_CUTOFF, 0.5)
    found = m['gt_matched']
    iou, _ = overlaps(boxes, gt)

    matched, near, other = {}, {}, []          # prediction index -> label index
    free_matched = set(np.flatnonzero(found))
    taken = set()
    for is_tp, i in zip(m['is_tp'], m['pred_index']):   # highest score first
        if is_tp:
            g = max(free_matched, key=lambda g: iou[i, g])
            free_matched.remove(g)
            matched[i] = g
            continue
        free = [g for g in range(len(gt))
                if not found[g] and g not in taken and NEAR_IOU <= iou[i, g] < 0.5]
        if free:
            near[i] = max(free, key=lambda g: iou[i, g])
            taken.add(near[i])
        else:
            other.append(i)

    if which in ('tighten_matched', 'all'):
        for i, g in matched.items():
            boxes[i] = gt[g]
    if which in ('repair_near_misses', 'all'):
        for i, g in near.items():
            boxes[i] = gt[g]
    if which in ('remove_other_fp', 'all'):
        rest = np.ones(len(boxes), bool)
        rest[other] = False
        boxes, scores = boxes[rest], scores[rest]
    if which in ('add_other_missed', 'all'):
        extra = [g for g in range(len(gt)) if not found[g] and g not in taken]
        boxes = np.vstack([boxes, gt[extra].reshape(-1, 4)])
        scores = np.concatenate([scores, np.ones(len(extra))])
    return {**p, 'pred_boxes': boxes, 'scores': scores}


def with_means(rows):
    """One row per source, plus the mean of folds and the image-weighted mean."""
    table = pd.DataFrame(rows).set_index('source')
    values, weights = table.drop(columns='images'), table['images']
    values.loc['mean_of_folds'] = values.loc[SOURCES].mean()
    values.loc['weighted_by_images'] = values.loc[SOURCES].mul(weights, axis=0).sum() / weights.sum()
    return values.T


def score_tables(folds):
    by_iou, by_fix = [], []
    for source, preds in folds.items():
        base = calculate_final_score(preds, DEFAULT_CUTOFF)
        info = {'source': source, 'images': len(preds)}
        row = {f'IoU {t:.2f}': calculate_final_score(preds, DEFAULT_CUTOFF, (t,))
               for t in IOU_THRESHOLDS}
        by_iou.append({**info, **row, 'Kaggle score': base})
        by_fix.append({**info, **{
            which: calculate_final_score([fixed(p, which) for p in preds], DEFAULT_CUTOFF) - base
            for which in FIXES}})
    return with_means(by_iou), with_means(by_fix)


def quartile(table, column):
    """Quartile 1-4 of a column, ranked within each source (1 = lowest)."""
    return np.clip(np.ceil(table.groupby('source')[column].rank(pct=True) * 4), 1, 4)


def quartile_rates(heads, factor):
    """Miss rate, one row per source and one column per quartile."""
    table = heads.assign(q=quartile(heads, factor))
    return table.groupby(['source', 'q'])['missed'].mean().unstack()


def area_ratios(heads, preds):
    """Median predicted / label area by source, pairing each box with its best-IoU label."""
    cols = ['x1', 'y1', 'x2', 'y2']
    labels = dict(tuple(heads.groupby('image_id')))
    rows = []
    for image_id, group in preds[preds['type'].isin(['loose_tp', 'loose_fp'])].groupby('image_id'):
        for kind, part in group.groupby('type'):
            g = labels[image_id]
            g = g[g['type'] == ('loose' if kind == 'loose_fp' else 'found')]
            a, b = part[cols].to_numpy(), g[cols].to_numpy()
            wh = np.clip(np.minimum(a[:, None, 2:], b[None, :, 2:])
                         - np.maximum(a[:, None, :2], b[None, :, :2]), 0, None)
            inter = wh.prod(2)
            area_a, area_b = (a[:, 2:] - a[:, :2]).prod(1), (b[:, 2:] - b[:, :2]).prod(1)
            best = (inter / (area_a[:, None] + area_b[None] - inter)).argmax(1)
            rows += [(s, kind, r) for s, r in zip(part['source'], area_a / area_b[best])]
    table = pd.DataFrame(rows, columns=['source', 'type', 'ratio'])
    return table.groupby(['source', 'type'])['ratio'].median().unstack()


def number_report(images, heads, boxes, folds):
    """The text of report_numbers.txt."""
    lines = []

    def section(title, body):
        lines.extend([f'== {title}', str(body), ''])

    def percent(counts):
        return (100 * counts / counts.sum()).round(1).to_string()

    by_iou, by_fix = score_tables(folds)
    section('Table 1: score by IoU threshold', by_iou.round(3).to_string())
    section('Table 2: score gain from repairing one error type', by_fix.round(3).to_string())
    section('Table 3: median predicted area / label area',
            area_ratios(heads, boxes).round(2).to_string())

    missed = heads[heads['missed']]
    section('Missed heads (pooled)',
            f"{len(missed):,} of {len(heads):,} labeled heads = {heads['missed'].mean():.1%}")
    section('How missed heads were missed (% of misses, pooled)',
            percent(missed['type'].value_counts().reindex(MISS_TYPES)))

    unmatched = boxes[~boxes['type'].isin(['tight', 'loose_tp'])]
    kinds = unmatched['type'].replace({'duplicate': 'other', 'partial': 'other'})
    section(f'Unmatched predictions: {len(unmatched):,} (% pooled)', percent(kinds.value_counts()))
    matched = boxes[boxes['type'].isin(['tight', 'loose_tp'])]
    section('Matched boxes with IoU below 0.75 (pooled)',
            f"{(matched['type'] == 'loose_tp').mean():.1%}")

    for factor in ['size', 'overlap', 'brightness', 'sharpness']:
        rates = quartile_rates(heads, factor)
        worst = rates.idxmax(axis=1).astype(int)
        section(f'Miss rate by head {factor} quartile (%)',
                (100 * rates).round(1).to_string()
                + '\nmean of folds: ' + str((100 * rates.mean()).round(1).tolist())
                + '\nmost missed quartile per fold: ' + str(worst.to_dict()))

    per_image = images.assign(q=quartile(images, 'n_gt'))[['image_id', 'q']]
    crowd = heads.merge(per_image, on='image_id').groupby('q')['missed'].mean()
    section('Miss rate by heads-per-image quartile (%, pooled)', (100 * crowd).round(1).to_string())

    def at_edge(d):
        return (d.x1 <= 1) | (d.y1 <= 1) | (d.x2 >= 1023) | (d.y2 >= 1023)

    rate = heads.groupby(at_edge(heads))['missed'].mean()
    background = boxes[boxes['type'] == 'background']
    section('Image border (pooled)',
            f'miss rate away from border {rate[False]:.1%}, at border {rate[True]:.1%}\n'
            f'share at border: background FPs {at_edge(background).mean():.1%}, '
            f'all predictions {at_edge(boxes).mean():.1%}')
    return '\n'.join(lines)


def figure1(heads, preds, root, out):
    fig, axes = plt.subplots(2, 2, figsize=(6, 6.2))
    for ax, ((image_id, x, y), title) in zip(axes.flat, EXAMPLES):
        img = cv2.cvtColor(cv2.imread(str(Path(root, 'train', f'{image_id}.jpg'))), cv2.COLOR_BGR2RGB)
        for r in heads[heads['image_id'] == image_id].itertuples():
            color = (255, 0, 255) if r.missed else (255, 255, 255)
            cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), color, 3)
        for r in preds[preds['image_id'] == image_id].itertuples():
            color = (0, 114, 255) if r.type in ('tight', 'loose_tp') else (230, 30, 30)
            cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), color, 3)
        x0, y0 = int(np.clip(x - 140, 0, 744)), int(np.clip(y - 140, 0, 744))
        ax.imshow(img[y0:y0 + 280, x0:x0 + 280])
        ax.set_title(title, fontsize=12)
        ax.axis('off')
    fig.tight_layout(pad=0.4)
    fig.savefig(out / 'figure1_examples.png', dpi=200)
    plt.close(fig)


def figure2(heads, out):
    fig, axes = plt.subplots(2, 1, figsize=(4.2, 4.4), sharex=True)
    titles = {'size': 'Head size', 'overlap': 'Overlap with other heads'}
    for ax, (factor, title) in zip(axes.flat, titles.items()):
        rate = quartile_rates(heads, factor).mean()          # mean of folds
        bars = ax.bar(rate.index, rate.values)
        ax.bar_label(bars, labels=[f'{v:.0%}' for v in rate.values], padding=2)
        ax.set_title(title)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_ylim(0, 0.46)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    fig.supxlabel('Quartile within source (1 = lowest)')
    fig.supylabel('Miss rate')
    fig.tight_layout()
    fig.savefig(out / 'figure2_miss_rate.png', dpi=250)
    plt.close(fig)


def worst_examples(images, folds, root, out, n):
    """Draw the images with the highest share of each error, taking each source in turn."""
    folder = out / 'examples'
    folder.mkdir(exist_ok=True)
    raw = {p['image_id']: p for preds in folds.values() for p in preds}
    missed = images[[f'miss_{t}' for t in MISS_TYPES]].sum(axis=1)
    predicted = images[[f'pred_{t}' for t in PRED_TYPES]].sum(axis=1)
    kinds = {
        'missed': (missed, images['n_gt']),
        'false_positive': (images[[f'pred_{t}' for t in PRED_TYPES[2:]]].sum(axis=1), predicted),
        'loose': (images['pred_loose_tp'] + images['pred_loose_fp'], predicted),
    }
    for name, (count, total) in kinds.items():
        ranked = images.assign(share=count / total.clip(lower=1), errors=count)
        ranked = ranked[ranked['errors'] >= 3].sort_values('share', ascending=False)
        ranked = ranked.assign(turn=ranked.groupby('source').cumcount())
        ranked = ranked.sort_values(['turn', 'share'], ascending=[True, False]).head(n)
        for i, row in enumerate(ranked.itertuples()):
            p = raw[row.image_id]
            img = cv2.imread(str(Path(root, 'train', f'{row.image_id}.jpg')))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            save_image(folder / f'worst_{name}_{i:02d}_{row.source}_{row.image_id}.png',
                       draw_detections(img, p['gt_boxes'], p['pred_boxes'], p['scores']))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--runs', default='runs/cv_20ep')
    parser.add_argument('--root', default='data')
    parser.add_argument('--splits', default='splits/splits.json')
    parser.add_argument('--out', type=Path, default=Path('runs/error_analysis'))
    parser.add_argument('--examples', type=int, default=10, help='images per error kind')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    images, heads, boxes, folds = collect(args.root, args.runs, load_marking(args.root),
                                          load_splits(args.splits))
    for name, table in [('per_image', images), ('per_head', heads), ('per_prediction', boxes)]:
        table.to_csv(args.out / f'{name}.csv', index=False)

    report = number_report(images, heads, boxes, folds)
    (args.out / 'report_numbers.txt').write_text(report)
    print('\n' + report)
    figure1(heads, boxes, args.root, args.out)
    figure2(heads, args.out)
    worst_examples(images, folds, args.root, args.out, args.examples)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
