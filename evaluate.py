"""Evaluation for the wheat detector: Kaggle mAP, precision / recall / F1, count errors, box drawing.

A "predictions" object is a list of dicts, the same thing train.predict() returns:

    {'image_id': str,
     'gt_boxes':   (G, 4) float,   # [xmin, ymin, xmax, ymax]
     'pred_boxes': (P, 4) float,   # same format
     'scores':     (P,)   float}   # confidence of each predicted box

Saved predictions are the predictions.json files from train.py / predict.py / test.py (see
wheat/predictions.py). They hold every detection, with no score cutoff, and no ground truth.
load_checked() reads one, adds the ground truth from train.csv, and checks that the image ids are
exactly the ids of the split it was made for. An image where the model found nothing is still a row
in the file (empty boxes), and is still scored.

    python evaluate.py runs/<run folder>          # score a finished run on its own validation fold

The scoring itself is not redone here. IoU, matching and the per-image score all come from
wheat/metric.py (calculate_iou, find_best_match, calculate_final_score), so the numbers agree with
the Kaggle score by construction. This file only adds what metric.py does not return: which box was
a hit or a miss (for TP / FP / FN, precision / recall / F1 and drawing), count errors, cutoff sweeps
and the id checks.

The learned model is scored at the fixed cutoff DEFAULT_CUTOFF = 0.5. Do not pick a cutoff by
looking at validation or test scores. sweep_cutoffs() is for plots and error analysis only.

Conventions (the same as metric.py):
- a box is kept if score > cutoff
- kept boxes are matched in order of confidence, each to the unmatched ground-truth box with the
  highest IoU, and counted as a hit if that IoU >= the IoU threshold
- IoU uses Kaggle's "+1 pixel" box size

Two different things are both called "precision":
- `map` / `ap_*` are the Kaggle score: per image TP / (TP + FP + FN), averaged over images
- `precision` is the usual TP / (TP + FP), with TP, FP, FN added up over all images
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from wheat.metric import IOU_THRESHOLDS, calculate_final_score, find_best_match
# one saved format for the whole repo: JSON, no ground truth (re-exported so callers can import
# everything from here)
from wheat.predictions import load_predictions, save_predictions  # noqa: F401

DEFAULT_CUTOFF = 0.5

# RGB colours used by draw_detections
COLOR_TP = (0, 114, 255)      # predicted box that matched a ground-truth box
COLOR_FP = (230, 30, 30)      # predicted box with no ground-truth box
COLOR_FN = (255, 0, 255)      # ground-truth box nobody found
COLOR_GT = (255, 255, 255)    # every ground-truth box, drawn thin underneath
COLOR_LOW = (150, 150, 150)   # predictions below the cutoff (optional)


def _boxes(boxes):
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 4)


# ---------------------------------------------------------------- matching

def match_boxes(gt_boxes, pred_boxes, scores, cutoff=DEFAULT_CUTOFF, iou_threshold=0.5):
    """Match the kept predictions to ground truth at one IoU threshold.

    Same loop as metric.calculate_precision (using metric.find_best_match), but it keeps the
    result of each match instead of only the count.

    Returns a dict:
        pred_index  indices into pred_boxes of the kept boxes, highest score first
        is_tp       bool per kept box: matched a ground-truth box (otherwise it is a false positive)
        gt_matched  bool per ground-truth box: found by some kept box (False means false negative)
    """
    gt = _boxes(gt_boxes).copy()          # find_best_match marks matched boxes by overwriting them
    pred = _boxes(pred_boxes)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)

    keep = np.flatnonzero(scores > cutoff)
    order = keep[np.argsort(-scores[keep], kind='stable')]
    kept = np.ascontiguousarray(pred[order])

    ious = np.full((len(gt), len(kept)), -1.0)      # cache that find_best_match fills in
    is_tp = np.zeros(len(kept), dtype=bool)
    gt_matched = np.zeros(len(gt), dtype=bool)
    for j in range(len(kept)):
        best = find_best_match(gt, kept[j], j, threshold=iou_threshold, form='pascal_voc', ious=ious)
        if best >= 0:
            is_tp[j] = True
            gt_matched[best] = True
            gt[best] = -1
    return {'pred_index': order, 'is_tp': is_tp, 'gt_matched': gt_matched}


def image_counts(prediction, cutoff=DEFAULT_CUTOFF, iou_threshold=0.5):
    """(tp, fp, fn) for one image."""
    m = match_boxes(prediction['gt_boxes'], prediction['pred_boxes'], prediction['scores'],
                    cutoff, iou_threshold)
    tp = int(m['is_tp'].sum())
    return tp, len(m['is_tp']) - tp, int((~m['gt_matched']).sum())


# ---------------------------------------------------------------- metrics

def precision_recall_f1(tp, fp, fn):
    """Standard detection precision, recall and F1. A 0/0 is reported as 0."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return precision, recall, f1


def count_errors(predictions, cutoff=DEFAULT_CUTOFF):
    """Per image: number of boxes kept minus number of ground-truth boxes."""
    return np.array([int((np.asarray(p['scores']) > cutoff).sum()) - len(p['gt_boxes'])
                     for p in predictions], dtype=np.float64)


def count_rmse(predictions, cutoff=DEFAULT_CUTOFF):
    """Root mean squared error of the per-image head count."""
    return float(np.sqrt(np.mean(count_errors(predictions, cutoff) ** 2)))


def evaluate(predictions, cutoff=DEFAULT_CUTOFF, iou_threshold=0.5, thresholds=IOU_THRESHOLDS):
    """All metrics at one confidence cutoff.

    map                  the Kaggle score: per-image TP / (TP + FP + FN) averaged over `thresholds`,
                         then averaged over images (from wheat.metric, so it is the official one)
    ap_0.5, ap_0.75      the same score at a single IoU threshold (same names as train.py's val_ap_*)
    precision/recall/f1  TP, FP, FN added up over all images, at one IoU threshold (default 0.5)
    count_rmse/count_mae error of the number of boxes per image
    """
    counts = [image_counts(p, cutoff, iou_threshold) for p in predictions]
    tp, fp, fn = (int(sum(c[i] for c in counts)) for i in range(3))
    precision, recall, f1 = precision_recall_f1(tp, fp, fn)
    errors = count_errors(predictions, cutoff)
    return {
        'cutoff': float(cutoff),
        'map': calculate_final_score(predictions, cutoff, thresholds),
        'ap_0.5': calculate_final_score(predictions, cutoff, (0.5,)),
        'ap_0.75': calculate_final_score(predictions, cutoff, (0.75,)),
        'precision': precision, 'recall': recall, 'f1': f1,
        'tp': tp, 'fp': fp, 'fn': fn,
        'count_rmse': float(np.sqrt(np.mean(errors ** 2))),
        'count_mae': float(np.mean(np.abs(errors))),
        'n_images': len(predictions),
    }


def sweep_cutoffs(predictions, cutoffs=None, iou_threshold=0.5, thresholds=IOU_THRESHOLDS):
    """evaluate() at each cutoff. Default cutoffs are 0.05, 0.10, ... 0.95.

    For plots and error analysis. Do not use it to choose the cutoff of the final model.
    """
    if cutoffs is None:
        cutoffs = np.round(np.arange(0.05, 0.951, 0.05), 2)
    return [evaluate(predictions, c, iou_threshold, thresholds) for c in cutoffs]


def best_row(rows, key='f1'):
    """The sweep row with the highest `key` (first one wins a tie)."""
    return max(rows, key=lambda r: r[key])


def image_scores(predictions, cutoff=DEFAULT_CUTOFF, iou_threshold=0.5, thresholds=IOU_THRESHOLDS):
    """Per-image table for error analysis: Kaggle score and TP / FP / FN at `iou_threshold`."""
    rows = []
    for p in predictions:
        # the official score of this one image (raises if it has no ground-truth boxes)
        ap = calculate_final_score([p], cutoff, thresholds)
        tp, fp, fn = image_counts(p, cutoff, iou_threshold)
        rows.append({'image_id': p['image_id'], 'ap': ap,
                     'tp': tp, 'fp': fp, 'fn': fn,
                     'n_gt': len(p['gt_boxes']), 'n_pred': tp + fp})
    return rows


# ---------------------------------------------------------------- ids and loading

def split_ids(splits, name):
    """(train ids, validation ids) of a split name, as train.resolve_split gives them."""
    if name == 'naive':
        return splits['naive']['train'], splits['naive']['val']
    if name == 'test':
        return sorted(set(splits['naive']['train']) | set(splits['naive']['val'])), splits['test']
    if name.startswith('loso:'):
        fold = splits['loso'][name.split(':', 1)[1]]
        return fold['train'], fold['val']
    raise ValueError(f'unknown split {name!r}')


def check_ids(predictions, expected_ids, name='predictions'):
    """Raise unless `predictions` has exactly one entry for each of `expected_ids`.

    Catches duplicated ids, missing images (including a detector that dropped the images where it
    found nothing), and images from some other split.
    """
    ids = [str(p['image_id']) for p in predictions]
    expected = [str(i) for i in expected_ids]
    problems = []
    if len(set(expected)) != len(expected):
        problems.append('the expected id list itself has duplicates')
    duplicated = sorted(i for i, n in Counter(ids).items() if n > 1)
    if duplicated:
        problems.append(f'{len(duplicated)} duplicated ids, e.g. {duplicated[:3]}')
    missing = sorted(set(expected) - set(ids))
    if missing:
        problems.append(f'{len(missing)} of {len(expected)} expected images are missing, e.g. {missing[:3]}')
    extra = sorted(set(ids) - set(expected))
    if extra:
        problems.append(f'{len(extra)} images are not in this split, e.g. {extra[:3]}')
    if problems:
        raise ValueError(f'{name}: ' + '; '.join(problems))


def check_rows(predictions, name='predictions'):
    """Raise on malformed rows: boxes and scores of different lengths, or values that are not finite."""
    for p in predictions:
        boxes, scores = np.asarray(p['pred_boxes']), np.asarray(p['scores'])
        if len(boxes) != len(scores):
            raise ValueError(f"{name}: image {p['image_id']} has {len(boxes)} boxes but {len(scores)} scores")
        if not (np.isfinite(boxes).all() and np.isfinite(scores).all()):
            raise ValueError(f"{name}: image {p['image_id']} has boxes or scores that are not finite")


def load_checked(path, marking, expected_ids):
    """load_predictions + id checks. Returned in the order of `expected_ids`.

    Every image must have at least one ground-truth box, because the Kaggle score is not defined
    without one (all dev and test images have boxes; the 49 images without boxes are in no split).
    """
    predictions = load_predictions(path, marking)
    check_ids(predictions, expected_ids, name=str(path))
    check_rows(predictions, name=str(path))
    no_gt = [p['image_id'] for p in predictions if len(p['gt_boxes']) == 0]
    if no_gt:
        raise ValueError(f'{path}: {len(no_gt)} images have no ground-truth boxes (the Kaggle '
                         f'score is undefined for them), e.g. {no_gt[:3]}')
    by_id = {p['image_id']: p for p in predictions}
    return [by_id[str(i)] for i in expected_ids]


def evaluate_run(run_dir, marking, splits, cutoff=DEFAULT_CUTOFF, split=None):
    """Score a finished run's predictions.json on its validation split.

    The split is read from the run's metrics.json (or pass `split`). Returns evaluate()'s dict plus
    'split' and 'run'. The frozen test set is not scored here, only by test.py.
    """
    run_dir = Path(run_dir)
    metrics_path = run_dir / 'metrics.json'
    run_split = json.loads(metrics_path.read_text())['args']['split'] if metrics_path.exists() else None
    if run_split and split and run_split != split:
        raise ValueError(f'{run_dir} was trained on {run_split!r}, not {split!r}')
    split = run_split or split
    if split is None:
        raise ValueError(f'{run_dir} has no metrics.json, so the split must be given')
    if split == 'test':
        raise ValueError('the frozen test set is only scored by test.py')
    predictions_path = run_dir / 'predictions.json'
    if not predictions_path.exists():
        raise FileNotFoundError(f'{predictions_path} not found. Run predict.py on this run first')
    predictions = load_checked(predictions_path, marking, split_ids(splits, split)[1])
    return {'run': run_dir.name, 'split': split, **evaluate(predictions, cutoff)}


# ---------------------------------------------------------------- drawing

def to_uint8_rgb(image):
    """H x W x 3 image as uint8. Float images are taken to be in 0..1 (like WheatDataset's).

    A 3 x H x W array or tensor (what WheatDataset returns) is turned into H x W x 3 first.
    """
    if hasattr(image, 'detach'):
        image = image.detach().cpu().numpy()
    image = np.asarray(image)
    if image.ndim == 3 and image.shape[0] == 3 and image.shape[-1] != 3:
        image = image.transpose(1, 2, 0)
    if image.dtype != np.uint8:
        image = (np.clip(image, 0.0, 1.0) * 255).round().astype(np.uint8)
    return image.copy()


def _rect(img, box, color, thickness):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)


def draw_detections(image, gt_boxes, pred_boxes, scores, cutoff=DEFAULT_CUTOFF, iou_threshold=0.5,
                    label_scores='fp', show_below_cutoff=False, thickness=2):
    """Return a copy of `image` (H x W x 3, RGB) with the detections drawn on it.

    blue = true positive, red = false positive, magenta = missed ground-truth box (false negative),
    thin white = every ground-truth box. A banner in the corner gives the counts.
    label_scores: 'none', 'fp' (confidence next to false positives) or 'all'.
    show_below_cutoff: also draw the boxes under the cutoff, thin grey.
    """
    img = to_uint8_rgb(image)
    gt = _boxes(gt_boxes)
    pred = _boxes(pred_boxes)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    m = match_boxes(gt, pred, scores, cutoff, iou_threshold)

    if show_below_cutoff:
        for i in np.flatnonzero(scores <= cutoff):
            _rect(img, pred[i], COLOR_LOW, 1)
    for box in gt:
        _rect(img, box, COLOR_GT, 1)
    for i in np.flatnonzero(~m['gt_matched']):
        _rect(img, gt[i], COLOR_FN, thickness)
    for is_tp, i in sorted(zip(m['is_tp'], m['pred_index']), key=lambda t: t[0]):  # FPs first, TPs on top
        _rect(img, pred[i], COLOR_TP if is_tp else COLOR_FP, thickness)
        if label_scores == 'all' or (label_scores == 'fp' and not is_tp):
            x1, y1 = int(round(pred[i][0])), int(round(pred[i][1]))
            cv2.putText(img, f'{scores[i]:.2f}', (x1, max(y1 - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, COLOR_FP if not is_tp else COLOR_TP, 2, cv2.LINE_AA)

    tp = int(m['is_tp'].sum())
    text = (f'TP {tp}  FP {len(m["is_tp"]) - tp}  FN {int((~m["gt_matched"]).sum())}'
            f'   conf>{cutoff:.2f}  IoU>={iou_threshold:.2f}')
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(img, (0, 0), (w + 10, h + base + 8), (0, 0, 0), -1)
    cv2.putText(img, text, (5, h + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def save_image(path, rgb):
    """Write an RGB uint8 image (cv2 expects BGR)."""
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f'could not write {path}')


# ---------------------------------------------------------------- command line

def main():
    import pandas as pd

    from wheat.annotations import load_marking
    from wheat.splits import load_splits

    parser = argparse.ArgumentParser(description='Score a finished run on its validation fold.')
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--root', default='data')
    parser.add_argument('--splits', default='splits/splits.json')
    parser.add_argument('--split', help='only needed if the run has no metrics.json')
    parser.add_argument('--per-image', type=Path, help='also write a per-image csv here')
    args = parser.parse_args()

    marking = load_marking(args.root)
    splits = load_splits(args.splits)
    result = evaluate_run(args.run_dir, marking, splits, split=args.split)
    for key, value in result.items():
        print(f'{key:12s} {value:.4f}' if isinstance(value, float) else f'{key:12s} {value}')
    if args.per_image:
        _, val_ids = split_ids(splits, result['split'])
        predictions = load_checked(args.run_dir / 'predictions.json', marking, val_ids)
        pd.DataFrame(image_scores(predictions)).to_csv(args.per_image, index=False)
        print('wrote', args.per_image)


if __name__ == '__main__':
    main()
