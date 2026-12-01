"""Evaluation for the wheat detector: Kaggle mAP, precision / recall / F1, count RMSE, box drawing.

A "predictions" object is a list of dicts, the same thing train.predict() returns:

    {'image_id': str,
     'gt_boxes':   (G, 4) float,   # [xmin, ymin, xmax, ymax]
     'pred_boxes': (P, 4) float,   # same format
     'scores':     (P,)   float}   # confidence of each predicted box

Save every detection from the model (before any 0.5 cutoff) with save_predictions. The cutoff is
then just an argument here, so different cutoffs can be compared without retraining.

The scoring itself is not redone here. IoU, matching and the per-image score all come from
wheat/metric.py (calculate_iou, find_best_match, calculate_final_score), so the numbers agree with
the Kaggle score by construction. This file only adds what metric.py does not return: which box was
a hit or a miss (for TP / FP / FN, precision / recall / F1 and drawing), count errors, cutoff sweeps,
saving and loading predictions.

Conventions (the same as metric.py):
- a box is kept if score > cutoff
- kept boxes are matched in order of confidence, each to the unmatched ground-truth box with the
  highest IoU, and counted as a hit if that IoU >= the IoU threshold
- IoU uses Kaggle's "+1 pixel" box size
"""
import cv2
import numpy as np

from wheat.metric import IOU_THRESHOLDS, calculate_final_score, find_best_match

# RGB colours used by draw_detections
COLOR_TP = (0, 114, 255)      # predicted box that matched a ground-truth box
COLOR_FP = (230, 30, 30)      # predicted box with no ground-truth box
COLOR_FN = (255, 0, 255)      # ground-truth box nobody found
COLOR_GT = (255, 255, 255)    # every ground-truth box, drawn thin underneath
COLOR_LOW = (150, 150, 150)   # predictions below the cutoff (optional)


def _boxes(boxes):
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 4)


# ---------------------------------------------------------------- matching

def match_boxes(gt_boxes, pred_boxes, scores, cutoff=0.5, iou_threshold=0.5):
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


def image_counts(prediction, cutoff=0.5, iou_threshold=0.5):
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


def count_errors(predictions, cutoff=0.5):
    """Per image: number of boxes kept minus number of ground-truth boxes."""
    return np.array([int((np.asarray(p['scores']) > cutoff).sum()) - len(p['gt_boxes'])
                     for p in predictions], dtype=np.float64)


def count_rmse(predictions, cutoff=0.5):
    """Root mean squared error of the per-image head count."""
    return float(np.sqrt(np.mean(count_errors(predictions, cutoff) ** 2)))


def evaluate(predictions, cutoff=0.5, iou_threshold=0.5, thresholds=IOU_THRESHOLDS):
    """All metrics at one confidence cutoff.

    map                  the Kaggle score: per-image TP / (TP + FP + FN) averaged over `thresholds`,
                         then averaged over images (from wheat.metric, so it is the official one)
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
        'precision': precision, 'recall': recall, 'f1': f1,
        'tp': tp, 'fp': fp, 'fn': fn,
        'count_rmse': float(np.sqrt(np.mean(errors ** 2))),
        'count_mae': float(np.mean(np.abs(errors))),
        'n_images': len(predictions),
    }


def sweep_cutoffs(predictions, cutoffs=None, iou_threshold=0.5, thresholds=IOU_THRESHOLDS):
    """evaluate() at each cutoff. Default cutoffs are 0.05, 0.10, ... 0.95."""
    if cutoffs is None:
        cutoffs = np.round(np.arange(0.05, 0.951, 0.05), 2)
    return [evaluate(predictions, c, iou_threshold, thresholds) for c in cutoffs]


def best_row(rows, key='f1'):
    """The sweep row with the highest `key` (first one wins a tie)."""
    return max(rows, key=lambda r: r[key])


def image_scores(predictions, cutoff=0.5, iou_threshold=0.5, thresholds=IOU_THRESHOLDS):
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


# ---------------------------------------------------------------- saving

def save_predictions(path, predictions):
    """Write predictions (all boxes, no cutoff applied) to one .npz file."""
    pred_boxes = [_boxes(p['pred_boxes']) for p in predictions]
    gt_boxes = [_boxes(p['gt_boxes']) for p in predictions]
    scores = [np.asarray(p['scores'], dtype=np.float64).reshape(-1) for p in predictions]
    np.savez_compressed(
        path,
        image_ids=np.array([str(p['image_id']) for p in predictions]),
        n_pred=np.array([len(s) for s in scores], dtype=np.int64),
        n_gt=np.array([len(g) for g in gt_boxes], dtype=np.int64),
        pred_boxes=np.concatenate(pred_boxes) if pred_boxes else np.zeros((0, 4)),
        gt_boxes=np.concatenate(gt_boxes) if gt_boxes else np.zeros((0, 4)),
        scores=np.concatenate(scores) if scores else np.zeros(0),
    )


def load_predictions(path):
    """Inverse of save_predictions."""
    with np.load(path, allow_pickle=False) as f:
        ids, n_pred, n_gt = f['image_ids'], f['n_pred'], f['n_gt']
        pred_boxes, gt_boxes, scores = f['pred_boxes'], f['gt_boxes'], f['scores']
    pred_end, gt_end = np.cumsum(n_pred), np.cumsum(n_gt)
    out = []
    for i, image_id in enumerate(ids):
        a, b = pred_end[i] - n_pred[i], pred_end[i]
        c, d = gt_end[i] - n_gt[i], gt_end[i]
        out.append({'image_id': str(image_id), 'gt_boxes': gt_boxes[c:d].copy(),
                    'pred_boxes': pred_boxes[a:b].copy(), 'scores': scores[a:b].copy()})
    return out


# ---------------------------------------------------------------- drawing

def to_uint8_rgb(image):
    """H x W x 3 image as uint8. Float images are taken to be in 0..1 (like WheatDataset's)."""
    image = np.asarray(image)
    if image.dtype != np.uint8:
        image = (np.clip(image, 0.0, 1.0) * 255).round().astype(np.uint8)
    return image.copy()


def _rect(img, box, color, thickness):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)


def draw_detections(image, gt_boxes, pred_boxes, scores, cutoff=0.5, iou_threshold=0.5,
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
