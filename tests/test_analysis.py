import numpy as np
import pytest

from analysis import IOUS, by_source, counts, iou_curve, make_charts, pr_points
from wheat.metric import IOU_THRESHOLDS, calculate_final_score


def random_predictions(rng, n=12):
    out = []
    for k in range(n):
        xy = rng.uniform(0, 800, size=(int(rng.integers(1, 15)), 2))
        gt = np.hstack([xy, xy + rng.uniform(30, 90, size=xy.shape)])
        pred = gt + rng.normal(0, 8, size=gt.shape)
        extra = rng.uniform(0, 800, size=(int(rng.integers(0, 5)), 2))
        pred = np.vstack([pred, np.hstack([extra, extra + 50])])
        out.append({'image_id': f'i{k}', 'gt_boxes': gt, 'pred_boxes': pred,
                    'scores': rng.uniform(0, 1, size=len(pred))})
    return out


def test_iou_curve_averages_back_to_the_kaggle_score():
    # the kaggle score is the same curve averaged over 0.5..0.75, so the chart lines up with the bars
    for seed in range(10):
        preds = random_predictions(np.random.default_rng(seed))
        curve = dict(zip(IOUS, iou_curve(preds)))
        mean = np.mean([curve[t] for t in IOU_THRESHOLDS])
        assert mean == pytest.approx(calculate_final_score(preds, 0.5))


def test_tighter_iou_never_scores_higher():
    preds = random_predictions(np.random.default_rng(1))
    curve = iou_curve(preds)
    assert all(a >= b - 1e-12 for a, b in zip(curve, curve[1:]))


def test_higher_cutoff_never_finds_more_heads():
    preds = random_predictions(np.random.default_rng(2))
    recalls = [r for _, r in pr_points(preds, np.linspace(0, 0.95, 20))]
    assert all(a >= b for a, b in zip(recalls, recalls[1:]))


def test_by_source_and_counts():
    preds = random_predictions(np.random.default_rng(3), n=4)
    source_of = {'i0': 'a', 'i1': 'a', 'i2': 'b', 'i3': 'b'}
    scores = by_source(preds, source_of)
    assert scores['a'] == pytest.approx(calculate_final_score(preds[:2], 0.5))
    true, pred = counts(preds)
    assert list(true) == [len(p['gt_boxes']) for p in preds]
    assert list(pred) == [int((p['scores'] > 0.5).sum()) for p in preds]


def test_make_charts_writes_every_png(tmp_path):
    preds = random_predictions(np.random.default_rng(4))
    source_of = {p['image_id']: 'a' if k % 2 else 'b' for k, p in enumerate(preds)}
    make_charts({'Faster R-CNN': (preds, preds), 'Classical baseline': (preds, preds)}, source_of, tmp_path)
    for name in ['test_scores', 'iou_curve', 'pr_curve', 'test_by_source', 'count_scatter']:
        assert (tmp_path / f'{name}.png').exists()
