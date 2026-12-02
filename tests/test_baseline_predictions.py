import numpy as np
import pandas as pd
import pytest

from baseline_predictions import convert, rescore
from wheat.metric import calculate_final_score


def random_case(rng, ids):
    gt, rows = {}, []
    for image_id in ids:
        xy = rng.uniform(0, 900, size=(int(rng.integers(1, 12)), 2))
        gt[image_id] = np.hstack([xy, xy + rng.uniform(30, 90, size=xy.shape)])
        for x1, y1, x2, y2 in gt[image_id]:
            for _ in range(int(rng.integers(0, 3))):
                jitter = rng.normal(0, 12, size=4)
                rows.append([image_id, *(np.array([x1, y1, x2, y2]) + jitter).round(), rng.choice([0.2, 0.45, 0.7, 0.9])])
    return gt, pd.DataFrame(rows, columns=['image_id', 'x_min', 'y_min', 'x_max', 'y_max', 'score'])


def test_scored_at_half_it_matches_the_baseline_at_its_own_cutoff():
    # converted score at 0.5 should equal the baseline score at its own cutoff (ties included)
    rng = np.random.default_rng(0)
    for trial in range(30):
        ids = [f'img{k}' for k in range(8)]
        gt, rows = random_case(rng, ids)
        cutoff = float(rng.choice([0.0, 0.3, 0.5, 0.6]))
        original = []
        for i in ids:
            g = rows[rows['image_id'] == i]
            original.append({'image_id': i, 'gt_boxes': gt[i],
                             'pred_boxes': g[['x_min', 'y_min', 'x_max', 'y_max']].to_numpy(float),
                             'scores': g['score'].to_numpy(float)})
        converted = [{**p, 'gt_boxes': gt[p['image_id']]} for p in convert(rows, ids, cutoff)]
        assert calculate_final_score(converted, 0.5) == pytest.approx(calculate_final_score(original, cutoff))


def test_every_val_image_is_written_even_with_no_boxes():
    rows = pd.DataFrame([['b', 0, 0, 10, 10, 0.9], ['b', 5, 5, 20, 20, 0.1]],
                        columns=['image_id', 'x_min', 'y_min', 'x_max', 'y_max', 'score'])
    out = convert(rows, ['a', 'b', 'c'], cutoff=0.3)
    assert [p['image_id'] for p in out] == ['a', 'b', 'c']
    assert [len(p['pred_boxes']) for p in out] == [0, 1, 0]
    assert (out[1]['scores'] > 0.5).all()


def test_rejects_images_from_another_split():
    rows = pd.DataFrame([['z', 0, 0, 10, 10, 0.9]], columns=['image_id', 'x_min', 'y_min', 'x_max', 'y_max', 'score'])
    with pytest.raises(ValueError, match='not in this split'):
        convert(rows, ['a'], cutoff=0.0)


def test_rescore_keeps_order_and_clears_the_cutoff():
    s = np.array([0.0, 0.2, 0.2, 0.7, 1.0])
    r = rescore(s)
    assert (r > 0.5).all() and (np.diff(r) >= 0).all() and r[1] == r[2]
