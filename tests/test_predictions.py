import json

import numpy as np
import pandas as pd
import pytest

from wheat.metric import calculate_final_score
from wheat.predictions import load_predictions, save_predictions


def test_round_trip(tmp_path):
    marking = pd.DataFrame({'image_id': ['a', 'a', 'b'], 'x': [0., 200., 10.], 'y': [0., 0., 10.],
                            'w': [99., 99., 50.], 'h': [99., 99., 50.]})
    original = [
        {'image_id': np.str_('a'), 'gt_boxes': np.array([[0, 0, 99, 99], [200, 0, 299, 99]], np.float32),
         'pred_boxes': np.array([[0, 0, 99, 61.3], [200, 0, 299, 99]], np.float32),
         'scores': np.array([0.1, 0.9], np.float32)},
        {'image_id': np.str_('b'), 'gt_boxes': np.array([[10, 10, 60, 60]], np.float32),
         'pred_boxes': np.zeros((0, 4), np.float32), 'scores': np.zeros(0, np.float32)},
    ]
    path = tmp_path / 'predictions.json'
    save_predictions(original, path)

    # low-scoring boxes and empty images are kept, ground truth is not
    raw = json.loads(path.read_text())
    assert [set(row) for row in raw] == [{'image_id', 'pred_boxes', 'scores'}] * 2
    assert [len(row['pred_boxes']) for row in raw] == [2, 0]

    loaded = load_predictions(path, marking)
    for before, after in zip(original, loaded):
        for key in ['gt_boxes', 'pred_boxes', 'scores']:
            np.testing.assert_array_equal(before[key], after[key])
    for threshold in [0.0, 0.5]:
        assert calculate_final_score(loaded, threshold) == pytest.approx(
            calculate_final_score(original, threshold))
