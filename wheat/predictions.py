"""Save and load predictions, so they can be scored later without the model.

The file is a JSON list with one entry per image. Boxes are [x1, y1, x2, y2] in pixels of the
original 1024x1024 image, and no score cut-off is applied:

    [{"image_id": "abc", "pred_boxes": [[x1, y1, x2, y2]], "scores": [0.93]}]

Ground-truth boxes are never saved, because Kaggle's rules don't allow sharing the data.
"""
import json

import numpy as np


def save_predictions(predictions, path):
    rows = [{
        'image_id': str(p['image_id']),
        'pred_boxes': np.asarray(p['pred_boxes'], dtype=float).reshape(-1, 4).tolist(),
        'scores': np.asarray(p['scores'], dtype=float).tolist(),
    } for p in predictions]
    with open(path, 'w') as f:
        json.dump(rows, f)


def load_predictions(path, marking):
    """Read a predictions file and add the ground truth from load_marking().

    The result can be passed straight to calculate_final_score().
    """
    with open(path) as f:
        rows = json.load(f)
    gt = {image_id: g[['x', 'y', 'w', 'h']].to_numpy(dtype=float)
          for image_id, g in marking.groupby('image_id')}
    out = []
    for row in rows:
        boxes = gt.get(row['image_id'], np.zeros((0, 4))).copy()
        boxes[:, 2:] += boxes[:, :2]
        out.append({
            'image_id': row['image_id'],
            'gt_boxes': boxes,
            'pred_boxes': np.asarray(row['pred_boxes'], dtype=float).reshape(-1, 4),
            'scores': np.asarray(row['scores'], dtype=float),
        })
    return out
