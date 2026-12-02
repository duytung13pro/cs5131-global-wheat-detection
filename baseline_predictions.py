"""Convert a baseline.py run to predictions.json so evaluate.py / crossval.py can score it.

    python baseline_predictions.py runs/baseline_loso_ethz_1_<time> --out runs/baseline_cv

Boxes under the baseline's tuned cutoff are dropped and the rest get 0.51 + 0.49 * score,
so they clear evaluate.py's 0.5 cutoff but keep their order (the metric matches by score).
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import split_ids
from wheat.predictions import save_predictions


def rescore(scores):
    return 0.51 + 0.49 * np.clip(scores, 0.0, 1.0)


def convert(rows, val_ids, cutoff):
    # every val image is written, even ones with no boxes
    rows = rows[rows['score'] > cutoff]
    unknown = sorted(set(rows['image_id'].astype(str)) - {str(i) for i in val_ids})
    if unknown:
        raise ValueError(f'{len(unknown)} predicted images are not in this split, e.g. {unknown[:3]}')
    by_id = {str(k): g for k, g in rows.groupby(rows['image_id'].astype(str))}
    out = []
    for image_id in val_ids:
        g = by_id.get(str(image_id))
        if g is None:
            boxes, scores = np.zeros((0, 4)), np.zeros(0)
        else:
            boxes = g[['x_min', 'y_min', 'x_max', 'y_max']].to_numpy(dtype=float)
            scores = rescore(g['score'].to_numpy(dtype=float))
        out.append({'image_id': str(image_id), 'pred_boxes': boxes, 'scores': scores})
    return out


def main():
    from wheat.splits import load_splits

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--splits', default='splits/splits.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    metrics = json.loads((args.run_dir / 'metrics.json').read_text())
    split = metrics['args']['split']
    if metrics['args'].get('max_val_images'):
        raise SystemExit(f'{args.run_dir} used --max-val-images, so it is not a full fold')
    cutoff = json.loads((args.run_dir / 'params.json').read_text())['score_threshold']
    val_ids = split_ids(load_splits(args.splits), split)[1]
    rows = pd.read_csv(args.run_dir / 'predictions.csv', dtype={'image_id': str})

    dest = args.out / args.run_dir.name
    dest.mkdir(parents=True, exist_ok=True)
    predictions = convert(rows, val_ids, cutoff)
    save_predictions([{**p, 'gt_boxes': np.zeros((0, 4))} for p in predictions], dest / 'predictions.json')
    shutil.copy(args.run_dir / 'metrics.json', dest / 'metrics.json')
    shutil.copy(args.run_dir / 'params.json', dest / 'params.json')
    kept = sum(len(p['pred_boxes']) for p in predictions)
    print(f'{split}: {len(predictions)} images, {kept} boxes above the tuned cutoff {cutoff}, wrote {dest}')


if __name__ == '__main__':
    main()
