"""Draw the best, median and worst val image of each source for a run.

    python draw_examples.py runs/<run> --out runs/<run>/examples
    python draw_examples.py runs/<run> --ground-truth   # labels only
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from evaluate import (COLOR_FN, COLOR_FP, COLOR_GT, COLOR_TP, draw_detections, image_scores,
                      load_checked, save_image, split_ids)

PICKS = ['best', 'median', 'worst']
COLOR_LABEL = (40, 220, 40)


def draw_ground_truth(image, gt_boxes, thickness=2):
    img = image.copy()
    for x1, y1, x2, y2 in np.asarray(gt_boxes, dtype=float).reshape(-1, 4):
        cv2.rectangle(img, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))),
                      COLOR_LABEL, thickness)
    text = f'labelled heads {len(np.asarray(gt_boxes).reshape(-1, 4))}'
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(img, (0, 0), (w + 10, h + base + 8), (0, 0, 0), -1)
    cv2.putText(img, text, (5, h + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def legend_items(ground_truth):
    if ground_truth:
        return [(COLOR_LABEL, 3, 'human label (one box per wheat head)')]
    return [(COLOR_TP, 3, 'correct: model box matches a label'),
            (COLOR_FP, 3, 'false alarm: model box, no label (number = confidence)'),
            (COLOR_FN, 3, 'missed: labelled head the model did not find'),
            (COLOR_GT, 1, 'thin white: every human label')]


def legend_strip(width, ground_truth=False, height=None):
    items = legend_items(ground_truth)
    font, scale, weight = cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
    row_h, swatch = 34, 34
    # wrap to a new line if it doesnt fit
    positions, x, y = [], 12, 8
    for colour, thick, text in items:
        (tw, _), _ = cv2.getTextSize(text, font, scale, weight)
        item_w = swatch + 10 + tw + 30
        if x + item_w > width and x > 12:
            x, y = 12, y + row_h
        positions.append((x, y, colour, thick, text))
        x += item_w
    note = None if ground_truth else ('banner: TP = correct, FP = false alarm, FN = missed. '
                                      'Boxes count above 0.5 confidence; a match needs overlap >= 0.5')
    total = y + row_h + (row_h if note else 0) + 6
    strip = np.zeros((height or total, width, 3), np.uint8)
    for x, y, colour, thick, text in positions:
        cv2.rectangle(strip, (x, y + 4), (x + swatch, y + row_h - 6), colour, thick)
        cv2.putText(strip, text, (x + swatch + 10, y + row_h - 10), font, scale, (255, 255, 255),
                    weight, cv2.LINE_AA)
    if note:
        cv2.putText(strip, note, (12, y + 2 * row_h - 10), font, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
    return strip


def with_legend(image, ground_truth=False):
    return np.vstack([legend_strip(image.shape[1], ground_truth), image])


def pick_examples(scores):
    # ties go to the smaller id
    ordered = sorted(scores, key=lambda i: (-scores[i], i))
    return {'best': ordered[0], 'median': ordered[len(ordered) // 2], 'worst': ordered[-1]}


def main():
    from wheat.annotations import load_image_table, load_marking
    from wheat.splits import load_splits

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--root', default='data')
    parser.add_argument('--splits', default='splits/splits.json')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--tile', type=int, default=512, help='side of each image in sheet.jpg')
    parser.add_argument('--ground-truth', action='store_true', help='draw only the human labels')
    args = parser.parse_args()
    out = args.out or args.run_dir / 'examples'
    out.mkdir(parents=True, exist_ok=True)

    split = json.loads((args.run_dir / 'metrics.json').read_text())['args']['split']
    marking = load_marking(args.root)
    predictions = load_checked(args.run_dir / 'predictions.json', marking,
                               split_ids(load_splits(args.splits), split)[1])
    by_id = {p['image_id']: p for p in predictions}
    table = load_image_table(args.root)
    source_of = dict(zip(table['image_id'], table['source']))
    rows = pd.DataFrame(image_scores(predictions))
    rows['source'] = rows['image_id'].map(source_of)

    picked, sheet_rows = [], []
    for source, group in rows.groupby('source'):
        picks = pick_examples(dict(zip(group['image_id'], group['ap'])))
        tiles = []
        for name in PICKS:
            image_id = picks[name]
            p = by_id[image_id]
            rgb = cv2.cvtColor(cv2.imread(f'{args.root}/train/{image_id}.jpg'), cv2.COLOR_BGR2RGB)
            if args.ground_truth:
                drawn = draw_ground_truth(rgb, p['gt_boxes'])
                save_image(out / f'{source}_{name}_{image_id}_gt.jpg', drawn)
            else:
                drawn = draw_detections(rgb, p['gt_boxes'], p['pred_boxes'], p['scores'])
                save_image(out / f'{source}_{name}_{image_id}.jpg', drawn)
            r = group[group['image_id'] == image_id].iloc[0]
            picked.append({'source': source, 'pick': name, 'image_id': image_id, 'ap': r['ap'],
                           'tp': r['tp'], 'fp': r['fp'], 'fn': r['fn'], 'n_gt': r['n_gt']})
            tile = cv2.resize(drawn, (args.tile, args.tile), interpolation=cv2.INTER_AREA)
            label = (f'{source} {name}  labels' if args.ground_truth
                     else f'{source} {name}  score {r["ap"]:.2f}')
            cv2.rectangle(tile, (0, args.tile - 30), (args.tile, args.tile), (0, 0, 0), -1)
            cv2.putText(tile, label, (6, args.tile - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(tile)
        sheet_rows.append(np.hstack(tiles))
    sheet = with_legend(np.vstack(sheet_rows), args.ground_truth)
    save_image(out / ('gt_sheet.jpg' if args.ground_truth else 'sheet.jpg'), sheet)
    if not args.ground_truth:
        for row in picked:
            if row['pick'] != 'worst':
                continue
            stem = f"{row['source']}_worst_{row['image_id']}"
            gt_path = out / f'{stem}_gt.jpg'
            if not gt_path.exists():
                continue
            labels = cv2.cvtColor(cv2.imread(str(gt_path)), cv2.COLOR_BGR2RGB)
            model = cv2.cvtColor(cv2.imread(str(out / f'{stem}.jpg')), cv2.COLOR_BGR2RGB)
            gap = np.zeros((labels.shape[0], 12, 3), np.uint8)
            top_model = legend_strip(model.shape[1], False)
            top_labels = legend_strip(labels.shape[1], True, height=top_model.shape[0])
            pair = np.vstack([np.hstack([top_labels, np.zeros((top_model.shape[0], 12, 3), np.uint8), top_model]),
                              np.hstack([labels, gap, model])])
            save_image(out / f'{stem}_labels_vs_model.jpg', pair)
    pd.DataFrame(picked).to_csv(out / 'picks.csv', index=False)
    print(pd.DataFrame(picked).to_string(index=False, float_format=lambda x: f'{x:.3f}'))
    print('wrote', out)


if __name__ == '__main__':
    main()
