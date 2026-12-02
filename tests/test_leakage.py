import json

import numpy as np
import pandas as pd
import pytest

import leakage
from crossval import SOURCES
from evaluate import evaluate
from wheat.predictions import load_predictions, save_predictions

GT = [[0, 0, 99, 99], [200, 0, 299, 99]]
GOOD = GT
MISS = [[500, 500, 599, 599]]


def make_world():
    # 5 sources x 3 images, naive val = first image of each
    ids = {s: [f'{s}_{k}' for k in range(3)] for s in SOURCES}
    dev = [i for v in ids.values() for i in v]
    naive_val = [v[0] for v in ids.values()]
    splits = {
        'test': [],
        'loso': {s: {'train': [i for i in dev if i not in ids[s]], 'val': ids[s]} for s in SOURCES},
        'naive': {'train': [i for i in dev if i not in naive_val], 'val': naive_val},
    }
    marking = pd.DataFrame([{'image_id': i, 'x': x, 'y': 0., 'w': 99., 'h': 99.}
                            for i in dev for x in (0., 200.)])
    source_of = {i: s for s, v in ids.items() for i in v}
    return splits, marking, source_of, ids


def write_run(path, split, seed, boxes_by_id):
    path.mkdir(parents=True)
    (path / 'metrics.json').write_text(json.dumps({'args': {
        'split': split, 'seed': seed, 'epochs': 1, 'max_steps': None, 'batch_size': 4, 'lr': 0.005,
        'max_train_images': None, 'max_val_images': None}}))
    rows = [{'image_id': i, 'gt_boxes': np.array(GT, float), 'pred_boxes': np.array(b, float).reshape(-1, 4),
             'scores': np.full(len(b), 0.9)} for i, b in boxes_by_id.items()]
    save_predictions(rows, path / 'predictions.json')


def test_paired_gap_uses_only_the_shared_images(tmp_path):
    # LOSO folds have more images than naive val, so only the paired gap is fair.
    # same images perfect on both sides -> paired gap 0 even though the unpaired gap is big
    splits, marking, source_of, ids = make_world()
    write_run(tmp_path / 'naive', 'naive', 7, {i: GOOD for i in splits['naive']['val']})
    for s in SOURCES:
        write_run(tmp_path / 'cv' / s, f'loso:{s}', 7, {i: (GOOD if k == 0 else MISS) for k, i in enumerate(ids[s])})

    rows, headline = leakage.compare([tmp_path / 'naive'], [tmp_path / 'cv'], marking, splits, source_of)

    assert (rows['paired_n'] == 1).all()
    assert rows['paired_gap'].abs().max() == 0
    assert (rows['naive_on_source'] - rows['loso_fold']).min() > 0.5
    assert headline['naive'][7] == pytest.approx(1.0)


def test_per_source_scores_add_back_to_the_naive_score(tmp_path):
    # weighted mean of per-source scores should equal the overall naive score
    splits, marking, source_of, ids = make_world()
    rng = np.random.default_rng(0)
    for trial in range(20):
        boxes = {i: (GOOD if rng.random() < 0.5 else (GT[:1] + MISS)) for i in splits['naive']['val']}
        run = tmp_path / f'naive{trial}'
        write_run(run, 'naive', trial, boxes)
        rows, headline = leakage.compare([run], [], marking, splits, source_of)
        weighted = np.average(rows['naive_on_source'], weights=rows['naive_n'])
        overall = evaluate(load_predictions(run / 'predictions.json', marking))['map']
        assert weighted == pytest.approx(headline['naive'][trial]) == pytest.approx(overall)


def test_rejects_a_run_from_the_wrong_split(tmp_path):
    splits, marking, source_of, ids = make_world()
    write_run(tmp_path / 'r', 'loso:ethz_1', 1, {i: GOOD for i in ids['ethz_1']})
    with pytest.raises(ValueError, match='not .naive'):
        leakage.compare([tmp_path / 'r'], [], marking, splits, source_of)
