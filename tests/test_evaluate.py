import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import crossval
import evaluate
from wheat.metric import calculate_final_score
from wheat.predictions import save_predictions

ROOT = Path(__file__).resolve().parents[1]
# test.py would clash with Python's own `test` package if imported by name
_spec = importlib.util.spec_from_file_location('final_test_script', ROOT / 'test.py')
final_test = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(final_test)

GT = [[0, 0, 99, 99], [200, 0, 299, 99]]          # pascal_voc, as WheatDataset gives them
GOOD = [[0, 0, 99, 99], [200, 0, 299, 99]]
HALF = [[0, 0, 99, 61], [200, 0, 299, 99]]         # first box has IoU 0.62
SOURCES = crossval.SOURCES


def pred(image_id, boxes, scores=None):
    boxes = np.array(boxes, float).reshape(-1, 4)
    scores = np.full(len(boxes), 0.9) if scores is None else np.array(scores, float)
    return {'image_id': image_id, 'gt_boxes': np.array(GT, float), 'pred_boxes': boxes, 'scores': scores}


def make_marking(image_ids):
    rows = [{'image_id': i, 'x': x, 'y': 0., 'w': 99., 'h': 99.} for i in image_ids for x in (0., 200.)]
    return pd.DataFrame(rows)


def make_world():
    """5 sources x 2 val images, a 2-image test set, and the splits dict that describes them."""
    val = {s: [f'{s}_{k}' for k in range(2)] for s in SOURCES}
    dev = [i for ids in val.values() for i in ids]
    test = ['t_0', 't_1']
    splits = {
        'test_sources': ['t'], 'test': test,
        'loso': {s: {'train': [i for i in dev if i not in val[s]], 'val': val[s]} for s in SOURCES},
        'naive': {'train': dev[2:], 'val': dev[:2]},
    }
    return splits, make_marking(dev + test), val


# ---------------------------------------------------------------- ids

def test_check_ids():
    rows = [pred('a', GOOD), pred('b', GOOD)]
    evaluate.check_ids(rows, ['b', 'a'])                       # order does not matter
    with pytest.raises(ValueError, match='duplicated'):
        evaluate.check_ids(rows + [pred('a', GOOD)], ['a', 'b'])
    with pytest.raises(ValueError, match='missing'):
        evaluate.check_ids(rows[:1], ['a', 'b'])
    with pytest.raises(ValueError, match='not in this split'):
        evaluate.check_ids(rows, ['a'])


def test_load_checked_rejects_bad_files(tmp_path):
    marking = make_marking(['a', 'b'])
    path = tmp_path / 'predictions.json'
    save_predictions([pred('a', GOOD), pred('b', GOOD)], path)
    assert [p['image_id'] for p in evaluate.load_checked(path, marking, ['b', 'a'])] == ['b', 'a']

    save_predictions([pred('a', GOOD), pred('a', GOOD)], path)       # duplicate, and b is missing
    with pytest.raises(ValueError, match='duplicated'):
        evaluate.load_checked(path, marking, ['a', 'b'])

    save_predictions([pred('a', GOOD)], path)
    with pytest.raises(ValueError, match='missing'):
        evaluate.load_checked(path, marking, ['a', 'b'])

    rows = [{'image_id': 'a', 'pred_boxes': GOOD, 'scores': [0.9]}, {'image_id': 'b', 'pred_boxes': [], 'scores': []}]
    path.write_text(json.dumps(rows))                                # 2 boxes, 1 score
    with pytest.raises(ValueError, match='scores'):
        evaluate.load_checked(path, marking, ['a', 'b'])


def test_image_without_ground_truth_is_rejected(tmp_path):
    path = tmp_path / 'predictions.json'
    save_predictions([pred('a', GOOD), pred('z', [])], path)
    with pytest.raises(ValueError, match='no ground-truth'):
        evaluate.load_checked(path, make_marking(['a']), ['a', 'z'])


# ---------------------------------------------------------------- scoring

def test_images_with_no_detections_are_kept_and_scored(tmp_path):
    marking = make_marking(['a', 'b'])
    path = tmp_path / 'predictions.json'
    save_predictions([pred('a', GOOD), pred('b', [])], path)
    rows = evaluate.load_checked(path, marking, ['a', 'b'])
    result = evaluate.evaluate(rows)
    assert result['n_images'] == 2
    assert result['map'] == pytest.approx(0.5)                       # a: 1.0, b: 0.0
    assert (result['tp'], result['fp'], result['fn']) == (2, 0, 2)


def test_map_is_the_official_score_and_ap_matches_counts():
    rows = [pred('a', GOOD), pred('b', HALF, [0.9, 0.2]), pred('c', GOOD + [[500, 500, 560, 560]], [0.9, 0.8, 0.7])]
    for cutoff in [0.0, 0.5]:
        result = evaluate.evaluate(rows, cutoff)
        assert result['map'] == pytest.approx(calculate_final_score(rows, cutoff))
        per_image = [tp / (tp + fp + fn) for tp, fp, fn in (evaluate.image_counts(p, cutoff) for p in rows)]
        assert result['ap_0.5'] == pytest.approx(np.mean(per_image))
    assert evaluate.evaluate(rows)['cutoff'] == evaluate.DEFAULT_CUTOFF == 0.5


def test_counts_and_prf():
    rows = [pred('a', GOOD + [[500, 500, 560, 560]], [0.9, 0.8, 0.7])]   # 2 hits and 1 false positive
    result = evaluate.evaluate(rows)
    assert (result['tp'], result['fp'], result['fn']) == (2, 1, 0)
    assert result['precision'] == pytest.approx(2 / 3)
    assert result['recall'] == 1.0
    assert result['count_mae'] == 1.0 and result['count_rmse'] == 1.0
    assert evaluate.precision_recall_f1(0, 0, 0) == (0.0, 0.0, 0.0)


def test_to_uint8_rgb_takes_channels_first():
    chw = np.random.default_rng(0).random((3, 8, 10)).astype(np.float32)
    out = evaluate.to_uint8_rgb(chw)
    assert out.shape == (8, 10, 3) and out.dtype == np.uint8
    img = evaluate.draw_detections(chw, GT, GOOD, [0.9, 0.9])
    assert img.shape == (8, 10, 3)


# ---------------------------------------------------------------- cross-validation

def write_run(runs, source, predictions, name=None, **overrides):
    run_dir = runs / (name or f'loso_{source}_run')
    run_dir.mkdir(parents=True)
    args = {'split': f'loso:{source}', 'epochs': 3, 'max_steps': None, 'batch_size': 4, 'lr': 0.005,
            'seed': 5131, 'max_train_images': None, 'max_val_images': None, **overrides}
    (run_dir / 'metrics.json').write_text(json.dumps({'args': args}))
    save_predictions(predictions, run_dir / 'predictions.json')
    return run_dir


def good_fold(val_ids):
    return [pred(i, GOOD) for i in val_ids]


def test_cross_validation_averages_the_folds(tmp_path):
    splits, marking, val = make_world()
    for s in SOURCES:
        rows = good_fold(val[s])
        if s == 'rres_1':
            rows = [pred(val[s][0], GOOD), pred(val[s][1], [])]            # one image with no detections
        write_run(tmp_path, s, rows)
    table, summary = crossval.score_folds(tmp_path, marking, splits)
    assert list(table['split']) == [f'loso:{s}' for s in SOURCES]
    assert list(table['n_images']) == [2] * 5
    assert summary['folds']['loso:rres_1'] == pytest.approx(0.5)
    assert summary['score'] == pytest.approx(np.mean([1, 1, 1, 1, 0.5]))
    assert summary['weighted_score'] == pytest.approx(summary['score'])    # equal fold sizes here
    assert summary['cutoff'] == 0.5


def test_cross_validation_rejects_bad_fold_data(tmp_path):
    splits, marking, val = make_world()
    for s in SOURCES[:-1]:
        write_run(tmp_path, s, good_fold(val[s]))
    with pytest.raises(ValueError, match='rres_1'):                        # fifth fold missing
        crossval.score_folds(tmp_path, marking, splits)

    write_run(tmp_path, 'rres_1', good_fold(val['rres_1'][:1]))           # one image dropped
    with pytest.raises(ValueError, match='missing'):
        crossval.score_folds(tmp_path, marking, splits)


def test_cross_validation_rejects_other_folds_images_and_mixed_settings(tmp_path):
    splits, marking, val = make_world()
    for s in SOURCES:
        rows = good_fold(val[s])
        if s == 'inrae_1':
            rows = good_fold(val['arvalis_1'])                              # the wrong fold's images
        write_run(tmp_path, s, rows)
    with pytest.raises(ValueError, match='not in this split'):
        crossval.score_folds(tmp_path, marking, splits)

    other = tmp_path / 'other'
    other.mkdir()
    for s in SOURCES:
        write_run(other, s, good_fold(val[s]), epochs=10 if s == 'ethz_1' else 3)
    with pytest.raises(ValueError, match='different epochs'):
        crossval.score_folds(other, marking, splits)


def test_cross_validation_rejects_two_runs_and_smoke_runs(tmp_path):
    splits, marking, val = make_world()
    for s in SOURCES:
        write_run(tmp_path, s, good_fold(val[s]))
    write_run(tmp_path, 'ethz_1', good_fold(val['ethz_1']), name='second')
    with pytest.raises(ValueError, match='2 runs'):
        crossval.score_folds(tmp_path, marking, splits)

    smoke = tmp_path / 'smoke'
    smoke.mkdir()
    write_run(smoke, 'ethz_1', good_fold(val['ethz_1']), max_train_images=16)
    with pytest.raises(ValueError, match='not a full fold'):
        crossval.score_folds(smoke, marking, splits)


def test_evaluate_run_never_scores_the_test_split(tmp_path):
    splits, marking, _ = make_world()
    run = write_run(tmp_path, 'ethz_1', [], split='test')
    with pytest.raises(ValueError, match='test.py'):
        evaluate.evaluate_run(run, marking, splits)


# ---------------------------------------------------------------- final test

def write_weights(tmp_path, split='test', **overrides):
    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    (run_dir / 'model.pt').write_bytes(b'weights')
    (run_dir / 'metrics.json').write_text(json.dumps({'args': {'split': split, **overrides}}))
    return run_dir


def test_final_test_scores_once(tmp_path):
    splits, marking, _ = make_world()
    weights, run_args = final_test.check_weights(write_weights(tmp_path))
    predictions = [pred('t_0', GOOD), pred('t_1', [])]
    out = tmp_path / 'final_test'
    results = final_test.finalize(predictions, marking, splits, out, weights, run_args)
    assert results['metrics']['map'] == pytest.approx(0.5)
    assert results['metrics']['cutoff'] == 0.5 and results['metrics']['n_images'] == 2
    assert json.loads((out / 'results.json').read_text())['weights_sha256'] == results['weights_sha256']
    assert len(json.loads((out / 'predictions.json').read_text())) == 2
    with pytest.raises(SystemExit, match='only scored once'):
        final_test.finalize(predictions, marking, splits, out, weights, run_args)


def test_final_test_stops_on_wrong_ids_and_does_not_burn_the_run(tmp_path):
    splits, marking, _ = make_world()
    weights, run_args = final_test.check_weights(write_weights(tmp_path))
    out = tmp_path / 'final_test'
    with pytest.raises(ValueError, match='missing'):
        final_test.finalize([pred('t_0', GOOD)], marking, splits, out, weights, run_args)
    assert not (out / 'results.json').exists()                            # can be run again


def test_final_test_checks_weights_and_split_integrity(tmp_path):
    with pytest.raises(ValueError, match='--split test'):
        final_test.check_weights(write_weights(tmp_path, split='loso:ethz_1'))
    splits, _, _ = make_world()
    assert final_test.check_test_ids(splits) == ['t_0', 't_1']
    splits['naive']['val'].append('t_0')                                   # a test image leaks into dev
    with pytest.raises(ValueError, match='also development images'):
        final_test.check_test_ids(splits)
