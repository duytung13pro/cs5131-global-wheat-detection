import json

import pytest

from study import MAE, SCORE, load_runs, split_average, summarize


def add_run(out, split, n_train, score, seed=5131, max_steps=2000, n_val=10):
    run = out / f'{split.replace(":", "_")}_{n_train}_{seed}_{max_steps}'
    run.mkdir()
    (run / 'metrics.json').write_text(json.dumps({
        'args': {'split': split, 'seed': seed, 'max_steps': max_steps, 'batch_size': 4, 'lr': 0.005,
                 'score_threshold': 0.5},
        'n_train': n_train, 'n_val': n_val, 'wall_clock_hours': 1.0,
        'history': [{SCORE: score, MAE: 5.0}],
    }))


def test_gain_and_seed_average(tmp_path):
    add_run(tmp_path, 'loso:ethz_1', 100, 0.4, seed=1)
    add_run(tmp_path, 'loso:ethz_1', 100, 0.6, seed=2)
    add_run(tmp_path, 'loso:ethz_1', 200, 0.7, seed=1)
    table = summarize(load_runs(tmp_path))
    assert table['seeds'].tolist() == [2, 1]
    assert table['score'].tolist() == pytest.approx([0.5, 0.7])
    assert table['score_gain'].iloc[1] == pytest.approx(0.2)


def test_average_only_where_all_splits_finished(tmp_path):
    add_run(tmp_path, 'loso:ethz_1', 100, 0.4)
    add_run(tmp_path, 'loso:ethz_1', 200, 0.5)
    add_run(tmp_path, 'loso:rres_1', 100, 0.6)
    average = split_average(summarize(load_runs(tmp_path)))
    assert average.index.tolist() == [100]
    assert average['score'].tolist() == pytest.approx([0.5])


def test_rejects_runs_that_are_not_comparable(tmp_path):
    add_run(tmp_path, 'loso:ethz_1', 100, 0.4, max_steps=2000)
    add_run(tmp_path, 'loso:ethz_1', 200, 0.5, max_steps=3900)
    with pytest.raises(ValueError, match='max_steps'):
        summarize(load_runs(tmp_path))


def test_rejects_partial_validation(tmp_path):
    add_run(tmp_path, 'loso:ethz_1', 100, 0.4, n_val=8)
    add_run(tmp_path, 'loso:ethz_1', 200, 0.5, n_val=747)
    with pytest.raises(ValueError, match='different numbers of images'):
        summarize(load_runs(tmp_path))


def test_unscored_runs_are_ignored(tmp_path):
    add_run(tmp_path, 'loso:ethz_1', 100, 0.4)
    path = next(tmp_path.glob('*/metrics.json'))
    run = json.loads(path.read_text())
    run['history'] = [{'train_loss': 1.0}]
    path.write_text(json.dumps(run))
    assert load_runs(tmp_path).empty


def test_normal_runs_are_ignored(tmp_path):
    add_run(tmp_path, 'loso:ethz_1', 1867, 0.7, max_steps=None)
    assert load_runs(tmp_path).empty
