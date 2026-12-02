import json
import sys

import cv2
import numpy as np
import pytest
import torch

import predict as predict_script
import train


class TinyModel(torch.nn.Module):
    """Stands in for Faster R-CNN, so these tests don't download any weights."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(1))

    def forward(self, images, targets=None):
        if self.training:
            return {'loss': (self.w ** 2).sum()}
        return [{'boxes': torch.tensor([[1., 1., 5., 5.]]), 'scores': torch.tensor([0.9])} for _ in images]


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Returns a function that runs train.py or predict.py on four small fake images."""
    (tmp_path / 'data/train').mkdir(parents=True)
    rows = ['image_id,width,height,bbox,source']
    for image_id in 'abcd':
        cv2.imwrite(str(tmp_path / f'data/train/{image_id}.jpg'), np.zeros((16, 16, 3), np.uint8))
        rows.append(f'{image_id},16,16,"[1.0, 1.0, 4.0, 4.0]",s')
    (tmp_path / 'data/train.csv').write_text('\n'.join(rows))
    fold = {'train': ['a'], 'val': ['b']}
    (tmp_path / 'splits.json').write_text(json.dumps(
        {'test': ['c', 'd'], 'naive': fold, 'loso': {'ethz_1': fold}}))
    for module in [train, predict_script]:
        monkeypatch.setattr(module, 'build_model', lambda pretrained=True: TinyModel())

    def call(module, *args):
        monkeypatch.setattr(sys, 'argv', [
            'script', *map(str, args), '--root', str(tmp_path / 'data'),
            '--splits', str(tmp_path / 'splits.json'), '--workers', '0', '--device', 'cpu'])
        module.main()

    def train_run(*args):
        out = tmp_path / 'runs'
        call(train, *args, '--out', out)
        return next(out.iterdir())

    call.train = train_run
    return call


def forbid_scoring(monkeypatch, module):
    def fail(*args, **kwargs):
        raise AssertionError('this must not predict or score')
    for name in ['predict', 'calculate_final_score']:
        if module is train or name == 'calculate_final_score':
            monkeypatch.setattr(module, name, fail)


@pytest.mark.parametrize('args', [
    ['--split', 'loso:ethz_1', '--no-eval', '--epochs', '2'],
    ['--split', 'loso:ethz_1', '--no-eval', '--max-steps', '3'],
    ['--split', 'test', '--epochs', '2'],
    ['--split', 'test', '--max-steps', '3'],
])
def test_train_only(run, monkeypatch, args):
    forbid_scoring(monkeypatch, train)
    run_dir = run.train(*args)
    assert (run_dir / 'model.pt').exists()
    assert not (run_dir / 'predictions.json').exists()
    metrics = json.loads((run_dir / 'metrics.json').read_text())
    assert metrics['args']['no_eval']
    assert all(set(row) == {'epoch', 'step', 'train_loss'} for row in metrics['history'])


def test_default_still_scores(run):
    run_dir = run.train('--split', 'loso:ethz_1', '--epochs', '2')
    history = json.loads((run_dir / 'metrics.json').read_text())['history']
    assert len(history) == 2 and all('val_map_0.5:0.75' in row for row in history)
    assert (run_dir / 'predictions.json').exists()


def test_final_test_is_not_scored_and_only_runs_once(run, monkeypatch, capsys):
    run_dir = run.train('--split', 'test', '--epochs', '1')
    forbid_scoring(monkeypatch, predict_script)

    with pytest.raises(SystemExit):
        run(predict_script, run_dir)
    assert 'needs --final-test' in capsys.readouterr().err
    with pytest.raises(SystemExit):
        run(predict_script, run_dir, '--final-test', '--max-images', '1')
    assert not (run_dir / 'predictions.json').exists()

    run(predict_script, run_dir, '--final-test')
    assert 'not scored' in capsys.readouterr().out
    rows = json.loads((run_dir / 'predictions.json').read_text())
    assert [row['image_id'] for row in rows] == ['c', 'd']

    with pytest.raises(SystemExit):
        run(predict_script, run_dir, '--final-test')
    assert 'already exists' in capsys.readouterr().err


def test_final_test_needs_a_finished_test_run(run, capsys):
    run_dir = run.train('--split', 'loso:ethz_1', '--epochs', '1')
    with pytest.raises(SystemExit):
        run(predict_script, run_dir, '--final-test')
    assert 'only for runs trained with --split test' in capsys.readouterr().err

    (run_dir / 'metrics.json').unlink()
    with pytest.raises(SystemExit):
        run(predict_script, run_dir, '--split', 'test', '--final-test')
    assert 'did not finish' in capsys.readouterr().err


@pytest.mark.parametrize('flag', [True, False])
def test_augment_flag_only_touches_training_images(run, monkeypatch, flag):
    # val images must never be augmented, or the score would change from run to run
    made = []
    real = train.WheatDataset

    def record(root, marking, ids, augment=False):
        made.append((list(ids), augment))
        return real(root, marking, ids, augment=augment)

    monkeypatch.setattr(train, 'WheatDataset', record)
    args = ['--split', 'loso:ethz_1', '--epochs', '1'] + (['--augment'] if flag else [])
    run_dir = run.train(*args)
    assert made == [(['a'], flag), (['b'], False)]
    assert ('_aug_' in run_dir.name) == flag
