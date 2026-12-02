"""Score the final model on the frozen test set. Run this once, after everything else is locked.

    python train.py --split test --epochs <final number>
    python test.py runs/<test run folder>/model.pt --confirm-final

The weights must come from a finished `train.py --split test` run (trained on all five dev sources).
test.py predicts all 759 test images, saves every detection (no cutoff, no ground truth) to
final_test/predictions.json, checks that the image ids are exactly the test ids, and scores them at
the fixed 0.5 cutoff with evaluate.py. The score is read back from the saved file, so it can be
reproduced from it. The cutoff is not an option: it is not tuned.

The result goes to final_test/results.json. If that file already exists the script stops before it
loads anything, so the test set is scored once. (The guard only sees this folder: commit
final_test/ so the rest of the team sees it too.)
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

from evaluate import DEFAULT_CUTOFF, evaluate, load_checked, save_predictions, split_ids

OUT = 'final_test'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def check_test_ids(splits):
    """The frozen ids must be unique and share nothing with the development images."""
    train_ids, test_ids = split_ids(splits, 'test')
    if len(set(test_ids)) != len(test_ids):
        raise ValueError('the test split has duplicated image ids')
    overlap = set(test_ids) & set(train_ids)
    if overlap:
        raise ValueError(f'{len(overlap)} test images are also development images, e.g. {sorted(overlap)[:3]}')
    return test_ids


def check_weights(weights):
    """Weights path (model.pt, or a run folder) -> (model.pt path, that run's args).

    The run must have finished (metrics.json is written last) and have been trained on all dev images.
    """
    weights = Path(weights)
    if weights.is_dir():
        weights = weights / 'model.pt'
    if not weights.exists():
        raise FileNotFoundError(weights)
    metrics_path = weights.parent / 'metrics.json'
    if not metrics_path.exists():
        raise ValueError(f'{metrics_path} not found, so this run did not finish training')
    run_args = json.loads(metrics_path.read_text())['args']
    if run_args['split'] != 'test':
        raise ValueError(f"these weights were trained with --split {run_args['split']!r}. The final model "
                         'is the one trained with --split test (all five dev sources)')
    if run_args.get('max_train_images'):
        raise ValueError('this run used --max-train-images, so it was not trained on all dev images')
    return weights, run_args


def finalize(predictions, marking, splits, out_dir, weights, run_args):
    """Save the predictions, score them from the saved file, write results.json. Returns the results."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / 'results.json'
    if results_path.exists():
        raise SystemExit(f'{results_path} already exists. The test set is only scored once')

    test_ids = check_test_ids(splits)
    predictions_path = out_dir / 'predictions.json'
    save_predictions(predictions, predictions_path)
    # score what was saved, and stop on a missing, extra or duplicated image
    scored = load_checked(predictions_path, marking, test_ids)
    metrics = evaluate(scored, DEFAULT_CUTOFF)

    results = {
        'weights': str(weights),
        'weights_sha256': sha256(weights),
        'trained_with': {k: run_args.get(k) for k in ['split', 'epochs', 'max_steps', 'batch_size',
                                                      'lr', 'seed']},
        'test_sources': splits['test_sources'],
        'time': time.strftime('%Y-%m-%d %H:%M:%S'),
        'metrics': metrics,
    }
    with open(results_path, 'x') as f:  # 'x' fails rather than overwrite
        json.dump(results, f, indent=1)
    return results


def make_predictions(weights, test_ids, args, marking):
    import torch
    from torch.utils.data import DataLoader

    from train import pick_device, predict
    from wheat.dataset import WheatDataset, collate_batch
    from wheat.model import build_model

    device = pick_device(args.device)
    loader = DataLoader(WheatDataset(args.root, marking, test_ids), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers, collate_fn=collate_batch)
    # built exactly as train.py does; pretrained=False would use different batch norm layers
    model = build_model(pretrained=True)
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    return predict(model.to(device), loader, device)


def main():
    from wheat.annotations import load_marking
    from wheat.splits import load_splits

    parser = argparse.ArgumentParser(description='Score the final model on the frozen test set, once.')
    parser.add_argument('weights', type=Path, help='model.pt of a finished --split test run (or its folder)')
    parser.add_argument('--root', default='data')
    parser.add_argument('--splits', default='splits/splits.json')
    parser.add_argument('--out', default=OUT)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--confirm-final', action='store_true',
                        help='required: the models and all settings are final, and this is the one scoring')
    args = parser.parse_args()

    if (Path(args.out) / 'results.json').exists():
        parser.error(f'{Path(args.out) / "results.json"} already exists. The test set is only scored once')
    weights, run_args = check_weights(args.weights)
    splits = load_splits(args.splits)
    test_ids = check_test_ids(splits)
    if not args.confirm_final:
        parser.error('this scores the frozen test set and can only be done once. '
                     'Add --confirm-final when the models and all settings are final')

    marking = load_marking(args.root)
    predictions = make_predictions(weights, test_ids, args, marking)
    results = finalize(predictions, marking, splits, args.out, weights, run_args)

    m = results['metrics']
    print(f"test set ({', '.join(results['test_sources'])}): {m['n_images']} images, cutoff {m['cutoff']}")
    for key in ['map', 'ap_0.5', 'ap_0.75', 'precision', 'recall', 'f1', 'count_mae', 'count_rmse']:
        print(f'  {key:10s} {m[key]:.4f}')
    print('wrote', Path(args.out) / 'predictions.json', 'and', Path(args.out) / 'results.json')


if __name__ == '__main__':
    main()
