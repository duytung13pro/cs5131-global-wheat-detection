"""Write predictions.json for a finished run, using its saved model.pt.

    python predict.py runs/loso_ethz_1_20261201-190000

Works on runs made before train.py saved predictions. The split is read from metrics.json.
If the run stopped before metrics.json was written, pass --split.

The frozen test set needs --final-test and a finished --split test run. It only saves the
predictions, without a score, and won't replace them once they exist.
"""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from train import pick_device, predict, resolve_split
from wheat.annotations import load_marking
from wheat.dataset import WheatDataset, collate_batch
from wheat.metric import calculate_final_score
from wheat.model import build_model
from wheat.predictions import save_predictions
from wheat.splits import load_splits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--root', default='data')
    parser.add_argument('--splits', default='splits/splits.json')
    parser.add_argument('--split', help='only needed if the run has no metrics.json')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--score-threshold', type=float, default=0.5,
                        help='only used for the printed score; all boxes are saved')
    parser.add_argument('--final-test', action='store_true',
                        help='make the final predictions on the frozen test set')
    parser.add_argument('--max-images', type=int, default=None, help='smoke tests only')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()

    metrics_path = args.run_dir / 'metrics.json'
    run_split = json.loads(metrics_path.read_text())['args']['split'] if metrics_path.exists() else None
    if run_split and args.split and run_split != args.split:
        parser.error(f'this run was trained on {run_split!r}, not {args.split!r}')
    split = run_split or args.split
    if split is None:
        parser.error('no metrics.json in the run folder, so --split is required')
    out = args.run_dir / 'predictions.json'
    if args.final_test != (split == 'test'):
        parser.error('the frozen test set needs --final-test' if split == 'test'
                     else f'--final-test is only for runs trained with --split test, not {split!r}')
    if args.final_test:
        if run_split is None:
            parser.error('no metrics.json, so this test run did not finish training')
        if args.max_images:
            parser.error('--max-images cannot be used with --final-test')
        if out.exists():
            parser.error(f'{out} already exists. The test set is only used once')

    device = pick_device(args.device)
    marking = load_marking(args.root)
    _, val_ids = resolve_split(load_splits(args.splits), split)
    if args.max_images:
        val_ids = val_ids[:args.max_images]
    loader = DataLoader(WheatDataset(args.root, marking, val_ids), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers, collate_fn=collate_batch)

    # Build it exactly as train.py does. With pretrained=False torchvision uses different
    # batch norm layers, which would change the predictions even with the same weights.
    model = build_model(pretrained=True)
    model.load_state_dict(torch.load(args.run_dir / 'model.pt', map_location='cpu', weights_only=True))
    predictions = predict(model.to(device), loader, device)

    save_predictions(predictions, out)
    if args.final_test:
        print(f'{split}: {len(predictions)} images, not scored')
    else:
        print(f'{split}: {len(predictions)} images, '
              f'score {calculate_final_score(predictions, args.score_threshold):.4f}')
    print('wrote', out)


if __name__ == '__main__':
    main()
