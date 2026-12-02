"""Fine-tune Faster R-CNN on one split and score it with the competition metric.

    python train.py --split loso:ethz_1
    python train.py --split naive
    python train.py --split loso:ethz_1 --max-train-images 400 --max-steps 2000
    python train.py --split naive --no-eval    # train only, use predict.py afterwards
    python train.py --split test        # final model: trains on all dev images, never scores
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from wheat.annotations import load_marking
from wheat.dataset import WheatDataset, collate_batch
from wheat.metric import calculate_final_score
from wheat.model import build_model
from wheat.predictions import save_predictions
from wheat.splits import load_splits


def pick_device(name):
    if name != 'auto':
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def resolve_split(splits, name):
    if name == 'naive':
        return splits['naive']['train'], splits['naive']['val']
    if name == 'test':
        train = sorted(set(splits['naive']['train']) | set(splits['naive']['val']))
        return train, splits['test']
    if name.startswith('loso:'):
        fold = splits['loso'][name.split(':', 1)[1]]
        return fold['train'], fold['val']
    raise ValueError(f'unknown split {name!r}')


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out = []
    for images, targets, image_ids in loader:
        detections = model([im.to(device) for im in images])
        for det, tgt, image_id in zip(detections, targets, image_ids):
            out.append({
                'image_id': image_id,
                'gt_boxes': tgt['boxes'].numpy(),
                'pred_boxes': det['boxes'].cpu().numpy(),
                'scores': det['scores'].cpu().numpy(),
            })
    return out


def count_mae(predictions, score_threshold):
    errors = [abs(int((p['scores'] > score_threshold).sum()) - len(p['gt_boxes'])) for p in predictions]
    return float(np.mean(errors))


def log_progress(epoch, epochs, step, total_steps, loss, start):
    """One line: where training is, the latest loss, time used and a rough time left."""
    elapsed = time.time() - start
    left = elapsed / step * (total_steps - step)
    print(f'epoch {epoch + 1}/{epochs}  step {step}/{total_steps} ({step / total_steps:.0%})  '
          f'loss {loss:.3f}  {elapsed / 60:.1f} min elapsed, ~{left / 60:.1f} min left', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='data')
    parser.add_argument('--splits', default='splits/splits.json')
    parser.add_argument('--split', required=True, help='naive | test | loso:<source>')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--max-steps', type=int, default=None,
                        help='train for exactly this many steps instead of --epochs, with a per-step '
                             'learning rate schedule, and score once at the end')
    parser.add_argument('--no-eval', action='store_true',
                        help='train and save model.pt without making or scoring predictions '
                             '(always on for --split test)')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=0.005)
    parser.add_argument('--score-threshold', type=float, default=0.5)
    parser.add_argument('--max-train-images', type=int, default=None,
                        help='use only the first N training images (training-set-size study, smoke tests)')
    parser.add_argument('--max-val-images', type=int, default=None)
    parser.add_argument('--augment', action='store_true', help='flips, zoom-in crop and color jitter on training images')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--seed', type=int, default=5131)
    parser.add_argument('--out', default='runs')
    parser.add_argument('--log-every', type=int, default=20,
                        help='print progress every N steps (the first and last step always print); '
                             '0 turns it off')
    args = parser.parse_args()
    if args.max_steps is not None and args.max_steps < 1:
        parser.error('--max-steps must be at least 1')
    if args.split == 'test':
        # the frozen test set must not be looked at during training
        args.no_eval = True

    seed_everything(args.seed)
    device = pick_device(args.device)
    marking = load_marking(args.root)
    train_ids, val_ids = resolve_split(load_splits(args.splits), args.split)
    if args.max_train_images:
        train_ids = list(np.random.default_rng(args.seed).permutation(train_ids)[:args.max_train_images])
    if args.max_val_images:
        val_ids = val_ids[:args.max_val_images]

    train_loader = DataLoader(WheatDataset(args.root, marking, train_ids, augment=args.augment), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers, collate_fn=collate_batch,
                              generator=torch.Generator().manual_seed(args.seed),
                              # small subsets go through many short epochs in --max-steps mode
                              persistent_workers=bool(args.max_steps and args.workers))
    val_loader = DataLoader(WheatDataset(args.root, marking, val_ids), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers, collate_fn=collate_batch)

    model = build_model(pretrained=True).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_steps or args.epochs)

    name = args.split.replace(':', '_')
    if args.max_steps:
        name += f'_n{len(train_ids)}_steps{args.max_steps}_seed{args.seed}'
    if args.augment:
        name += '_aug'
    run_dir = Path(args.out) / f"{name}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    history = []
    start = time.time()
    step = 0
    epochs = math.ceil(args.max_steps / len(train_loader)) if args.max_steps else args.epochs
    total_steps = args.max_steps or epochs * len(train_loader)
    print(f'training on {len(train_ids)} images, {total_steps} steps, device {device}', flush=True)
    for epoch in range(epochs):
        model.train()
        losses = []
        for images, targets, _ in train_loader:
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss = sum(model(images, targets).values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            step += 1
            if args.log_every and (step == 1 or step % args.log_every == 0 or step == total_steps):
                log_progress(epoch, epochs, step, total_steps, losses[-1], start)
            if args.max_steps:
                scheduler.step()
                if step == args.max_steps:
                    break
        if not args.max_steps:
            scheduler.step()
        elif step < args.max_steps:
            continue

        row = {'epoch': epoch, 'step': step, 'train_loss': float(np.mean(losses))}
        if not args.no_eval:
            if args.log_every:
                print(f'scoring {len(val_ids)} validation images...', flush=True)
            predictions = predict(model, val_loader, device)
            row.update({
                'val_map_0.5:0.75': calculate_final_score(predictions, args.score_threshold),
                'val_ap_0.5': calculate_final_score(predictions, args.score_threshold, thresholds=(0.5,)),
                'val_ap_0.75': calculate_final_score(predictions, args.score_threshold, thresholds=(0.75,)),
                'val_count_mae': count_mae(predictions, args.score_threshold),
            })
        history.append(row)
        print(json.dumps(row))
        torch.save(model.state_dict(), run_dir / 'model.pt')

    if not args.no_eval:
        save_predictions(predictions, run_dir / 'predictions.json')
    summary = {
        'args': vars(args),
        'device': str(device),
        'n_train': len(train_ids),
        'n_val': len(val_ids),
        'wall_clock_hours': (time.time() - start) / 3600,
        'history': history,
    }
    (run_dir / 'metrics.json').write_text(json.dumps(summary, indent=1))
    print('wrote', run_dir)


if __name__ == '__main__':
    main()
