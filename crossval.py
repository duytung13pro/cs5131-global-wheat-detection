"""Leave-one-source-out cross-validation score: one model per held-out source, scored on that source.

    python crossval.py --runs runs/cv                     # score five finished runs
    python crossval.py --runs runs/cv --train --epochs 10 # train the folds that are missing first

Each fold is a normal `train.py --split loso:<source>` run. For every fold this script checks that
predictions.json has exactly the fold's validation image ids (no duplicates, nothing missing, nothing
extra, images with no detections included), scores it with evaluate.py at the fixed 0.5 cutoff, and
then averages the five fold scores. The cutoff is not an option on purpose: it is not tuned on
validation data.

The headline number is the plain mean of the five fold scores, so each held-out source counts the
same. The image-weighted mean is shown too, since the folds have different sizes. Writes
cv_summary.csv and cv_summary.json to the runs folder.

--runs must hold exactly one finished full-size run per fold, all trained with the same settings.
Keep smoke tests and the training-set-size study in other folders.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import DEFAULT_CUTOFF, evaluate_run

SOURCES = ['arvalis_1', 'arvalis_2', 'ethz_1', 'inrae_1', 'rres_1']
SAME_SETTINGS = ['epochs', 'max_steps', 'batch_size', 'lr']
COLUMNS = ['split', 'n_images', 'map', 'ap_0.5', 'ap_0.75', 'precision', 'recall', 'f1',
           'count_mae', 'count_rmse', 'seed', 'run']


def find_fold_runs(runs_dir):
    """{source: run folder} for the finished runs in runs_dir. Raises if a fold has more than one."""
    found = {}
    for path in sorted(Path(runs_dir).glob('*/metrics.json')):
        args = json.loads(path.read_text())['args']
        split = args['split']
        if not split.startswith('loso:'):
            continue
        source = split.split(':', 1)[1]
        if args.get('max_train_images') or args.get('max_val_images'):
            raise ValueError(f'{path.parent.name} used --max-train-images or --max-val-images, so it is '
                             'not a full fold. Move it out of this folder')
        found.setdefault(source, []).append(path.parent)
    for source, paths in found.items():
        if len(paths) > 1:
            raise ValueError(f'fold {source} has {len(paths)} runs: {[p.name for p in paths]}. '
                             'Keep one per fold, or use a separate --runs folder for each setting')
    return {source: paths[0] for source, paths in found.items()}


def check_same_settings(run_dirs):
    settings = {d.name: json.loads((d / 'metrics.json').read_text())['args'] for d in run_dirs}
    for key in SAME_SETTINGS:
        values = {json.dumps(a.get(key)) for a in settings.values()}
        if len(values) > 1:
            raise ValueError(f'the folds were trained with different {key}: '
                             f'{ {name: a.get(key) for name, a in settings.items()} }')


def score_folds(runs_dir, marking, splits, cutoff=DEFAULT_CUTOFF):
    """Score the five folds and return (table with one row per fold, summary dict)."""
    runs = find_fold_runs(runs_dir)
    missing = [s for s in SOURCES if s not in runs]
    if missing:
        raise ValueError(f'no finished run for fold(s) {missing} in {runs_dir}. '
                         'Train them (add --train) or point --runs at the right folder')
    unknown = sorted(set(runs) - set(SOURCES))
    if unknown:
        raise ValueError(f'runs for unknown source(s) {unknown}')
    check_same_settings([runs[s] for s in SOURCES])

    rows = []
    for source in SOURCES:
        run_dir = runs[source]
        result = evaluate_run(run_dir, marking, splits, cutoff, split=f'loso:{source}')
        seed = json.loads((run_dir / 'metrics.json').read_text())['args'].get('seed')
        rows.append({**result, 'seed': seed})
    table = pd.DataFrame(rows)[COLUMNS]

    scores = table['map'].to_numpy()
    summary = {
        'cutoff': cutoff,
        'n_folds': len(table),
        'score': float(scores.mean()),
        'std': float(scores.std(ddof=1)),
        'min': float(scores.min()),
        'max': float(scores.max()),
        'weighted_score': float(np.average(scores, weights=table['n_images'])),
        'folds': {row['split']: row['map'] for row in rows},
    }
    return table, summary


def train_missing(args):
    runs_dir = Path(args.runs)
    done = find_fold_runs(runs_dir) if runs_dir.exists() else {}
    for source in SOURCES:
        run_dir = done.get(source)
        if run_dir is not None and (run_dir / 'predictions.json').exists():
            print(f'skipping {source}: already done ({run_dir.name})', flush=True)
            continue
        if run_dir is not None:
            raise SystemExit(f'{run_dir.name} has no predictions.json (trained with --no-eval?). '
                             'Run predict.py on it, or move it away and train again')
        print(f'training fold {source}', flush=True)
        command = [sys.executable, 'train.py', '--split', f'loso:{source}', '--seed', str(args.seed),
                   '--root', args.root, '--splits', args.splits, '--out', str(runs_dir),
                   '--workers', str(args.workers), '--device', args.device]
        if args.epochs is not None:
            command += ['--epochs', str(args.epochs)]
        if args.max_steps is not None:
            command += ['--max-steps', str(args.max_steps)]
        if args.log_every is not None:
            command += ['--log-every', str(args.log_every)]
        subprocess.run(command, check=True, cwd=Path(__file__).resolve().parent)


def main():
    from wheat.annotations import load_marking
    from wheat.splits import load_splits

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--runs', default='runs/cv', help='folder with one finished run per fold')
    parser.add_argument('--root', default='data')
    parser.add_argument('--splits', default='splits/splits.json')
    parser.add_argument('--train', action='store_true', help='train the folds that have no run yet')
    parser.add_argument('--epochs', type=int, default=None, help='passed to train.py (its default is 10)')
    parser.add_argument('--max-steps', type=int, default=None, help='passed to train.py')
    parser.add_argument('--log-every', type=int, default=None,
                        help='passed to train.py: print progress every N steps (its default is 20)')
    parser.add_argument('--seed', type=int, default=5131)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    # train.py runs from the repo folder, so these can't depend on where this was started
    for name in ['root', 'splits', 'runs']:
        setattr(args, name, str(Path(getattr(args, name)).resolve()))

    if args.train:
        train_missing(args)

    table, summary = score_folds(args.runs, load_marking(args.root), load_splits(args.splits))
    out = Path(args.runs)
    table.to_csv(out / 'cv_summary.csv', index=False)
    (out / 'cv_summary.json').write_text(json.dumps(summary, indent=1))
    print(table.drop(columns=['run']).to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print(f"\ncross-validated score (mean of {summary['n_folds']} folds, cutoff {summary['cutoff']}): "
          f"{summary['score']:.4f}  (std {summary['std']:.4f}, min {summary['min']:.4f}, "
          f"max {summary['max']:.4f})")
    print(f"image-weighted mean: {summary['weighted_score']:.4f}")
    print('wrote cv_summary.csv and cv_summary.json to', out)


if __name__ == '__main__':
    main()
