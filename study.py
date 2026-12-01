"""Training-set-size study: same number of training steps, different numbers of images.

    python study.py --splits loso:ethz_1
    python study.py --plot-only

Each size is a separate train.py run. Sizes that already finished are skipped, so after a
disconnect run the same command again. Writes summary.csv and learning_curve.png.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from train import resolve_split
from wheat.splits import load_splits

SCORE = 'val_map_0.5:0.75'
MAE = 'val_count_mae'
KEYS = ['split', 'seed', 'max_steps']

# each source always has the same colour and marker, whichever splits are plotted
STYLES = {
    'loso:arvalis_1': ('#2a78d6', 'o'),
    'loso:arvalis_2': ('#eb6834', 's'),
    'loso:ethz_1': ('#1baf7a', '^'),
    'loso:inrae_1': ('#eda100', 'D'),
    'loso:rres_1': ('#e87ba4', 'v'),
}
SURFACE, INK, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e1e0d9'


def load_runs(out):
    """One row per finished and scored --max-steps run in the folder."""
    rows = []
    for path in sorted(Path(out).glob('*/metrics.json')):
        run = json.loads(path.read_text())
        if not run['args'].get('max_steps'):
            continue
        final = run['history'][-1]
        if SCORE not in final:  # trained with --no-eval
            continue
        rows.append({
            **{k: run['args'][k] for k in KEYS},
            'n_train': run['n_train'],
            'n_val': run['n_val'],
            'batch_size': run['args']['batch_size'],
            'lr': run['args']['lr'],
            'score_threshold': run['args']['score_threshold'],
            SCORE: final[SCORE],
            MAE: final[MAE],
            'hours': run['wall_clock_hours'],
            'run': path.parent.name,
        })
    return pd.DataFrame(rows)


def check_comparable(runs):
    """Stop if the runs differ in something other than split, size and seed."""
    for column in ['max_steps', 'batch_size', 'lr', 'score_threshold']:
        values = sorted(runs[column].unique().tolist())
        if len(values) > 1:
            raise ValueError(f'runs use different values of {column}: {values}. '
                             'Use a separate --out folder for each setting.')
    if (runs.groupby('split')['n_val'].nunique() > 1).any():
        raise ValueError('runs on the same split were scored on different numbers of images')
    if runs.duplicated(['split', 'seed', 'n_train']).any():
        raise ValueError('two runs have the same split, seed and size. Delete or move one of them.')


def summarize(runs):
    """Average over seeds, and work out the gain from the previous size."""
    check_comparable(runs)
    table = (runs.groupby(['split', 'n_train'])
             .agg(seeds=('seed', 'nunique'), score=(SCORE, 'mean'), score_min=(SCORE, 'min'),
                  score_max=(SCORE, 'max'), count_mae=(MAE, 'mean'))
             .reset_index().sort_values(['split', 'n_train'], ignore_index=True))
    table['score_gain'] = table.groupby('split')['score'].diff()
    return table


def split_average(table):
    """Unweighted mean over splits, only at sizes that every split in the table has."""
    by_size = table.groupby('n_train').agg(splits=('split', 'nunique'), score=('score', 'mean'),
                                           count_mae=('count_mae', 'mean'))
    n_splits = table['split'].nunique()
    if n_splits < 2:
        return by_size.iloc[:0]
    return by_size[by_size['splits'] == n_splits]


def plot(table, steps, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

    average = split_average(table)
    n_splits = table['split'].nunique()
    sizes = sorted(table['n_train'].unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=SURFACE)
    panels = [('score', 'Kaggle score (higher is better)'),
              ('count_mae', 'Count error per image, MAE (lower is better)')]
    for ax, (column, title) in zip(axes, panels):
        for split, rows in table.groupby('split'):
            color, marker = STYLES.get(split, (MUTED, 'o'))
            ax.plot(rows['n_train'], rows[column], color=color, marker=marker, lw=2, ms=8,
                    mec=SURFACE, mew=1.5, label=split.split(':')[-1])
        if len(average):
            ax.plot(average.index, average[column], color=INK, marker='o', lw=2.5, ms=8,
                    mec=SURFACE, mew=1.5, label=f'mean of {n_splits} sources')
        ax.set_title(title, loc='left', fontsize=11, color=INK)
        ax.set_xscale('log')
        ax.xaxis.set_major_locator(FixedLocator(sizes))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_xlabel('Training images (log scale)', color=MUTED)
        ax.set_facecolor(SURFACE)
        ax.grid(axis='y', color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.spines['bottom'].set_color(GRID)

    held_out = 'Held-out source' + ('s' if n_splits > 1 else f": {table['split'].iloc[0].split(':')[-1]}")
    seeds = sorted(table['seeds'].unique().tolist())
    seed_text = f'{seeds[0]}' if len(seeds) == 1 else f'{seeds[0]}-{seeds[-1]}'
    fig.suptitle(f'{held_out} | {steps:,} training steps per run | seeds per point: {seed_text}',
                 x=0.01, ha='left', fontsize=12, color=INK)
    if n_splits > 1:
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=len(labels), frameon=False,
                   labelcolor=MUTED)
    fig.tight_layout(rect=(0, 0.07 if n_splits > 1 else 0, 1, 1))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def train_missing(args):
    splits = load_splits(args.splits_file)
    for split in args.splits:
        available = len(resolve_split(splits, split)[0])
        if max(args.sizes) > available:
            raise SystemExit(f'{split} only has {available} training images')

    for split in args.splits:
        n_val = len(resolve_split(splits, split)[1])
        if args.max_val_images:
            n_val = min(n_val, args.max_val_images)
        for size in args.sizes:
            runs = load_runs(args.out)
            if len(runs):
                # n_val is included so a smoke test never counts as a finished run
                wanted = {'split': split, 'seed': args.seed, 'n_train': size, 'n_val': n_val,
                          'max_steps': args.max_steps}
                if np.logical_and.reduce([runs[k] == v for k, v in wanted.items()]).any():
                    print(f'skipping {split} with {size} images: already done', flush=True)
                    continue
            print(f'training {split} with {size} images', flush=True)
            command = [sys.executable, 'train.py', '--split', split, '--max-train-images', str(size),
                       '--max-steps', str(args.max_steps), '--seed', str(args.seed),
                       '--root', args.root, '--splits', args.splits_file, '--out', args.out,
                       '--workers', str(args.workers), '--device', args.device]
            if args.max_val_images:
                command += ['--max-val-images', str(args.max_val_images)]
            subprocess.run(command, check=True, cwd=Path(__file__).resolve().parent)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--splits', nargs='+', default=['loso:ethz_1'], choices=list(STYLES))
    parser.add_argument('--sizes', nargs='+', type=int, default=[100, 200, 400, 800, 1559])
    parser.add_argument('--max-steps', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=5131)
    parser.add_argument('--root', default='data')
    parser.add_argument('--splits-file', default='splits/splits.json')
    parser.add_argument('--out', default='runs/study')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--max-val-images', type=int, default=None, help='smoke tests only')
    parser.add_argument('--plot-only', action='store_true',
                        help='make the table and graph from every finished run in --out')
    args = parser.parse_args()
    if min(args.sizes) < 1 or args.max_steps < 1:
        parser.error('--sizes and --max-steps must be at least 1')
    # train.py runs from the repo folder, so these can't depend on where study.py was started
    for name in ['root', 'splits_file', 'out']:
        setattr(args, name, str(Path(getattr(args, name)).resolve()))

    if not args.plot_only:
        train_missing(args)

    runs = load_runs(args.out)
    if runs.empty:
        raise SystemExit(f'no finished --max-steps runs in {args.out}')
    table = summarize(runs)
    table.to_csv(Path(args.out) / 'summary.csv', index=False)
    plot(table, int(runs['max_steps'].iloc[0]), Path(args.out) / 'learning_curve.png')
    print(table.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print('wrote summary.csv and learning_curve.png to', args.out)


if __name__ == '__main__':
    main()
