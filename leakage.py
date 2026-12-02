"""Compare naive split vs leave-one-source-out (LOSO) scores per source.

    python leakage.py --naive runs/naive --cv runs/cv

paired = only the images that are in both the naive val set and the LOSO fold, so the gap
is just whether the source was in training.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from crossval import SOURCES, find_fold_runs
from evaluate import DEFAULT_CUTOFF, image_scores, load_checked, split_ids


def run_seed(run_dir):
    return json.loads((Path(run_dir) / 'metrics.json').read_text())['args']['seed']


def per_image(run_dir, marking, splits, split, cutoff=DEFAULT_CUTOFF):
    # score of each val image
    run_dir = Path(run_dir)
    trained_on = json.loads((run_dir / 'metrics.json').read_text())['args']['split']
    if trained_on != split:
        raise ValueError(f'{run_dir} was trained on {trained_on!r}, not {split!r}')
    predictions = load_checked(run_dir / 'predictions.json', marking, split_ids(splits, split)[1])
    return {r['image_id']: r['ap'] for r in image_scores(predictions, cutoff)}


def naive_by_source(naive_scores, source_of):
    out = {}
    for source in SOURCES:
        values = [v for i, v in naive_scores.items() if source_of[i] == source]
        out[source] = (len(values), float(np.mean(values)) if values else float('nan'))
    return out


def paired(naive_scores, fold_scores):
    # only images both runs scored
    shared = sorted(set(naive_scores) & set(fold_scores))
    if not shared:
        raise ValueError('the naive run and the fold share no validation images')
    return (len(shared), float(np.mean([naive_scores[i] for i in shared])),
            float(np.mean([fold_scores[i] for i in shared])))


def compare(naive_runs, cv_dirs, marking, splits, source_of, cutoff=DEFAULT_CUTOFF):
    naive = {run_seed(r): per_image(r, marking, splits, 'naive', cutoff) for r in naive_runs}
    cv = {}
    for d in cv_dirs:
        folds = find_fold_runs(d)
        missing = [s for s in SOURCES if s not in folds]
        if missing:
            raise ValueError(f'{d} is missing fold(s) {missing}')
        seeds = {run_seed(folds[s]) for s in SOURCES}
        if len(seeds) != 1:
            raise ValueError(f'{d} mixes training seeds {sorted(seeds)}')
        cv[seeds.pop()] = {s: per_image(folds[s], marking, splits, f'loso:{s}', cutoff) for s in SOURCES}

    rows = []
    for seed, scores in sorted(naive.items()):
        for source, (n, mean) in naive_by_source(scores, source_of).items():
            row = {'seed': seed, 'source': source, 'naive_n': n, 'naive_on_source': mean}
            if seed in cv:
                fold = cv[seed][source]
                row['loso_n'] = len(fold)
                row['loso_fold'] = float(np.mean(list(fold.values())))
                row['paired_n'], row['paired_naive'], row['paired_loso'] = paired(scores, fold)
                row['paired_gap'] = row['paired_naive'] - row['paired_loso']
            rows.append(row)

    headline = {
        'naive': {seed: float(np.mean(list(s.values()))) for seed, s in naive.items()},
        'loso_mean_of_folds': {seed: float(np.mean([np.mean(list(f[s].values())) for s in SOURCES]))
                               for seed, f in cv.items()},
    }
    return pd.DataFrame(rows), headline


def main():
    from wheat.annotations import load_image_table, load_marking
    from wheat.splits import load_splits

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--naive', nargs='+', required=True, help='finished naive runs')
    parser.add_argument('--cv', nargs='*', default=[], help='crossval folders, one per seed')
    parser.add_argument('--root', default='data')
    parser.add_argument('--splits', default='splits/splits.json')
    parser.add_argument('--out', default='runs/leakage')
    args = parser.parse_args()

    table = load_image_table(args.root)
    source_of = dict(zip(table['image_id'], table['source']))
    rows, headline = compare(args.naive, args.cv, load_marking(args.root), load_splits(args.splits),
                             source_of)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / 'leakage_per_source.csv', index=False)
    summary = {'cutoff': DEFAULT_CUTOFF, **headline}
    if 'paired_gap' in rows:
        paired_rows = rows.dropna(subset=['paired_gap'])
        summary['paired_gap_mean_of_sources'] = {
            int(seed): float(g['paired_gap'].mean()) for seed, g in paired_rows.groupby('seed')}
    (out / 'leakage.json').write_text(json.dumps(summary, indent=1, default=str))
    print(rows.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print(json.dumps(summary, indent=1, default=str))
    print('wrote leakage.json and leakage_per_source.csv to', out)


if __name__ == '__main__':
    main()
