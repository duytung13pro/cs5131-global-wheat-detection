import pandas as pd
import pytest

from crossval import SOURCES
from plot_leakage import load_scores, plot


def write_inputs(tmp_path, naive_rows, loso_rows):
    naive = tmp_path / 'naive.csv'
    loso = tmp_path / 'loso.csv'
    pd.DataFrame(naive_rows).to_csv(naive, index=False)
    pd.DataFrame(loso_rows).to_csv(loso, index=False)
    return naive, loso


def test_bars_follow_the_source_names_not_the_file_order(tmp_path):
    # files list sources in different orders, so match by name
    naive_rows = [{'seed': 1, 'source': s, 'naive_on_source': 0.5 + 0.1 * k} for k, s in enumerate(SOURCES)]
    loso_rows = [{'split': f'loso:{s}', 'map': 0.1 * k} for k, s in reversed(list(enumerate(SOURCES)))]
    naive, loso = write_inputs(tmp_path, naive_rows[::-1], loso_rows)
    loso_scores, naive_scores = load_scores(naive, loso)
    assert loso_scores == pytest.approx([0.1 * k for k in range(5)])
    assert naive_scores == pytest.approx([0.5 + 0.1 * k for k in range(5)])

    fig = plot(loso_scores, naive_scores, 'Faster R-CNN')
    ax = fig.axes[0]
    heights = [p.get_height() for p in ax.patches]
    assert heights == pytest.approx(loso_scores + naive_scores)
    assert ax.get_title().startswith('Faster R-CNN:')


def test_several_naive_seeds_need_a_choice(tmp_path):
    naive_rows = [{'seed': seed, 'source': s, 'naive_on_source': 0.5} for seed in (1, 2) for s in SOURCES]
    loso_rows = [{'split': f'loso:{s}', 'map': 0.4} for s in SOURCES]
    naive, loso = write_inputs(tmp_path, naive_rows, loso_rows)
    with pytest.raises(ValueError, match='more than one seed'):
        load_scores(naive, loso)
    assert load_scores(naive, loso, seed=2)[1] == [0.5] * 5
