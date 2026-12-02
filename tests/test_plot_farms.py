import pandas as pd
import pytest

from crossval import SOURCES
from plot_farms import fold_scores, naive_scores, plot


def test_scores_follow_farm_names_not_file_order(tmp_path):
    path = tmp_path / 'cv.csv'
    rows = [{'split': f'loso:{s}', 'map': 0.1 * k} for k, s in enumerate(SOURCES)]
    pd.DataFrame(rows[::-1]).to_csv(path, index=False)
    assert fold_scores(path) == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4])


def test_one_bar_per_farm_per_model_and_no_mean():
    a, b = [0.5, 0.4, 0.4, 0.6, 0.7], [0.1, 0.0, 0.1, 0.1, 0.2]
    ax = plot([('A', a, None), ('B', b, None)]).axes[0]
    assert [p.get_height() for p in ax.patches] == pytest.approx(a + b)
    assert [t.get_text() for t in ax.get_xticklabels()] == SOURCES


def test_with_naive_each_model_gets_its_loso_then_naive_bar():
    # bars go model by model (A loso, A naive, B loso, B naive) so each pair reads like the 4-bar chart
    a, an = [0.5] * 5, [0.6] * 5
    b, bn = [0.1] * 5, [0.12] * 5
    ax = plot([('A', a, an), ('B', b, bn)]).axes[0]
    assert [p.get_height() for p in ax.patches] == pytest.approx(a + an + b + bn)
    assert ax.get_legend_handles_labels()[1] == ['A, LOSO', 'A, naive', 'B, LOSO', 'B, naive']


def test_naive_scores_by_farm_name(tmp_path):
    path = tmp_path / 'leak.csv'
    rows = [{'seed': 1, 'source': s, 'naive_on_source': 0.1 * k} for k, s in enumerate(SOURCES)]
    pd.DataFrame(rows[::-1]).to_csv(path, index=False)
    assert naive_scores(path) == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4])
