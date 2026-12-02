import pandas as pd
import pytest

from crossval import SOURCES
from plot_farms import fold_scores, plot


def test_scores_follow_farm_names_not_file_order(tmp_path):
    path = tmp_path / 'cv.csv'
    rows = [{'split': f'loso:{s}', 'map': 0.1 * k} for k, s in enumerate(SOURCES)]
    pd.DataFrame(rows[::-1]).to_csv(path, index=False)
    assert fold_scores(path) == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4])


def test_one_bar_per_farm_per_model_and_no_mean():
    a, b = [0.5, 0.4, 0.4, 0.6, 0.7], [0.1, 0.0, 0.1, 0.1, 0.2]
    ax = plot([('A', a), ('B', b)]).axes[0]
    assert [p.get_height() for p in ax.patches] == pytest.approx(a + b)
    assert [t.get_text() for t in ax.get_xticklabels()] == SOURCES
