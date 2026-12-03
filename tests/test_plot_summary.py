import pandas as pd
import pytest

from crossval import SOURCES
from plot_summary import loso_mean, plot


def test_loso_is_the_plain_mean_of_folds(tmp_path):
    # same as crossval.py: every farm counts the same, no matter how many images it has
    path = tmp_path / 'cv.csv'
    pd.DataFrame({'split': [f'loso:{s}' for s in SOURCES], 'map': [0.1, 0.2, 0.3, 0.4, 0.5],
                  'n_images': [1000, 10, 10, 10, 10]}).to_csv(path, index=False)
    assert loso_mean(path) == pytest.approx(0.3)


def test_missing_fold_is_an_error(tmp_path):
    path = tmp_path / 'cv.csv'
    pd.DataFrame({'split': [f'loso:{s}' for s in SOURCES[:4]], 'map': [0.1] * 4}).to_csv(path, index=False)
    with pytest.raises(ValueError, match='missing'):
        loso_mean(path)


def test_bars_match_the_numbers():
    fig = plot([('A', 0.5, 0.66, None), ('B', 0.12, 0.12, None)])
    heights = [p.get_height() for p in fig.axes[0].patches]
    assert heights == pytest.approx([0.5, 0.12, 0.66, 0.12])
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == ['A', 'B']


def test_test_bar_is_added_only_when_given():
    ax = plot([('A', 0.5, 0.66, 0.56), ('B', 0.12, 0.12, 0.09)]).axes[0]
    heights = [p.get_height() for p in ax.patches]
    assert heights == pytest.approx([0.5, 0.12, 0.66, 0.12, 0.56, 0.09])
    assert 'test set' in ax.get_title()
