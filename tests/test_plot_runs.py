import pandas as pd
import pytest

from plot_runs import KEYS, cv_row, plot


def test_cv_row_picks_the_split(tmp_path):
    path = tmp_path / 'cv.csv'
    rows = [{'split': s, **{k: v for k in KEYS}} for s, v in [('loso:a', 0.1), ('loso:b', 0.2)]]
    pd.DataFrame(rows).to_csv(path, index=False)
    assert cv_row(path, 'loso:b') == {k: pytest.approx(0.2) for k in KEYS}
    with pytest.raises(ValueError):
        cv_row(path, 'loso:c')


def test_bars_match_the_metrics():
    a = {k: 0.3 for k in KEYS}
    b = {k: 0.4 for k in KEYS}
    ax = plot([('A', a), ('B', b)], 'x').axes[0]
    assert [p.get_height() for p in ax.patches] == pytest.approx([0.3] * 5 + [0.4] * 5)
