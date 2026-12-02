import numpy as np

from draw_examples import pick_examples


def test_picks_are_the_extremes_and_the_middle():
    # best = top, worst = bottom, median in the middle
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = int(rng.integers(1, 40))
        scores = {f'img{k}': float(rng.random()) for k in range(n)}
        picks = pick_examples(scores)
        assert scores[picks['best']] == max(scores.values())
        assert scores[picks['worst']] == min(scores.values())
        above = sum(v > scores[picks['median']] for v in scores.values())
        assert above <= n // 2


def test_ties_break_by_id_so_the_picks_are_repeatable():
    assert pick_examples({'b': 0.5, 'a': 0.5, 'c': 0.5}) == {'best': 'a', 'median': 'b', 'worst': 'c'}


def test_ground_truth_drawing_marks_exactly_the_label_outlines():
    # only label boxes and the banner should be drawn
    from draw_examples import COLOR_LABEL, draw_ground_truth
    image = np.zeros((200, 200, 3), np.uint8)
    boxes = [[50, 60, 120, 150], [130, 100, 190, 190]]
    drawn = draw_ground_truth(image, boxes, thickness=1)
    ys, xs = np.nonzero((drawn == COLOR_LABEL).all(axis=2))
    on_edge = np.zeros(len(xs), bool)
    for x1, y1, x2, y2 in boxes:
        inside = (xs >= x1) & (xs <= x2) & (ys >= y1) & (ys <= y2)
        on_edge |= inside & ((xs == x1) | (xs == x2) | (ys == y1) | (ys == y2))
    assert on_edge.all() and len(xs) > 0
    assert (image == 0).all()


def test_legend_shows_every_colour_drawn_on_the_pictures():
    # every colour drawn has to be in the legend
    from draw_examples import COLOR_LABEL, legend_strip
    from evaluate import COLOR_FN, COLOR_FP, COLOR_GT, COLOR_TP
    for width in (1024, 1536, 2060):
        model = legend_strip(width)
        labels = legend_strip(width, ground_truth=True)
        assert model.shape[1] == labels.shape[1] == width
        for colour in (COLOR_TP, COLOR_FP, COLOR_FN, COLOR_GT):
            assert (model == colour).all(axis=2).any(), colour
        assert (labels == COLOR_LABEL).all(axis=2).any()
    assert legend_strip(1024, ground_truth=True, height=90).shape[0] == 90
