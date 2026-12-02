import cv2
import numpy as np
import pandas as pd

from wheat.augment import augment, crop_zoom, hflip, vflip
from wheat.dataset import WheatDataset


def painted_image(rng, size=256):
    """Black image with non-overlapping rectangles, each a different solid color."""
    image = np.zeros((size, size, 3), np.float32)
    boxes, colors = [], []
    cell = size // 4
    for gx in range(4):
        for gy in range(4):
            if rng.random() < 0.4:
                continue
            w, h = rng.integers(24, cell - 4, size=2)
            x1 = gx * cell + int(rng.integers(0, cell - w))
            y1 = gy * cell + int(rng.integers(0, cell - h))
            color = rng.uniform(0.3, 1.0, size=3).astype(np.float32)
            image[y1:y1 + h, x1:x1 + w] = color
            boxes.append([x1, y1, x1 + w, y1 + h])
            colors.append(color)
    return image, np.array(boxes, np.float32).reshape(-1, 4), np.array(colors)


def test_boxes_still_sit_on_their_heads():
    # the whole point of moving the boxes with the image: after any flip / crop, every box must
    # still cover exactly one painted rectangle (one solid color, no black inside)
    for seed in range(300):
        rng = np.random.default_rng(seed)
        image, boxes, colors = painted_image(rng)
        out, out_boxes = augment(image, boxes, rng, color=False)
        assert out.shape == image.shape
        for x1, y1, x2, y2 in out_boxes:
            assert 0 <= x1 < x2 <= 256 and 0 <= y1 < y2 <= 256
            inside = out[int(y1) + 3:int(y2) - 3, int(x1) + 3:int(x2) - 3].reshape(-1, 3)
            if len(inside) == 0:
                continue
            assert inside.min() > 0.25, seed
            mean = inside.mean(0)
            assert np.abs(colors - mean).max(1).min() < 0.02, seed
            assert inside.std(0).max() < 0.02, seed


def test_no_head_is_lost_without_a_crop():
    # flips alone must keep every box
    rng = np.random.default_rng(0)
    image, boxes, _ = painted_image(rng)
    for flip in (hflip, vflip):
        _, out = flip(image, boxes)
        assert len(out) == len(boxes)
        _, back = flip(*flip(image, boxes))
        np.testing.assert_allclose(back, boxes)


def test_crop_drops_boxes_that_are_mostly_cut_off():
    image = np.zeros((100, 100, 3), np.float32)
    boxes = np.array([[10, 10, 30, 30],      # inside the crop
                      [45, 10, 65, 30],      # 75% inside
                      [55, 40, 75, 60]],     # 25% inside
                     np.float32)
    _, out = crop_zoom(image, boxes, 0, 0, 60)
    scale = 100 / 60
    np.testing.assert_allclose(out, np.array([[10, 10, 30, 30], [45, 10, 60, 30]]) * scale, rtol=1e-5)


def test_color_jitter_never_moves_boxes():
    for seed in range(50):
        image, boxes, _ = painted_image(np.random.default_rng(seed))
        a, boxes_a = augment(image, boxes, np.random.default_rng(seed), color=True)
        _, boxes_b = augment(image, boxes, np.random.default_rng(seed), color=False)
        np.testing.assert_array_equal(boxes_a, boxes_b)
        assert a.dtype == np.float32 and 0 <= a.min() and a.max() <= 1


def test_dataset_only_augments_when_asked(tmp_path):
    (tmp_path / 'train').mkdir()
    rng = np.random.default_rng(0)
    image, boxes, _ = painted_image(rng)
    cv2.imwrite(str(tmp_path / 'train/a.jpg'), (image[..., ::-1] * 255).astype(np.uint8))
    marking = pd.DataFrame({'image_id': 'a', 'x': boxes[:, 0], 'y': boxes[:, 1],
                            'w': boxes[:, 2] - boxes[:, 0], 'h': boxes[:, 3] - boxes[:, 1]})
    plain = WheatDataset(tmp_path, marking, ['a'])
    first, second = plain[0][0], plain[0][0]
    assert (first == second).all()
    changed = WheatDataset(tmp_path, marking, ['a'], augment=True)
    seen = [changed[0] for _ in range(10)]
    assert any(not (im == first).all() for im, _, _ in seen)
    for im, target, _ in seen:
        assert im.shape == (3, 256, 256)
        assert target['boxes'].shape[1] == 4 and len(target['labels']) == len(target['boxes'])

