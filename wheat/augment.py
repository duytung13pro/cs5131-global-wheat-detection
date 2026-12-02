"""Training-only augmentation: flips, random zoom-in crop and color jitter.

image is H x W x 3 float32 in 0..1, boxes is N x 4 (x1, y1, x2, y2) in pixels.
"""
import cv2
import numpy as np

MIN_ZOOM = 0.6          # crop side as a fraction of the image (0.6 = up to 1.67x zoom)
KEEP_FRACTION = 0.5     # drop a box if less than this much of it is left after the crop
MIN_SIDE = 2.0


def hflip(image, boxes):
    w = image.shape[1]
    boxes = boxes.copy()
    boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
    return image[:, ::-1].copy(), boxes


def vflip(image, boxes):
    h = image.shape[0]
    boxes = boxes.copy()
    boxes[:, [1, 3]] = h - boxes[:, [3, 1]]
    return image[::-1].copy(), boxes


def crop_zoom(image, boxes, x0, y0, side):
    """Crop a side x side square at (x0, y0) and resize it back to the original size."""
    h, w = image.shape[:2]
    crop = image[y0:y0 + side, x0:x0 + side]
    out = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
    if len(boxes) == 0:
        return out, boxes.reshape(0, 4)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    moved = boxes - np.array([x0, y0, x0, y0], dtype=boxes.dtype)
    moved = np.clip(moved, 0, side)
    left = (moved[:, 2] - moved[:, 0]) * (moved[:, 3] - moved[:, 1])
    moved = moved * np.array([w / side, h / side, w / side, h / side])
    keep = ((left >= KEEP_FRACTION * area)
            & (moved[:, 2] - moved[:, 0] >= MIN_SIDE) & (moved[:, 3] - moved[:, 1] >= MIN_SIDE))
    return out, moved[keep].astype(boxes.dtype)


def color_jitter(image, rng, brightness=0.2, contrast=0.2, saturation=0.3, hue=0.03):
    image = image * rng.uniform(1 - brightness, 1 + brightness)
    mean = image.mean()
    image = (image - mean) * rng.uniform(1 - contrast, 1 + contrast) + mean
    gray = image @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    s = rng.uniform(1 - saturation, 1 + saturation)
    image = gray[..., None] + (image - gray[..., None]) * s
    image = np.clip(image, 0, 1).astype(np.float32)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)      # float input: hue in 0..360
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-hue, hue) * 360) % 360
    return np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB), 0, 1).astype(np.float32)


def augment(image, boxes, rng, color=True):
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if rng.random() < 0.5:
        image, boxes = hflip(image, boxes)
    if rng.random() < 0.5:
        image, boxes = vflip(image, boxes)
    if rng.random() < 0.5:
        h, w = image.shape[:2]
        side = int(min(h, w) * rng.uniform(MIN_ZOOM, 1.0))
        x0 = int(rng.integers(0, w - side + 1))
        y0 = int(rng.integers(0, h - side + 1))
        image, boxes = crop_zoom(image, boxes, x0, y0, side)
    if color:
        image = color_jitter(image, rng)
    return image, boxes
