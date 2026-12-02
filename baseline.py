"""Classical baseline: color index -> threshold -> morphology -> watershed -> boxes.

Based on the superpixel/color-index baseline pipeline "Rapid Recognition of Field-Grown Wheat
Spikes Based on a Superpixel Segmentation Algorithm Using Digital Images" (Tan et al. 2020).
doi:10.3389/fpls.2020.00259 (without superpixels, without classifier here).

Per image:
1. color index per pixel (ExG, ExG-ExR, normalised green-red, Lab L*, Lab b*), rescaled to 0-255
2. Otsu or adaptive threshold -> binary head mask
3. opening / closing / hole filling to clean the mask
4. distance transform + marker watershed to split touching heads
5. one box per watershed region, filtered by area and aspect ratio;
   score = region extent (region area / box area), so compact blobs rank above thin leaf strips


    python baseline.py --split loso:ethz_1
    python baseline.py --split naive
    python baseline.py --split test                       # frozen test set: run once, at the end
    python baseline.py --split naive --tune-images 0      # skip tuning, use defaults
    python baseline.py --split test --params runs/baseline_naive_.../params.json
"""
import math
from tqdm import tqdm

import argparse
import json
import os
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import partial
from itertools import product
from pathlib import Path
from typing import Any, Literal, TypedDict

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import regionprops
from skimage.segmentation import watershed

from wheat.annotations import load_marking
from wheat.metric import calculate_final_score
from wheat.splits import load_splits

IndexName = Literal["exg", "exgr", "dgr", "lab_l", "lab_b"]
ThresholdName = Literal["otsu", "adaptive"]

INDICES: tuple[IndexName, ...] = ("exg", "exgr", "dgr", "lab_l", "lab_b")
"""Per-pixel color indices that `color_index` can compute, thresholded to find heads.

With `R, G, B` the 8-bit channels and `r, g, b = R / S, G / S, B / S`.

- `exg`: excess green, `2g - r - b` [1]. High on green vegetation.
- `exgr`: excess green minus excess red, `ExG - (1.4r - g)` [2]. Like ExG, with a sharper
  split between vegetation and soil or residue.
- `dgr`: normalised green-red difference, `(G - R) / (G + R)` [3]. Positive for green tissue,
  near zero or negative for yellow or senescent heads.
- `lab_l`: CIELAB lightness L* [4, 5]. Heads are often brighter than the leaves and shadow
  around them.
- `lab_b`: CIELAB b*, the blue-yellow axis [4, 5]. Higher for yellow, ripening heads.

`to_uint8` rescales every index to 0-255 per image (i.e. 1st-99th percentile), so units
*shouldn't* matter. Heads can sit at either end of an index, depending on growth stage.
`Params.invert` selects which end.

References
----------
[1] D. M. Woebbecke, G. E. Meyer, K. Von Bargen, D. A. Mortensen, "Color indices for weed
    identification under various soil, residue, and lighting conditions," Transactions of the
    ASAE 38(1):259-269, 1995. doi:10.13031/2013.27838
    * [2] references this, I didn't actually get access to this paper but it proposes the approach.*
[2] G. E. Meyer, J. Camargo Neto, "Verification of color vegetation indices for automated crop
    imaging applications," Computers and Electronics in Agriculture 63(2):282-293, 2008.
    doi:10.1016/j.compag.2008.03.009
[3] C. J. Tucker, "Red and photographic infrared linear combinations for monitoring
    vegetation," Remote Sensing of Environment 8(2):127-150, 1979.
    doi:10.1016/0034-4257(79)90013-0
[4] ISO/CIE 11664-4:2019, "Colorimetry - Part 4: CIE 1976 L*a*b* colour space."
    https://cdn.standards.iteh.ai/samples/74166/8056d4c35bb24b54a6a7761c51f2575f/ISO-CIE-11664-4-2019.pdf
[5] OpenCV, "Color conversions" (RGB <-> CIE L*a*b*; 8-bit output stores L*·255/100,
    a* + 128, b* + 128). https://docs.opencv.org/4.x/de/d25/imgproc_color_conversions.html
"""


@dataclass(frozen=True)
class Params:
    """Settings for one run of the color-index / watershed pipeline."""

    index: IndexName = "exg"
    """color index to threshold; one of `INDICES`."""

    invert: bool = False
    """If true, heads are the *low* end of the index."""

    threshold: ThresholdName = "otsu"
    """Thresholding method: `"otsu"` (global) or `"adaptive"` (local mean)."""

    adaptive_block: int = 151
    """Odd window size in px for the adaptive threshold."""

    adaptive_offset: int = -5
    """openCV's `C` for the adaptive threshold: a pixel must exceed the local mean by `-C`."""

    blur: int = 5
    """Odd Gaussian kernel size applied to the index image; 0 turns it off."""

    open_radius: int = 3
    """Opening radius in px; removes awns and thin leaf edges."""

    close_radius: int = 2
    """Closing radius in px; joins fragments of one head."""

    min_distance: int = 12
    """Minimum distance in px between watershed seeds, roughly the smallest head radius."""

    min_area: int = 300
    """Smallest region kept, in px."""

    max_area: int = 40000
    """Largest region kept, in px."""

    max_aspect: float = 4.0
    """Largest allowed ratio of the box's long side to its short side."""


class Prediction(TypedDict):
    image_id: str
    gt_boxes: np.ndarray
    """[N, 4] float64, pascal_voc."""
    pred_boxes: np.ndarray
    """[M, 4] float64, pascal_voc."""
    scores: np.ndarray
    """[M] float64, region extent in 0-1."""


# Staged (coordinate-wise) grid search parameters: each stage keeps the best value found so far for
# every parameter it does not search. 20 + 18 + 6 configurations instead of the full product.
TUNING_STAGES: list[dict[str, tuple[Any, ...]]] = [
    {"index": INDICES, "invert": (False, True), "threshold": ("otsu", "adaptive")},
    {"open_radius": (1, 3, 5), "close_radius": (0, 3), "min_distance": (6, 12, 20)},
    {"min_area": (100, 300, 1000), "max_aspect": (3.0, 5.0)},
]
SCORE_THRESHOLDS: tuple[float, ...] = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7)


def color_index(rgb: np.ndarray, name: IndexName) -> np.ndarray:
    """Float index image from a uint8 RGB image. Larger = more head-like unless inverted."""
    x = rgb.astype(np.float32)
    R, G, B = x[..., 0], x[..., 1], x[..., 2]
    if name in ("exg", "exgr"):
        # chromatic coordinates (Woebbecke et al. 1995) make the index brightness-invariant
        s = R + G + B + 1e-6
        r, g, b = R / s, G / s, B / s
        exg = 2 * g - r - b
        return exg if name == "exg" else exg - (1.4 * r - g)  # ExG - ExR (Meyer & Neto 2008)
    if name == "dgr":
        return (G - R) / (G + R + 1e-6)  # normalised green-red difference
    if name in ("lab_l", "lab_b"):
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        return lab[..., 0] if name == "lab_l" else lab[..., 2]
    raise ValueError(f"unknown index {name!r}")


def to_uint8(index: np.ndarray, invert: bool) -> np.ndarray:
    lo, hi = np.percentile(index, (1, 99))
    out = np.clip((index - lo) / max(hi - lo, 1e-6), 0, 1)
    if invert:
        out = 1 - out
    return (out * 255).astype(np.uint8)


def head_mask(rgb: np.ndarray, p: Params, steps: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """Binary head mask. If `steps` is given, each intermediate image is stored in it."""
    img = to_uint8(color_index(rgb, p.index), p.invert)
    if steps is not None:
        steps["index"] = img
    if p.blur:
        img = cv2.GaussianBlur(img, (p.blur, p.blur), 0)
    if steps is not None:
        steps["blurred"] = img
    if p.threshold == "otsu":
        _, mask = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif p.threshold == "adaptive":
        mask = cv2.adaptiveThreshold(
            img,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            p.adaptive_block,
            p.adaptive_offset,
        )
    else:
        raise ValueError(f"unknown threshold {p.threshold!r}")
    if steps is not None:
        steps["threshold"] = mask

    for op, radius in (
        (cv2.MORPH_OPEN, p.open_radius),
        (cv2.MORPH_CLOSE, p.close_radius),
    ):
        if radius:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
            mask = cv2.morphologyEx(mask, op, kernel)
    if steps is not None:
        steps["morphology"] = mask

    filled = ndi.binary_fill_holes(mask > 0)
    if steps is not None:
        steps["filled"] = filled
    return filled


def split_heads(
    mask: np.ndarray, min_distance: int, steps: dict[str, np.ndarray] | None = None
) -> np.ndarray:
    """Marker-controlled watershed on the distance transform: one label per head.

    If `steps` is given, the distance transform, seed points and labels are stored in it.
    """
    if not mask.any():
        labels = np.zeros(mask.shape, np.int32)
        if steps is not None:
            steps["distance"] = np.zeros(mask.shape, np.float64)
            steps["seeds"] = np.zeros((0, 2), np.int64)
            steps["watershed"] = labels
        return labels
    dist = ndi.distance_transform_edt(mask)
    components, _ = ndi.label(mask)
    peaks = peak_local_max(dist, min_distance=min_distance, labels=components, exclude_border=False)
    markers = np.zeros(mask.shape, np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    labels = watershed(-dist, markers, mask=mask)
    if steps is not None:
        steps["distance"] = dist
        steps["seeds"] = peaks
        steps["watershed"] = labels
    return labels


def regions_to_boxes(labels: np.ndarray, p: Params) -> tuple[np.ndarray, np.ndarray]:
    boxes: list[tuple[int, int, int, int]] = []
    scores: list[float] = []
    for region in regionprops(labels):
        if not p.min_area <= region.area <= p.max_area:
            continue
        r0, c0, r1, c1 = region.bbox
        h, w = r1 - r0, c1 - c0
        if max(h, w) / max(min(h, w), 1) > p.max_aspect:
            continue
        boxes.append((c0, r0, c1, r1))  # pascal_voc, same convention as dataset.py (x + w)
        scores.append(region.extent)
    return np.asarray(boxes, np.float64).reshape(-1, 4), np.asarray(scores, np.float64)


def detect(rgb: np.ndarray, p: Params) -> tuple[np.ndarray, np.ndarray]:
    """uint8 RGB image -> (boxes [N, 4] pascal_voc, scores [N])."""
    return regions_to_boxes(split_heads(head_mask(rgb, p), p.min_distance), p)


def load_rgb(root: str | Path, image_id: str) -> np.ndarray:
    image = cv2.imread(f"{root}/train/{image_id}.jpg", cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"{root}/train/{image_id}.jpg")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _detect_one(image_id: str, root: str | Path, p: Params) -> tuple[str, np.ndarray, np.ndarray]:
    boxes, scores = detect(load_rgb(root, image_id), p)
    return image_id, boxes, scores


def predict(
    root: str | Path,
    image_ids: Sequence[str],
    gt: Mapping[str, np.ndarray],
    p: Params,
    workers: int,
) -> list[Prediction]:
    """Predictions in the format calculate_final_score expects."""
    job = partial(_detect_one, root=root, p=p)
    if workers > 1:
        # I hate python concurrency. This was such a waste of time.
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(job, image_ids, chunksize=8))
    else:
        results = [job(i) for i in image_ids]
    return [{"image_id": i, "gt_boxes": gt[i], "pred_boxes": b, "scores": s} for i, b, s in results]


def gt_boxes_by_image(marking: pd.DataFrame) -> dict[str, np.ndarray]:
    xyxy = marking[["x", "y", "w", "h"]].to_numpy(np.float64).copy()
    xyxy[:, 2] += xyxy[:, 0]
    xyxy[:, 3] += xyxy[:, 1]
    return {
        str(image_id): xyxy[idx] for image_id, idx in marking.groupby("image_id").indices.items()
    }


def resolve_split(splits: Mapping[str, Any], name: str) -> tuple[list[str], list[str]]:
    if name == "naive":
        return splits["naive"]["train"], splits["naive"]["val"]
    if name == "test":
        train = sorted(set(splits["naive"]["train"]) | set(splits["naive"]["val"]))
        return train, splits["test"]
    if name.startswith("loso:"):
        fold = splits["loso"][name.split(":", 1)[1]]
        return fold["train"], fold["val"]
    raise ValueError(f"unknown split {name!r}")


def count_mae(predictions: Sequence[Prediction], score_threshold: float) -> float:
    errors = [
        abs(int((p["scores"] > score_threshold).sum()) - len(p["gt_boxes"])) for p in predictions
    ]
    return float(np.mean(errors))


def tune(
    root: str | Path,
    image_ids: Sequence[str],
    gt: Mapping[str, np.ndarray],
    workers: int,
    log: list[dict[str, Any]],
) -> tuple[Params, float]:
    best = Params()
    best_score = -1.0
    total = sum(math.prod(len(v) for v in stage.values()) for stage in TUNING_STAGES)
    with tqdm(total=total, unit="config") as bar:
        for i, stage in enumerate(TUNING_STAGES, 1):
            bar.set_description(f"tuning stage {i}/{len(TUNING_STAGES)}")
            names = list(stage)
            for values in product(*stage.values()):
                p = replace(best, **dict(zip(names, values)))
                score = calculate_final_score(predict(root, image_ids, gt, p, workers), 0.0)
                log.append({"params": asdict(p), "tune_map_0.5:0.75": score})
                if score > best_score:
                    best, best_score = p, score
                bar.set_postfix(best=f"{best_score:.3f}", last=f"{score:.3f}")
                bar.update()

    predictions = predict(root, image_ids, gt, best, workers)
    score_threshold = max(SCORE_THRESHOLDS, key=lambda t: calculate_final_score(predictions, t))
    return best, score_threshold


def draw(rgb: np.ndarray, gt: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    out = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for color, bs in (
        ((0, 255, 0), gt),  # gt green
        ((0, 0, 255), boxes),  # predictions red
    ):
        for x0, y0, x1, y1 in bs.astype(int):
            cv2.rectangle(out, (x0, y0), (x1, y1), color, 2)
    return out


def _panel(image: np.ndarray, title: str, size: int) -> np.ndarray:
    """Resize a BGR image to `size` x `size` and write `title` in the top-left corner."""
    out = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(out, (0, 0), (tw + 10, th + 12), (0, 0, 0), -1)
    cv2.putText(out, title, (5, th + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return out


def gray(a: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_GRAY2BGR)


def draw_steps(
    rgb: np.ndarray,
    steps: dict[str, np.ndarray],
    p: Params,
    gt: np.ndarray,
    boxes: np.ndarray,
    size: int = 512,
) -> np.ndarray:
    """3 x 3 grid of the pipeline's intermediate images for one image (BGR)."""

    dist = steps["distance"]
    dist_img = cv2.applyColorMap(
        (255 * dist / max(float(dist.max()), 1e-6)).astype(np.uint8), cv2.COLORMAP_VIRIDIS
    )
    for row, col in steps["seeds"]:
        cv2.circle(dist_img, (int(col), int(row)), 4, (0, 0, 255), -1)

    labels = steps["watershed"]
    palette = np.random.default_rng(0).integers(60, 256, (int(labels.max()) + 1, 3), dtype=np.uint8)
    palette[0] = 0

    panels = [
        (cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), "1 input"),
        (gray(steps["index"]), f"2 index: {p.index}{' (inverted)' if p.invert else ''}"),
        (gray(steps["blurred"]), f"3 blur {p.blur}" if p.blur else "3 blur off"),
        (gray(steps["threshold"]), f"4 threshold: {p.threshold}"),
        (gray(steps["morphology"]), f"5 open {p.open_radius} / close {p.close_radius}"),
        (gray(steps["filled"] * 255), "6 holes filled"),
        (dist_img, f"7 distance + {len(steps['seeds'])} seeds"),
        (palette[labels], f"8 watershed: {int(labels.max())} regions"),
        (draw(rgb, gt, boxes), f"9 boxes: {len(boxes)} pred (red) / {len(gt)} gt (green)"),
    ]
    tiles = [_panel(image, title, size) for image, title in panels]
    return np.vstack([np.hstack(tiles[i : i + 3]) for i in range(0, 9, 3)])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data")
    parser.add_argument("--splits", default="splits/splits.json")
    parser.add_argument("--split", required=True, help="naive | test | loso:<source>")
    tuning = parser.add_mutually_exclusive_group()
    tuning.add_argument(
        "--tune-images",
        type=int,
        default=100,
        help="training images used to pick parameters; 0 = skip tuning and use defaults",
    )
    tuning.add_argument(
        "--params", default=None, help="params.json from an earlier run; skips tuning"
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=None,
        help="override the tuned score threshold (scores are region extent, 0-1)",
    )
    parser.add_argument("--max-val-images", type=int, default=None)
    viz = parser.add_mutually_exclusive_group()
    viz.add_argument(
        "--save-viz",
        type=int,
        default=0,
        metavar="N",
        help="write overlays for the first N val images",
    )
    viz.add_argument(
        "--save-viz-all",
        dest="save_viz",
        action="store_const",
        const=None,
        default=0,
        help="write overlays for every val image",
    )
    parser.add_argument(
        "--save-steps",
        type=int,
        default=0,
        metavar="N",
        help="write a grid of every pipeline stage for the first N val images",
    )
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--seed", type=int, default=5131)
    parser.add_argument("--out", default="runs")
    args = parser.parse_args()

    marking = load_marking(args.root)
    gt = gt_boxes_by_image(marking)
    train_ids, val_ids = resolve_split(load_splits(args.splits), args.split)
    # `load_marking` drops oversized boxes i.e. an image left with none cannot be scored.
    train_ids = [i for i in train_ids if i in gt]
    val_ids = [i for i in val_ids if i in gt]
    if args.max_val_images:
        val_ids = val_ids[: args.max_val_images]

    start = time.time()
    tuning_log: list[dict[str, Any]] = []
    tune_ids: list[str] = []
    p: Params
    score_threshold: float
    if args.params:
        p = Params(**json.loads(Path(args.params).read_text(encoding="utf-8"))["params"])
        score_threshold = json.loads(Path(args.params).read_text(encoding="utf-8"))[
            "score_threshold"
        ]
    elif args.tune_images:
        rng = np.random.default_rng(args.seed)
        tune_ids = list(rng.permutation(train_ids)[: args.tune_images])
        p, score_threshold = tune(args.root, tune_ids, gt, args.workers, tuning_log)
    else:
        p, score_threshold = Params(), 0.0
    if args.score_threshold is not None:
        score_threshold = args.score_threshold
    tune_seconds = time.time() - start

    start = time.time()
    predictions = predict(args.root, val_ids, gt, p, args.workers)
    infer_seconds = time.time() - start

    row = {
        "val_map_0.5:0.75": calculate_final_score(predictions, score_threshold),
        "val_ap_0.5": calculate_final_score(predictions, score_threshold, thresholds=(0.5,)),
        "val_ap_0.75": calculate_final_score(predictions, score_threshold, thresholds=(0.75,)),
        "val_count_mae": count_mae(predictions, score_threshold),
    }
    print(json.dumps(row))

    run_dir = (
        Path(args.out) / f"baseline_{args.split.replace(':', '_')}_{time.strftime('%Y%m%d-%H%M%S')}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "params.json").write_text(
        json.dumps({"params": asdict(p), "score_threshold": score_threshold}, indent=4)
    )
    (run_dir / "metrics.json").write_text(
        json.dumps(
            {
                "args": vars(args),
                "params": asdict(p),
                "score_threshold": score_threshold,
                "n_tune": len(tune_ids),
                "n_val": len(val_ids),
                "tune_seconds": tune_seconds,
                "seconds_per_val_image": infer_seconds / max(len(val_ids), 1),
                "history": [row],
                "tuning": tuning_log,
            },
            indent=4,
        )
    )
    with (run_dir / "predictions.csv").open("w", encoding="utf-8") as f:
        f.write("image_id,x_min,y_min,x_max,y_max,score\n")
        for pred in predictions:
            for (x0, y0, x1, y1), s in zip(pred["pred_boxes"], pred["scores"]):
                f.write(f"{pred['image_id']},{x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f},{s:.4f}\n")
    # Use this weird slice hack based on if '-all' was passed (is None), if so, save visualizations
    # for all.
    if args.save_viz or args.save_viz is None:
        viz_dir = run_dir / "viz"
        viz_dir.mkdir(exist_ok=True)
        for pred in predictions[: args.save_viz]:
            keep = pred["scores"] > score_threshold
            cv2.imwrite(
                str(viz_dir / f"{pred['image_id']}.jpg"),
                draw(
                    load_rgb(args.root, pred["image_id"]),
                    pred["gt_boxes"],
                    pred["pred_boxes"][keep],
                ),
            )
    if args.save_steps:
        steps_dir = run_dir / "steps"
        steps_dir.mkdir(exist_ok=True)
        for pred in predictions[: args.save_steps]:
            rgb = load_rgb(args.root, pred["image_id"])
            steps: dict[str, np.ndarray] = {}
            split_heads(head_mask(rgb, p, steps), p.min_distance, steps)
            keep = pred["scores"] > score_threshold
            cv2.imwrite(
                str(steps_dir / f"{pred['image_id']}.jpg"),
                draw_steps(rgb, steps, p, pred["gt_boxes"], pred["pred_boxes"][keep]),
            )
    print("wrote", run_dir)


if __name__ == "__main__":
    main()
