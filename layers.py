"""Show what each stage of Faster R-CNN does to one image.

    python layers.py runs/<run>/model.pt --image-id 50ee1a4fc --out runs/layers
    python layers.py pretrained --image-id 50ee1a4fc
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from wheat.model import build_model  # noqa: E402

BACKBONE = ['layer1', 'layer2', 'layer3', 'layer4']
CUTOFF = 0.5


def load_model(weights):
    if weights == 'pretrained':
        model = build_model(pretrained=True)
    else:
        model = build_model(pretrained=False)
        model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    return model.eval()


@torch.no_grad()
def capture(model, image):
    # hooks to grab the output of each stage
    seen = {}
    hooks = [
        model.transform.register_forward_hook(
            lambda m, i, o: seen.__setitem__('transform', (o[0].tensors[0].clone(), o[0].image_sizes[0]))),
        model.backbone.body.register_forward_hook(
            lambda m, i, o: seen.__setitem__('backbone', {k: v[0].clone() for k, v in o.items()})),
        model.backbone.fpn.register_forward_hook(
            lambda m, i, o: seen.__setitem__('fpn', {k: v[0].clone() for k, v in o.items()})),
        model.rpn.register_forward_hook(
            lambda m, i, o: seen.__setitem__('proposals', o[0][0].clone())),
    ]
    try:
        detections = model([image])[0]
    finally:
        for h in hooks:
            h.remove()
    transformed, (h, w) = seen['transform']
    scale = torch.tensor([image.shape[2] / w, image.shape[1] / h] * 2)
    padded_h = transformed.shape[1]

    def unpad(feature):
        # remove the padding to a multiple of 32
        stride = padded_h / feature.shape[1]
        return feature[:, :int(np.ceil(h / stride)), :int(np.ceil(w / stride))]

    return {
        'transformed': transformed[:, :h, :w],
        'backbone': {k: unpad(v) for k, v in zip(BACKBONE, seen['backbone'].values())},
        'fpn': {k: unpad(v) for k, v in seen['fpn'].items()},
        'proposals': seen['proposals'] * scale,
        'detections': {k: v for k, v in detections.items() if k in ('boxes', 'scores')},
    }


def summarize(feature):
    mean_abs = feature.abs().mean(0)
    top = torch.argsort(feature.mean((1, 2)), descending=True)[:3]
    return mean_abs, top


def overlay(ax, rgb, heat, title):
    heat = heat.float().numpy()
    heat = cv2.resize(heat, rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    span = np.ptp(heat)
    heat = (heat - heat.min()) / span if span > 0 else np.zeros_like(heat)
    ax.imshow(rgb)
    ax.imshow(heat, cmap='inferno', alpha=0.6)
    ax.set_title(title, fontsize=9)
    ax.axis('off')


def boxes_on(ax, rgb, boxes, colour, title, width=1):
    ax.imshow(rgb)
    for x1, y1, x2, y2 in np.asarray(boxes).reshape(-1, 4):
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=colour, linewidth=width))
    ax.set_title(title, fontsize=9)
    ax.axis('off')


def feature_figure(rgb, maps, stage, path, net_height):
    fig, axes = plt.subplots(len(maps), 4, figsize=(13, 3.3 * len(maps)))
    for row, (name, feature) in enumerate(maps.items()):
        c, h, w = feature.shape
        stride = net_height / h
        mean_abs, top = summarize(feature)
        overlay(axes[row, 0], rgb, mean_abs, f'{stage} {name}: {c} ch, {h}x{w} (stride {stride:.0f})\nmean |activation|')
        for col, ch in enumerate(top.tolist(), start=1):
            overlay(axes[row, col], rgb, feature[ch].clamp(min=0), f'channel {ch} (one of the most active)')
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('weights', help="path to a run's model.pt, or 'pretrained'")
    parser.add_argument('--image-id', required=True)
    parser.add_argument('--root', default='data')
    parser.add_argument('--out', type=Path, default=Path('runs/layers'))
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--label', help='what the weights are, for the title (default: the path)')
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    bgr = cv2.imread(f'{args.root}/train/{args.image_id}.jpg', cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f'no image {args.image_id} in {args.root}/train')
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    dataset_image = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)  # same as WheatDataset

    model = load_model(args.weights).to(args.device)
    stages = capture(model, dataset_image.to(args.device))
    stages = {k: ({n: t.cpu() for n, t in v.items()} if isinstance(v, dict) else v.cpu())
              for k, v in stages.items()}

    # 1-2: raw and dataset
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    axes[0].imshow(rgb); axes[0].set_title(f'1 raw jpg {rgb.shape[1]}x{rgb.shape[0]}, values 0..255'); axes[0].axis('off')
    axes[1].imshow(dataset_image.permute(1, 2, 0).numpy())
    axes[1].set_title('2 dataset: RGB / 255, values 0..1\n(no augmentation in this repo)'); axes[1].axis('off')
    axes[2].hist([rgb[..., i].ravel() for i in range(3)], bins=64, color=['r', 'g', 'b'], histtype='step')
    axes[2].set_title('pixel values per colour channel')
    fig.tight_layout(); fig.savefig(out / '1_2_raw_and_dataset.png', dpi=80); plt.close(fig)

    # 3: inside the model, normalised and resized
    t = stages['transformed']
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for i, name in enumerate(['red', 'green', 'blue']):
        im = axes[i].imshow(t[i].numpy(), cmap='coolwarm', vmin=-2.5, vmax=2.5)
        axes[i].set_title(f'3 transform, {name}: (x - ImageNet mean) / std\n{t.shape[2]}x{t.shape[1]}, '
                          f'range {t[i].min():.1f}..{t[i].max():.1f}', fontsize=9)
        axes[i].axis('off')
    fig.colorbar(im, ax=axes, shrink=0.7)
    fig.savefig(out / '3_transform.png', dpi=80); plt.close(fig)

    # 4-5: feature maps
    feature_figure(rgb, stages['backbone'], '4 backbone', out / '4_backbone.png', t.shape[1])
    feature_figure(rgb, stages['fpn'], '5 fpn', out / '5_fpn.png', t.shape[1])

    # 6-7: proposals and final boxes
    det = stages['detections']
    kept = det['boxes'][det['scores'] > CUTOFF]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.8))
    boxes_on(axes[0], rgb, stages['proposals'][:300], 'yellow',
             f"6 rpn: top 300 of {len(stages['proposals'])} candidate boxes")
    boxes_on(axes[1], rgb, kept, 'cyan', f'7 output: {len(kept)} boxes with score > {CUTOFF}', width=2)
    fig.tight_layout(); fig.savefig(out / '6_7_rpn_and_output.png', dpi=80); plt.close(fig)

    # overview
    cols = ['raw', 'transform (green)'] + BACKBONE + ['fpn 0', 'fpn 3', 'rpn', 'output']
    fig, axes = plt.subplots(1, len(cols), figsize=(3 * len(cols), 3.6))
    axes[0].imshow(rgb); axes[0].set_title('raw'); axes[0].axis('off')
    axes[1].imshow(t[1].numpy(), cmap='coolwarm', vmin=-2.5, vmax=2.5); axes[1].set_title('transform (green)'); axes[1].axis('off')
    for ax, name in zip(axes[2:6], BACKBONE):
        f = stages['backbone'][name]
        overlay(ax, rgb, summarize(f)[0], f'{name} {f.shape[1]}x{f.shape[2]}')
    for ax, level in zip(axes[6:8], ['0', '3']):
        f = stages['fpn'][level]
        overlay(ax, rgb, summarize(f)[0], f'fpn {level} {f.shape[1]}x{f.shape[2]}')
    boxes_on(axes[8], rgb, stages['proposals'][:300], 'yellow', 'rpn top 300')
    boxes_on(axes[9], rgb, kept, 'cyan', f'output ({len(kept)})', width=1.5)
    fig.suptitle(f'image {args.image_id}, weights: {args.label or args.weights}', fontsize=11)
    fig.tight_layout(); fig.savefig(out / 'overview.png', dpi=80); plt.close(fig)
    print('wrote', out)


if __name__ == '__main__':
    main()
