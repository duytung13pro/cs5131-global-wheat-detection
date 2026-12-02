import torch

from layers import BACKBONE, capture, summarize
from wheat.model import build_model


def small_model():
    torch.manual_seed(0)
    model = build_model(pretrained=False).eval()
    model.transform.min_size, model.transform.max_size = (256,), 256
    return model


def test_captured_maps_line_up_with_the_image_by_their_stride():
    # each map should cover the image at its stride (non-square so a swapped axis fails)
    model = small_model()
    image = torch.rand(3, 320, 256)
    stages = capture(model, image)
    _, h, w = stages['transformed'].shape
    for name, stride in zip(BACKBONE, (4, 8, 16, 32)):
        f = stages['backbone'][name]
        assert f.shape[1:] == (-(-h // stride), -(-w // stride)), name
    assert [f.shape[0] for f in stages['backbone'].values()] == [256, 512, 1024, 2048]
    assert list(stages['fpn']) == ['0', '1', '2', '3', 'pool']
    assert all(f.shape[0] == 256 for f in stages['fpn'].values())


def test_transform_is_imagenet_normalisation_of_the_dataset_image():
    # transform should be (x - mean) / std
    model = small_model()
    image = torch.rand(3, 256, 256)
    t = capture(model, image)['transformed']
    mean = torch.tensor(model.transform.image_mean)[:, None, None]
    std = torch.tensor(model.transform.image_std)[:, None, None]
    assert torch.allclose(t, (image - mean) / std, atol=1e-5)


def test_proposals_are_in_original_image_pixels():
    model = small_model()
    image = torch.rand(3, 512, 512)
    p = capture(model, image)['proposals']
    assert len(p) > 0
    assert p[:, [0, 2]].max() <= 512 + 1e-3 and p[:, [1, 3]].max() <= 512 + 1e-3
    assert p[:, 2:].max() > 256


def test_summarize_picks_the_most_active_channels():
    f = torch.zeros(6, 4, 4)
    f[4] += 3; f[1] += 2; f[5] += 1; f[0] -= 9
    mean_abs, top = summarize(f)
    assert top.tolist() == [4, 1, 5]
    assert mean_abs.shape == (4, 4)
