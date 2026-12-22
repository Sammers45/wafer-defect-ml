import numpy as np
import pytest
import torch

from wafer import data, models


@pytest.fixture
def batches(edge_ring, center_blob):
    maps = [edge_ring, center_blob[:, 1:-1]]
    flat = np.concatenate([m.ravel() for m in maps])
    return maps, models.WaferBatches(flat, [0, 400], [20, 20], [20, 18], "cpu")


def test_gpu_batches_match_numpy_resize(batches):
    maps, b = batches
    for size in (64, 224):
        got = b.batch([0, 1], size)
        for g, m in zip(got, maps, strict=True):
            np.testing.assert_array_equal(g[0].numpy() * 2, data.resize_nearest(m, size))


def test_augmentation_is_one_of_eight_symmetries(batches):
    maps, b = batches
    base = data.resize_nearest(maps[1], 64)
    allowed = {np.rot90(x, k).tobytes() for x in (base, base[:, ::-1]) for k in range(4)}
    out = b.batch([1] * 40, 64, augment=True)[:, 0].numpy() * 2
    seen = {o.astype(np.uint8).tobytes() for o in out}
    assert seen <= allowed and len(seen) > 1


def test_focal_loss_is_cross_entropy_at_gamma_zero():
    logits, y = torch.randn(16, 9), torch.randint(0, 9, (16,))
    ce = torch.nn.functional.cross_entropy(logits, y)
    assert torch.isclose(models.focal_loss(logits, y, 0.0), ce)
    assert models.focal_loss(logits, y, 2.0) < ce


@pytest.mark.parametrize("name", ["small_cnn", "resnet18"])
def test_forward_and_grad_cam_shapes(name, edge_ring):
    model = models.build_model(name, pretrained=False).eval()
    x = models.to_input(edge_ring, model.input_size)
    assert model(x).shape == (1, 9)
    cam = models.grad_cam(model, x)
    assert cam.shape == (model.input_size,) * 2
    assert 0 <= cam.min() and cam.max() <= 1
