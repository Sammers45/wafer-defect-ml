"""Networks, losses, batch construction on the GPU, and Grad-CAM."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from wafer import config as C

N_CLASSES = len(C.CLASSES)


class SmallCNN(nn.Module):
    """Four conv blocks on a 64x64 single-channel map, 0.58M parameters."""

    input_size = C.SMALL_SIZE

    def __init__(self, width=32, dropout=0.3):
        super().__init__()
        layers, c_in = [], 1
        for c_out in (width, width * 2, width * 4, width * 4):
            layers += [
                nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            c_in = c_out
        self.features = nn.Sequential(*layers[:-1])  # keep 8x8 maps for Grad-CAM
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(c_in * 2, N_CLASSES)

    def forward(self, x):
        z = self.features(x)
        z = torch.cat([z.mean((2, 3)), z.amax((2, 3))], 1)
        return self.head(self.drop(z))

    @property
    def cam_layer(self):
        return self.features


class ResNet18(nn.Module):
    """ImageNet ResNet-18; the wafer channel is copied to all three input channels."""

    input_size = C.LARGE_SIZE

    def __init__(self, pretrained=True):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        self.net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.net.fc = nn.Linear(self.net.fc.in_features, N_CLASSES)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x.expand(-1, 3, -1, -1) - self.mean) / self.std)

    @property
    def cam_layer(self):
        return self.net.layer4


def build_model(name, pretrained=True):
    return SmallCNN() if name == "small_cnn" else ResNet18(pretrained)


def focal_loss(logits, y, gamma=2.0):
    logp = F.log_softmax(logits, 1).gather(1, y[:, None])[:, 0]
    return (-((1 - logp.exp()) ** gamma) * logp).mean()


class WaferBatches:
    """Holds native-size maps on the device and builds resized batches by indexing.

    Uses the same pixel-centre nearest-neighbour rule as `data.resize_nearest`.
    """

    def __init__(self, flat, offset, h, w, device):
        self.flat = torch.as_tensor(np.array(flat, np.uint8), device=device)
        self.offset, self.h, self.w = (
            torch.as_tensor(np.array(v, np.int64), device=device) for v in (offset, h, w)
        )
        self.device = device

    def __len__(self):
        return len(self.offset)

    def batch(self, idx, size, augment=False):
        idx = torch.as_tensor(idx, device=self.device)
        n = len(idx)
        grid = torch.arange(size, device=self.device)
        r, c = (g.expand(n, size, size) for g in torch.meshgrid(grid, grid, indexing="ij"))
        if augment:  # one of the 8 rotations/flips of a square, per wafer
            f = torch.rand(3, n, 1, 1, device=self.device) < 0.5
            r = torch.where(f[0], size - 1 - r, r)
            c = torch.where(f[1], size - 1 - c, c)
            r, c = torch.where(f[2], c, r), torch.where(f[2], r, c)
        h, w = self.h[idx].view(-1, 1, 1), self.w[idx].view(-1, 1, 1)
        src_r = ((2 * r + 1) * h) // (2 * size)
        src_c = ((2 * c + 1) * w) // (2 * size)
        maps = self.flat[self.offset[idx].view(-1, 1, 1) + src_r * w + src_c]
        return maps[:, None].float() / 2


def to_input(m, size):
    from wafer.data import resize_nearest

    return torch.from_numpy(resize_nearest(m, size).astype(np.float32) / 2)[None, None]


def predict_proba(model, batches, idx, batch_size=128):
    model.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(idx), batch_size):
            x = batches.batch(idx[i : i + batch_size], model.input_size)
            out.append(model(x).softmax(1).cpu())
    return torch.cat(out).numpy()


def grad_cam(model, x, class_id=None):
    """Heat map in [0, 1] at input resolution for one input of shape (1, 1, S, S)."""
    model.eval()
    kept = {}
    hook = model.cam_layer.register_forward_hook(lambda m, i, o: kept.update(a=o))
    try:
        with torch.enable_grad():
            logits = model(x.clone().requires_grad_(True))
            k = int(logits.argmax()) if class_id is None else class_id
            grad = torch.autograd.grad(logits[0, k], kept["a"])[0]
    finally:
        hook.remove()
    cam = F.relu((grad.mean((2, 3), keepdim=True) * kept["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return (cam / cam.max().clamp_min(1e-8)).detach().cpu().numpy()
