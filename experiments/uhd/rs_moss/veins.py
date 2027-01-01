"""Where are faint veins under the skin? Learned from the areas the user marked in 35 pictures of this artist.

Two things are put together for every cell of 1/64 of the picture. A small network follows thin lines that are
only 1 to 4 levels darker than the skin; it was trained on lines drawn into these pictures. DINOv3 (ViT-H+/16)
looks at the whole picture and knows a chest from a cheek, which the lines alone do not tell.
"""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .skin import MEAN, STD, features, fetch

REPO = "timm/vit_huge_plus_patch16_dinov3.lvd1689m"
REVISION = "dd0addc09788111fa893d24799a44744ba022eee"
SHA = "0d54131c846c91a78ec7641482f32e45b27cb4895f83653c038f305f18c7e61c"
CELLS, SIDE = 64, 1024  # DINOv3 sees the picture at 1024x1024, which gives 64x64 cells.
LEVELS, AROUND = (0, -2, -4), (1, 3, 7)


def weights(path=None):
    """The file with the large DINOv3: the given one, that of MOSS_MODELS, or a download of 3.4 GB."""
    return fetch(path, "dinov3_vith16plus.safetensors", REPO, REVISION, SHA)


def blurred(x, on, sigma):
    """x blurred with only the pixels that are on."""
    return cv2.GaussianBlur(x * on, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(on, (0, 0), sigma), 1e-3)


def open_skin(picture, marked):
    """The skin without its rim, outlines and highlights. The picture is float, at half its training size."""
    light, on = picture.mean(-1), marked.astype(np.float32)
    edge = np.abs(cv2.GaussianBlur(picture, (0, 0), .7) - cv2.GaussianBlur(picture, (0, 0), 3)).max(-1) > 11
    shine = cv2.GaussianBlur(light, (0, 0), 1) - blurred(light, on, 12) > 7
    near = cv2.dilate(((edge | shine) & marked).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return (cv2.erode(marked.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (near == 0)


def lines(x, w):
    """[H, W]: above 0 where a thin line runs. x is [1, 3, H, W] with sides that divide by 4."""
    def conv(name, v, wide=1):
        v = F.conv2d(v, w[name + ".0.weight"], padding=wide, dilation=wide)
        return F.relu(F.batch_norm(v, w[name + ".1.running_mean"], w[name + ".1.running_var"], w[name + ".1.weight"], w[name + ".1.bias"]))

    larger = lambda v: F.interpolate(v, scale_factor=2, mode="bilinear")
    a = conv("a.1", conv("a.0", x))
    b = conv("b.1", conv("b.0", F.max_pool2d(a, 2)))
    c = conv("c.2", conv("c.1", conv("c.0", F.max_pool2d(b, 2)), 2), 4)
    d = conv("d", torch.cat((b, larger(c)), 1))
    return F.conv2d(conv("e.0", torch.cat((a, larger(d)), 1)), w["e.1.weight"], w["e.1.bias"])[0, 0]


def square(x):
    """Filled up with zeros on the right and below."""
    side = max(x.shape[:2])
    return np.pad(x, [(0, side - x.shape[0]), (0, side - x.shape[1])] + [(0, 0)] * (x.ndim - 2))


def cells(x):
    return cv2.resize(square(x.astype(np.float32)), (CELLS, CELLS), interpolation=cv2.INTER_AREA)


class Veins:
    def __init__(self, path, device=None):
        from safetensors import safe_open
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        with safe_open(path, "pt") as file:
            self.net = {k: file.get_tensor(k).to(self.device, torch.bfloat16) for k in file.keys()}
        saved = np.load(Path(__file__).with_name("veins.npz"))
        self.readout = {k: saved[k].astype(np.float32) for k in ("mean", "scale", "weight", "bias")}
        nets = sorted({k.split("/")[0] for k in saved.files if "/" in k})
        self.lines = [{k.split("/")[1]: torch.from_numpy(saved[k].astype(np.float32)).to(self.device) for k in saved.files if k.startswith(n + "/")}
                      for n in nets]

    @torch.no_grad()
    def describe(self, picture, half, marked, use=None):
        """([cells, numbers] for the readout, the open skin at half size)."""
        half = half.astype(np.float32)
        on = open_skin(half, marked)
        fine = np.clip(half - cv2.GaussianBlur(half, (0, 0), 8), -12, 12) / 3
        height, width = on.shape
        x = torch.from_numpy(fine.transpose(2, 0, 1)[None]).to(self.device)
        x = F.pad(x, (0, -width % 4, 0, -height % 4))
        nets = self.lines if use is None else [self.lines[k] for k in use]
        found = (sum(lines(x, w) for w in nets) / len(nets))[:height, :width].cpu().numpy()
        share, out = cells(on), []
        for level in LEVELS:
            much = cells(on / (1 + np.exp(-np.clip(found - level, -20, 20))))
            out += [np.log(cv2.blur(much, (k, k)) / np.maximum(cv2.blur(share, (k, k)), .05) + .003) for k in AROUND]
        whole = cv2.copyMakeBorder(picture, 0, max(0, picture.shape[1] - picture.shape[0]), 0, max(0, picture.shape[0] - picture.shape[1]),
                                   cv2.BORDER_CONSTANT, value=(255, 255, 255))
        whole = cv2.resize(whole, (SIDE, SIDE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        whole = (whole - np.float32(MEAN)) / np.float32(STD)
        seen = features(torch.from_numpy(whole.transpose(2, 0, 1)[None]).to(self.device, torch.bfloat16), self.net)
        return np.concatenate((seen.float().cpu().numpy().reshape(CELLS ** 2, -1), np.stack(out + [share], -1).reshape(CELLS ** 2, -1)), 1), on

    def __call__(self, picture, half, marked):
        """Where veins are, at half size. picture: [H, W, 3] bytes, half: the same at half size, marked: its skin."""
        x, on = self.describe(picture, half, marked)
        r = self.readout
        score = (((x - r["mean"]) / r["scale"]) @ r["weight"] + r["bias"]).reshape(CELLS, CELLS).astype(np.float32)
        side = max(on.shape)
        found = (cv2.resize(score, (side, side), interpolation=cv2.INTER_CUBIC)[:on.shape[0], :on.shape[1]] > 0) & on
        count, label, box, _ = cv2.connectedComponentsWithStats(found.astype(np.uint8), connectivity=8)
        keep = box[:, cv2.CC_STAT_AREA] >= (side / 51) ** 2
        keep[0] = False
        return keep[label]
