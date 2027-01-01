"""Where is bare skin? A readout on DINOv3 (ViT-S/16), trained on 509 points in 28 pictures of this artist.

A colour rule found 62% of the skin points and took 20% of the others for skin: dark, warm-lit and very pale
skin was missed, beige sheets and white clothes were not. This one gave 98% and 5% on pictures it had not seen.
"""
import hashlib
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

REPO, NAME = "timm/vit_small_patch16_dinov3.lvd1689m", "model.safetensors"
REVISION = "3bf4720a82ec2066db88137180ff1f83a675cef0"
SHA = "2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040"
PATCH, HEAD, EXTRA = 16, 64, 5  # HEAD: width of one attention head. EXTRA: one class token and four registers.
SIDES = (512, 1024)  # The picture is read twice, at these areas.
MEAN, STD = (.485, .456, .406), (.229, .224, .225)


def weights(path=None):
    """The file with the DINOv3 weights: the given one, that of MOSS_MODELS, or a download of 86 MB."""
    return fetch(path, "dinov3_vits16.safetensors", REPO, REVISION, SHA)


def fetch(path, local, repo, revision, sha):
    if path is None and os.environ.get("MOSS_MODELS"):
        path = Path(os.environ["MOSS_MODELS"]) / local
        path = path if path.is_file() else None
    if path is None:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo, NAME, revision=revision)
    with open(path, "rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != sha:
            raise ValueError(f"{path} is not {NAME} of {repo}")
    return str(path)


def rotate(x, sin, cos):
    a, b = x[..., EXTRA:, :].chunk(2, -1)
    return torch.cat((x[..., :EXTRA, :], x[..., EXTRA:, :] * cos + torch.cat((-b, a), -1) * sin), -2)


def features(x, w):
    """[rows, columns, width] of a normalised [1, 3, H, W] picture. Same values as timm's DINOv3 models, whose size is read from w."""
    x = F.conv2d(x, w["patch_embed.proj.weight"], w["patch_embed.proj.bias"], stride=PATCH)
    rows, columns = x.shape[2:]
    x = torch.cat((w["cls_token"], w["reg_token"], x.flatten(2).transpose(1, 2)), 1)
    y, z = ((torch.arange(n, device=x.device) + .5) / n * 2 - 1 for n in (rows, columns))
    place = torch.stack(torch.meshgrid(y, z, indexing="ij"), -1).reshape(-1, 2, 1)
    quarter = HEAD // 4
    turn = (2 * torch.pi * place / 100 ** (torch.arange(quarter, device=x.device) / quarter)).flatten(1).repeat(1, 2)
    sin, cos = turn.sin().to(x.dtype), turn.cos().to(x.dtype)
    for k in range(sum(name.endswith(".gamma_1") for name in w)):
        b = f"blocks.{k}."
        norm = lambda n, v: F.layer_norm(v, v.shape[-1:], w[b + n + ".weight"], w[b + n + ".bias"], 1e-5)
        q, key, v = F.linear(norm("norm1", x), w[b + "attn.qkv.weight"]).unflatten(-1, (3, -1, HEAD)).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(rotate(q, sin, cos), rotate(key, sin, cos), v).transpose(1, 2).flatten(2)
        x = x + w[b + "gamma_1"] * F.linear(y, w[b + "attn.proj.weight"], w[b + "attn.proj.bias"])
        y, linear = norm("norm2", x), lambda n, v: F.linear(v, w[b + n + ".weight"], w[b + n + ".bias"])
        y = F.silu(linear("mlp.fc1_g", y)) * linear("mlp.fc1_x", y) if b + "mlp.fc1_g.weight" in w else F.gelu(linear("mlp.fc1", y))
        x = x + w[b + "gamma_2"] * F.linear(y, w[b + "mlp.fc2.weight"], w[b + "mlp.fc2.bias"])
    x = F.layer_norm(x, x.shape[-1:], w["norm.weight"], w["norm.bias"], 1e-5)
    return x[0, EXTRA:].unflatten(0, (rows, columns))


def guided(picture, rough, radius=6, flat=1e-3):
    """The rough map, moved to the edges of the picture (guided filter)."""
    mean = lambda v: cv2.boxFilter(v, -1, (2 * radius + 1, 2 * radius + 1))
    i, p = picture.astype(np.float32) / 255, rough.astype(np.float32)
    mi, mp = mean(i), mean(p)
    both = np.stack([mean(i[..., a] * i[..., b]) - mi[..., a] * mi[..., b] for a in range(3) for b in range(3)], -1)
    a = np.linalg.solve(both.reshape(*p.shape, 3, 3) + flat * np.eye(3, dtype=np.float32),
                        (mean(i * p[..., None]) - mi * mp[..., None])[..., None])[..., 0]
    return (mean(a) * i).sum(-1) + mean(mp - (a * mi).sum(-1))


class Skin:
    def __init__(self, path, device=None):
        from safetensors.torch import load_file
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = {k: v.float() for k, v in load_file(path, device=self.device).items()}
        saved = np.load(Path(__file__).with_name("skin.npy"))
        self.weight, self.bias = torch.from_numpy(saved[:-1].reshape(len(SIDES), -1)).to(self.device), float(saved[-1])

    @torch.no_grad()
    def __call__(self, picture):
        """[H/8, W/8] of numbers for an [H, W, 3] picture of bytes. Above 0 is skin."""
        height, width = picture.shape[:2]
        small = max(1, width // 8), max(1, height // 8)
        x = torch.from_numpy(np.array(picture)).to(self.device).permute(2, 0, 1)[None].float() / 255
        x = (x - x.new_tensor(MEAN)[:, None, None]) / x.new_tensor(STD)[:, None, None]
        rough = 0
        for side, weight in zip(SIDES, self.weight):
            size = [max(PATCH, round(v * side / (height * width) ** .5 / PATCH) * PATCH) for v in (height, width)]
            y = features(F.interpolate(x, size, mode="bilinear", antialias=True), self.net)
            rough = rough + cv2.resize((F.normalize(y, dim=-1) @ weight).cpu().numpy(), small, interpolation=cv2.INTER_CUBIC)
        return guided(cv2.resize(picture, small, interpolation=cv2.INTER_AREA), np.clip(rough + self.bias, -1, 1))
