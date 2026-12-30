"""Did the LoRA learn faint lines such as veins? One forward pass per answer, no sampling.

Each trained picture gets a twin without the faint lines inside the marked boxes. Both receive the
same noise, and the model predicts the clean picture from each. The report compares the base model
with the LoRA, as shares of the real line strength (1 = as strong as in the picture):

  kept    lines that come from the noisy picture. It shows whether the model recognises them.
  added   lines drawn into the twin, which has none. It shows whether the model expects them.
  drawn   kept + added: lines in the prediction for the real picture.
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import cv2
import numpy as np
import torch

from bootstrap import RUNTIME

SIGMAS = (0.5, 0.6, 0.7, 0.8, 0.9)  # The decision range measured for faint veins is about 0.55-0.85.
PARTS = ("kept", "added", "drawn")


def read_boxes(path):
    """{picture: [[left, top, right, bottom], ...]} in pixels of the original."""
    table = json.loads(Path(path).read_text())
    if not isinstance(table, dict) or not table:
        raise ValueError("Expected {picture: [[left, top, right, bottom], ...]}")
    for name, boxes in table.items():
        if not Path(name).is_file():
            raise ValueError(f"No such picture: {name}")
        if not boxes or any(len(b) != 4 or not (0 <= b[0] < b[2] and 0 <= b[1] < b[3]) for b in boxes):
            raise ValueError(f"Expected [left, top, right, bottom] boxes for {name}")
    return table


def caches(picture):
    """The largest latent cache of a picture, as (width, height) of the training size, and its caption cache."""
    picture = Path(picture)
    sizes = []
    for path in picture.parent.glob("*.npz"):
        if re.fullmatch(re.escape(picture.stem) + r"_\d+x\d+_moss\w*", path.stem):
            with np.load(path) as f:
                sizes += [(8 * f[k].shape[-1], 8 * f[k].shape[-2]) for k in f if k.startswith("latents_") and "flipped" not in k]
    text = picture.with_name(picture.stem + "_moss_te.npz")
    if not sizes or not text.is_file():
        raise ValueError(f"No training caches beside {picture}. Use pictures of the training folder")
    return max(sizes, key=lambda s: s[0] * s[1]), text


def caption(path):
    with np.load(path) as f:
        end = "_0" if "prompt_embeds_0" in f else ""
        bits, mask = f["prompt_embeds" + end], f["attn_mask" + end]
    if bits.dtype != np.uint16:
        raise ValueError(f"Expected BF16 bits in {path}")
    return torch.from_numpy(bits[:int(mask.sum())]).view(torch.bfloat16)[None]


def place(boxes, original, size):
    """Boxes of the original in the resized, centre-cropped training picture."""
    scale = max(size[0] / original[0], size[1] / original[1])
    shift = [(o * scale - s) / 2 for o, s in zip(original, size)]
    out = []
    for box in boxes:
        l, t, r, b = (int(round(v * scale - shift[i % 2])) for i, v in enumerate(box))
        l, t, r, b = max(l, 0), max(t, 0), min(r, size[0]), min(b, size[1])
        if r - l < 32 or b - t < 32:
            raise ValueError(f"Box {box} is smaller than 32 pixels at the training size, or outside it")
        out.append((l, t, r, b))
    return out


def lines(picture, boxes, faintest=0.7, strongest=16.0, shortest=20):
    """The faint cool lines inside the boxes, as the colour difference they make. Strong lines are drawing, not veins."""
    x = picture.astype(np.float32)
    grey = cv2.GaussianBlur(x[..., 0], (0, 0), 1.2)  # Veins under skin take away red first.
    # A dark line is a valley: brighter on both sides, and level along itself.
    xx, yy = (cv2.Sobel(grey, cv2.CV_32F, *d, ksize=5) / 16 for d in ((2, 0), (0, 2)))
    xy = cv2.Sobel(grey, cv2.CV_32F, 1, 1, ksize=5) / 16
    middle, spread = (xx + yy) / 2, np.sqrt(((xx - yy) / 2) ** 2 + xy ** 2)
    valley = (middle + spread > 0) & (middle + spread > 2 * np.abs(middle - spread))
    wide = np.stack([cv2.GaussianBlur(x[..., c], (0, 0), 6) for c in range(3)], -1)
    fine = np.stack([cv2.GaussianBlur(x[..., c], (0, 0), .8) for c in range(3)], -1) - wide
    depth = -fine[..., 0]
    # Outlines and hair spread through the blur, so keep away from them.
    edge = cv2.dilate((np.abs(fine).max(-1) > strongest).astype(np.uint8), np.ones((25, 25), np.uint8))
    inside = np.zeros(depth.shape, bool)
    for l, t, r, b in boxes:
        inside[t:b, l:r] = True
    found = (valley & (depth > faintest) & inside & (edge == 0)).astype(np.uint8)
    count, label, stats, _ = cv2.connectedComponentsWithStats(found, connectivity=8)
    long = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) >= shortest
    # The texture around highlights is warm instead: it takes away blue first.
    size = np.maximum(np.bincount(label.ravel(), minlength=count), 1)
    cool = np.bincount(label.ravel(), (fine[..., 0] - fine[..., 2]).ravel(), count) / size < -.3
    long[0] = False
    core = (long & cool)[label]
    soft = cv2.GaussianBlur(cv2.dilate(core.astype(np.float32), np.ones((3, 3))), (0, 0), 1)
    return np.minimum(fine, 0) * soft[..., None], core, depth


def twin(picture, boxes):
    """(picture without the faint lines, how strong they are)."""
    difference, core, depth = lines(picture, boxes)
    if core.sum() < 60:
        raise ValueError("No faint lines found in the boxes. Move them, or leave this picture out")
    clean = np.clip(np.rint(picture - difference), 0, 255).astype(np.uint8)
    return clean, dict(pixels=int(core.sum()), strength=round(float(np.median(depth[core])), 1))


def preview(picture, clean, boxes, path, side=700):
    """Each box: picture, twin, and what was removed (8 times stronger)."""
    rows = []
    for l, t, r, b in boxes:
        a, c = (p[t:b, l:r].astype(np.float32) for p in (picture, clean))
        row = np.clip(np.concatenate([a, c, 128 + 8 * (a - c)], 1), 0, 255).astype(np.uint8)
        rows.append(cv2.resize(row, None, fx=min(1, side / (r - l)), fy=min(1, side / (r - l)), interpolation=cv2.INTER_AREA))
    width = max(r.shape[1] for r in rows)
    sheet = np.concatenate([np.pad(r, ((0, 8), (0, width - r.shape[1]), (0, 0))) for r in rows])
    if not cv2.imwrite(str(path), sheet[..., ::-1]):
        raise OSError(f"Cannot write {path}")


@torch.no_grad()
def measure(model, real, bare, text, sigmas, draws, seed):
    """[sigma][draw][kept, added, drawn] for one picture. real and bare are normalized latents."""
    line = (real - bare).double()
    # Compare tokens with more and less of the line. Otherwise a wrong skin tone would count as lines.
    energy = line.square().sum(1, keepdim=True)
    near = energy > .02 * energy.max()
    ruler = (line - (line * near).sum((2, 3), keepdim=True) / near.sum()) * near
    share = lambda x: ((x.double() * ruler).sum() / (line * ruler).sum()).item()
    out = []
    for i, sigma in enumerate(sigmas):
        row = []
        for k in range(draws):
            # The CPU generator gives the base and the LoRA the same noise.
            noise = torch.randn(real.shape, generator=torch.Generator().manual_seed(seed * 1_000_003 + 1009 * i + k)).to(real)
            clean = []
            for x in (real, bare):
                noisy = (1 - sigma) * x + sigma * noise
                clean.append(noisy - sigma * model(noisy, torch.tensor([sigma * 1000.], device=x.device), text, None).float())
            kept, added = share(clean[0] - clean[1]), share(clean[1] - bare)
            row.append([kept, added, kept + added])
        out.append(row)
    return out


def summary(base, lora, resamples=20_000):
    """Per sigma and part: both means and the LoRA's gain with a 95% interval over pictures."""
    a, b = (torch.tensor(x, dtype=torch.float64).mean(2) for x in (base, lora))  # [picture][sigma][part]
    rng = torch.Generator().manual_seed(0)
    pick = torch.randint(len(a), (resamples, len(a)), generator=rng)
    low, high = (b - a)[pick].mean(1).quantile(torch.tensor([.025, .975], dtype=torch.float64), 0)
    return [{part: dict(base=a[:, s, p].mean().item(), lora=b[:, s, p].mean().item(), gain=(b - a)[:, s, p].mean().item(),
                        low=low[s, p].item(), high=high[s, p].item()) for p, part in enumerate(PARTS)} for s in range(a.shape[1])]


def report(rows, sigmas, count):
    text = ["", f"그림 {count}장. 1.00이면 원본 선과 같은 세기입니다.", "",
            "| 노이즈 | 그린 선: 순정 → LoRA | 늘어난 양 (95% 구간) | 알아본 선 | 스스로 그린 선 |", "|---|---|---|---|---|"]
    for sigma, r in zip(sigmas, rows, strict=True):
        d, k, a = r["drawn"], r["kept"], r["added"]
        text.append(f"| {sigma:g} | {d['base']:.2f} → {d['lora']:.2f} | {d['gain']:+.2f} ({d['low']:+.2f} ~ {d['high']:+.2f}) "
                    f"| {k['base']:.2f} → {k['lora']:.2f} | {a['base']:.2f} → {a['lora']:.2f} |")
    middle = [r["drawn"] for s, r in zip(sigmas, rows, strict=True) if .55 <= s <= .85]
    if middle and all(r["low"] > .03 for r in middle):  # Less than 3% of the line cannot be seen.
        text += ["", "노이즈 0.55~0.85에서 LoRA가 순정보다 선을 분명히 더 그립니다."]
    elif middle and all(r["high"] <= .03 for r in middle):
        text += ["", "노이즈 0.55~0.85에서 LoRA가 순정보다 선을 더 그리지 않습니다."]
    else:
        text += ["", "노이즈 0.55~0.85에서 뚜렷하지 않습니다. 그림을 늘리거나 --draws를 올려 다시 보세요."]
    if count < 8:
        text.append(f"그림이 {count}장뿐이라 구간이 실제보다 좁게 나옵니다. 8장 이상을 권합니다.")
    text.append("학습한 그림으로 재므로 새 그림에서도 같다는 뜻은 아닙니다. 생성한 그림과 함께 판단하세요.")
    return "\n".join(text)


def load_picture(path, size):
    from library import caching
    from PIL import Image
    with Image.open(path) as image:
        original = image.size
    scale = max(size[0] / original[0], size[1] / original[1])
    resized = tuple(max(s, int(o * scale + .5)) for s, o in zip(size, original))
    info = SimpleNamespace(absolute_path=str(path), image=None, bucket_reso=size, resized_size=resized, resize_interpolation=None)
    image = caching.load_images_and_masks_for_caching([info], False, False)[0][0]
    return ((image.permute(1, 2, 0).numpy() + 1) * 127.5).round().astype(np.uint8), original


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--boxes", type=Path, required=True, help='JSON: {"/train/A/x.png": [[left, top, right, bottom], ...]} in pixels of the original')
    p.add_argument("--lora", type=Path, help="LoRA to test")
    p.add_argument("--out", type=Path, required=True, help="New folder for the previews and the result")
    p.add_argument("--preview", action="store_true", help="Only write the previews. Needs no GPU")
    p.add_argument("--models", type=Path, default=os.getenv("MOSS_MODELS"), help="Default: $MOSS_MODELS")
    p.add_argument("--background", default="white", help="As in training (default white)")
    p.add_argument("--draws", type=int, default=2, help="Noise samples per picture and noise level")
    p.add_argument("--seed", type=int, default=1234)
    a = p.parse_args(argv)
    if a.draws < 1 or a.out.exists():
        p.error("--draws must be positive and --out must be a new folder")
    if not a.preview and (not a.models or not a.lora or not a.lora.is_file()):
        p.error("Give --lora and --models, or --preview")
    try:
        table = read_boxes(a.boxes)
    except (OSError, ValueError) as exc:
        p.error(f"--boxes: {exc}")
    for folder in (RUNTIME / "stock", Path(__file__).resolve().parents[2] / "finetune"):
        sys.path.insert(0, str(folder.resolve()))
    from contextlib import ExitStack
    from PIL import Image
    from rs_moss import background, tiled
    import library.caching  # noqa: F401  background replaces load_image where it is already imported
    Image.MAX_IMAGE_PIXELS = None
    a.out.mkdir(parents=True)
    pictures = []
    with ExitStack() as stack:
        background.install(stack, a.background)
        for i, (name, boxes) in enumerate(table.items()):
            size, text = caches(name)
            real, original = load_picture(name, size)
            boxes = place(boxes, original, size)
            try:
                bare, found = twin(real, boxes)
            except ValueError as exc:
                raise SystemExit(f"{name}: {exc}") from None
            preview(real, bare, boxes, a.out / f"{i:02d}.png")
            print(f"{i:02d}.png {Path(name).name} {size[0]}x{size[1]} 선 {found['pixels']}픽셀, 세기 {found['strength']}/255", flush=True)
            pictures.append((name, real, bare, text, found))
    if a.preview:
        print("오른쪽 칸에 핏줄만 보이는지 확인하세요. 머리카락이나 옷 선이 보이면 상자를 고치세요.")
        return
    if not torch.cuda.is_available():
        raise SystemExit("Needs a CUDA GPU with about 24 GiB free")
    from library import flux2_vae, moss_image_utils
    from paired_eval import add_lora
    from safetensors.torch import load_file
    device = torch.device("cuda")
    vae = flux2_vae.load_flux2_vae(str(a.models / "vae/flux2-vae.safetensors"), torch.float32, device).eval()

    def encode(picture):
        x = torch.from_numpy(picture).to(device).permute(2, 0, 1)[None].float() / 127.5 - 1
        return vae.patchify_and_normalize(tiled.tiled(vae.encode, x)).float()

    data = [(encode(real), encode(bare), caption(text).to(device)) for _, real, bare, text, _ in pictures]
    del vae
    torch.cuda.empty_cache()
    model = moss_image_utils.load_moss_image_model(
        device, str(a.models / "diffusion_models/moss_image_base_bf16.safetensors"), "torch", False, device, torch.bfloat16).eval()
    results = {}
    for name in ("base", "lora"):
        if name == "lora":
            add_lora(model, load_file(a.lora))
        results[name] = []
        for i, one in enumerate(data):
            with torch.autocast("cuda", torch.bfloat16):
                results[name].append(measure(model, *one, SIGMAS, a.draws, a.seed + i))
            print(f"{name} {i + 1}/{len(data)}", flush=True)
    rows = summary(results["base"], results["lora"])
    text = report(rows, SIGMAS, len(data))
    (a.out / "result.json").write_text(json.dumps(dict(
        lora=str(a.lora), sigmas=SIGMAS, draws=a.draws, seed=a.seed, summary=rows, values=results,
        pictures=[dict(path=str(n), **f) for n, _, _, _, f in pictures]), indent=1, ensure_ascii=False))
    (a.out / "result.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
