"""Did the LoRA learn faint lines such as veins? One forward pass per answer, no sampling.

Each trained picture gets a twin without the faint lines inside the marked boxes. Both receive the
same noise, and the model predicts the clean picture from each. The report compares the base model
with the LoRA, as shares of the real line strength (1 = as strong as in the picture):

  kept    lines that come from the noisy picture. It shows whether the model recognises them.
  added   lines drawn into the twin, which has none. It shows whether the model expects them.
  drawn   kept + added: lines in the prediction for the real picture.

"added" only counts lines at the places of the trained picture. One vein drawn 4 pixels aside counted 0.77,
8 pixels aside 0.33, 16 pixels aside -0.16, and another vein 60 pixels away 0.00 (real skin, FLUX.2 VAE).
Veins that the LoRA draws elsewhere are judged on generated pictures, with --count.
"""
import argparse
import json
import math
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
    """The latent caches of a picture as {(width, height) of the training size: (file, key)}, and its caption cache."""
    picture = Path(picture)
    sizes = {}
    for path in sorted(picture.parent.glob("*.npz")):
        if re.fullmatch(re.escape(picture.stem) + r"_\d+x\d+_moss\w*", path.stem):
            with np.load(path) as f:
                sizes.update({(8 * f[k].shape[-1], 8 * f[k].shape[-2]): (path, k)
                              for k in f if k.startswith("latents_") and "flipped" not in k})
    text = picture.with_name(picture.stem + "_moss_te.npz")
    if not sizes or not text.is_file():
        raise ValueError(f"No training caches beside {picture}. Use pictures of the training folder")
    return sizes, text


def fit(original, resolution, step=16):
    """(training size, size before the centre cut) as sd-scripts chooses them with bucket_no_upscale.

    Same arithmetic as BucketManager.select_bucket: a picture within the area is not resized at all.
    """
    width, height = original
    resized = (width, height)
    if width * height > resolution * resolution:
        ratio = width / height
        w = math.sqrt(resolution * resolution * ratio)
        h = resolution * resolution / w
        down = lambda v: int(v + .5) - int(v + .5) % step
        by_width, by_height = down(w), down(h)
        if abs(by_width / down(by_width / ratio) - ratio) < abs(down(by_height * ratio) / by_height - ratio):
            resized = (by_width, int(by_width / ratio + .5))
        else:
            resized = (int(by_height * ratio + .5), by_height)
    return tuple(v - v % step for v in resized), resized


def trained(original, cached, resolutions):
    """The largest training size of this picture that has a cache, with its size before the cut."""
    for resolution in sorted(resolutions, reverse=True):
        size, resized = fit(original, resolution)
        if size in cached:
            return size, resized
    raise ValueError(f"caches {sorted(cached)} fit none of --sizes {sorted(resolutions)} for a {original[0]}x{original[1]} picture")


def same_as_cache(latent, file, key, most=.5):
    """Largest gap between our latent and the trainer's, in units of the cache's spread. Raises above most.

    Rounding (TF32 on the GPU, fp32 on the CPU) gave up to 0.08 in an emulation. A picture shifted by one row
    gave about 6, another background about 8.
    """
    with np.load(file) as f:
        saved = f[key].astype(np.float32)
    ours = latent.detach().float().cpu().numpy().reshape(latent.shape[-3:])
    if saved.shape != ours.shape:
        raise ValueError(f"{file}: cache is {saved.shape}, this picture gives {ours.shape}")
    gap = float(np.abs(saved - ours).max() / max(float(saved.std()), 1e-6))
    if not gap <= most:
        raise ValueError(f"{file}: the picture as loaded here is not what was trained (gap {gap:.3f} of the spread). "
                         "Check --background and --sizes, or whether the cache is from another setting")
    return gap


def caption(path):
    with np.load(path) as f:
        end = "_0" if "prompt_embeds_0" in f else ""
        bits, mask = f["prompt_embeds" + end], f["attn_mask" + end]
    if bits.dtype != np.uint16:
        raise ValueError(f"Expected BF16 bits in {path}")
    return torch.from_numpy(bits[:int(mask.sum())]).view(torch.bfloat16)[None]


def place(boxes, original, size, resized):
    """Boxes of the original in the resized, centre-cropped training picture."""
    scale = [r / o for r, o in zip(resized, original)]
    shift = [(r - s) // 2 for r, s in zip(resized, size)]
    out = []
    for box in boxes:
        l, t, r, b = (int(round(v * scale[i % 2] - shift[i % 2])) for i, v in enumerate(box))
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
    # Relative to the depth: a fixed number of levels would drop every vein below about 2 levels.
    tint = np.bincount(label.ravel(), (fine[..., 0] - fine[..., 2]).ravel(), count)
    cool = tint < -.12 * np.bincount(label.ravel(), depth.ravel(), count)
    long[0] = False
    core = (long & cool)[label]
    # Take out the whole line: compare with the skin beside it. The wide blur contains the line itself,
    # which left about 40% of each line in the twin.
    beside = 1 - cv2.dilate(core.astype(np.float32), np.ones((7, 7)))
    weight = np.maximum(cv2.GaussianBlur(beside, (0, 0), 4), 1e-3)
    ground = np.stack([cv2.GaussianBlur(x[..., c] * beside, (0, 0), 4) for c in range(3)], -1) / weight[..., None]
    near = np.stack([cv2.GaussianBlur(x[..., c], (0, 0), .5) for c in range(3)], -1)
    soft = cv2.GaussianBlur(cv2.dilate(core.astype(np.float32), np.ones((3, 3))), (0, 0), 1)
    # Beside a highlight the skin around is brighter than the skin under the line: take at most 2.5 times
    # what the wide blur shows.
    whole = np.maximum(np.minimum(near - ground, 0), 2.5 * np.minimum(fine, 0) - .5)
    return whole * soft[..., None], core, depth


def twin(picture, boxes, faintest=0.7):
    """(picture without the faint lines, how strong they are)."""
    difference, core, depth = lines(picture, boxes, faintest)
    if core.sum() < 60:
        raise ValueError("No faint lines found in the boxes. Move them, or leave this picture out")
    clean = np.clip(np.rint(picture - difference), 0, 255).astype(np.uint8)
    area = sum((r - l) * (b - t) for l, t, r, b in boxes)
    return clean, dict(pixels=int(core.sum()), strength=round(float(np.median(depth[core])), 1),
                       share=round(float(core.sum()) / area, 4))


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
def measure(model, real, bare, text, sigmas, draws, seed, plain=()):
    """[sigma][draw][kept, added, drawn] for one picture. real and bare are normalized latents.

    plain: latents of the twin made smoother. A model that only smooths skin scored 0.12-0.25 as "added"
    on a real picture, and one that reproduces 10% less of the twin scored 0.02-0.04. Neither draws a line,
    so the twin itself and its smoother versions are left out of the ruler.
    """
    line = (real - bare).double()
    # Compare tokens with more and less of the line. Otherwise a wrong skin tone would count as lines.
    energy = line.square().sum(1, keepdim=True)
    near = energy > .02 * energy.max()
    level = lambda x: (x - (x * near).sum((2, 3), keepdim=True) / near.sum()) * near
    ruler, others = level(line), []
    for other in (bare.double(), *((other - bare).double() for other in plain)):
        other = level(other)
        for seen in others:
            other = other - (other * seen).sum() * seen
        if other.norm() > 1e-9:
            others.append(other / other.norm())
    for other in others:
        ruler = ruler - (ruler * other).sum() * other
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


def summary(base, lora):
    """Per sigma and part: both means and the LoRA's gain with a 95% interval over pictures.

    A t interval: resampling 8 pictures gave intervals that missed a true zero in 11% of runs instead of 5%.
    """
    a, b = (torch.tensor(x, dtype=torch.float64).mean(2) for x in (base, lora))  # [picture][sigma][part]
    count, z = len(a), 1.959964
    v = max(count - 1, 1)  # Student's 97.5% point, by its series in 1 / v.
    t = (z + (z ** 3 + z) / (4 * v) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * v ** 2)
         + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * v ** 3))
    half = t * (b - a).std(0) / count ** .5 if count > 1 else torch.full(a.shape[1:], float("inf"), dtype=torch.float64)
    low, high = (b - a).mean(0) - half, (b - a).mean(0) + half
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
        text += ["", "노이즈 0.55~0.85에서 LoRA가 학습 그림의 그 자리에는 순정보다 선을 더 그리지 않습니다."]
    else:
        text += ["", "노이즈 0.55~0.85에서 뚜렷하지 않습니다. 그림을 늘리거나 --draws를 올려 다시 보세요."]
    if count < 8:
        text.append(f"그림이 {count}장뿐이라 구간이 넓습니다. 8장 이상을 권합니다.")
    text.append("학습한 그림으로 재므로 새 그림에서도 같다는 뜻은 아닙니다. 생성한 그림과 함께 판단하세요.")
    text.append("`스스로 그린 선`은 학습 그림과 같은 자리의 선만 셉니다(8픽셀 옆이면 0.3, 다른 자리의 핏줄은 0). "
                "다른 자리에 그리는 핏줄은 생성한 그림에 --count를 써서 학습 그림과 비교하세요.")
    return "\n".join(text)


def load_picture(path, size, resized):
    """The picture as the trainer gives it to the VAE: resized to resized, then cut to size around the centre."""
    from library import caching
    info = SimpleNamespace(absolute_path=str(path), image=None, bucket_reso=size, resized_size=resized, resize_interpolation=None)
    image = caching.load_images_and_masks_for_caching([info], False, False)[0][0]
    return ((image.permute(1, 2, 0).numpy() + 1) * 127.5).round().astype(np.uint8)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--boxes", type=Path, required=True, help='JSON: {"/train/A/x.png": [[left, top, right, bottom], ...]} in pixels of the original')
    p.add_argument("--lora", type=Path, help="LoRA to test")
    p.add_argument("--out", type=Path, required=True, help="New folder for the previews and the result")
    p.add_argument("--preview", action="store_true",
                   help="Only write the previews. Needs no GPU. With --models it also compares each picture with its training cache, on the CPU")
    p.add_argument("--count", action="store_true",
                   help="Only count the faint lines in the boxes, also in generated pictures. Needs no caches and no GPU")
    p.add_argument("--sizes", default="2560,3072", help="Resolutions of --schedule (default 2560,3072)")
    p.add_argument("--faintest", type=float, default=0.7,
                   help="Weakest line to take, in levels of red after a light blur (default 0.7). Lower it only to look at previews: at 0.5 skin texture is counted too")
    p.add_argument("--models", type=Path, default=os.getenv("MOSS_MODELS"), help="Default: $MOSS_MODELS")
    p.add_argument("--background", default="white", help="As in training (default white)")
    p.add_argument("--draws", type=int, default=2, help="Noise samples per picture and noise level")
    p.add_argument("--seed", type=int, default=1234)
    a = p.parse_args(argv)
    if a.draws < 1 or a.out.exists():
        p.error("--draws must be positive and --out must be a new folder")
    if not (a.preview or a.count) and (not a.models or not a.lora or not a.lora.is_file()):
        p.error("Give --lora and --models, or --preview, or --count")
    try:
        sizes = [int(x) for x in a.sizes.split(",")]
    except ValueError:
        p.error("--sizes expects numbers such as 2560,3072")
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
            with Image.open(name) as image:
                original = image.size
            try:
                if a.count:  # Generated pictures have no caches. They are at most as large as the training size.
                    (size, resized), text, cache = fit(original, max(sizes)), None, None
                else:
                    cached, text = caches(name)
                    size, resized = trained(original, cached, sizes)
                    cache = cached[size]
                real = load_picture(name, size, resized)
                boxes = place(boxes, original, size, resized)
                bare, found = twin(real, boxes, a.faintest)
            except ValueError as exc:
                if not a.count or "No faint lines" not in str(exc):
                    raise SystemExit(f"{name}: {exc}") from None
                bare, found = real, dict(pixels=0, strength=0.0, share=0.0)
            preview(real, bare, boxes, a.out / f"{i:02d}.png")
            print(f"{i:02d}.png {Path(name).name} {size[0]}x{size[1]} 선 {found['pixels']}픽셀, 세기 {found['strength']}/255, "
                  f"상자 넓이의 {100 * found['share']:.2f}%", flush=True)
            pictures.append((name, real, bare, text, found, cache))
    if a.count:
        (a.out / "count.json").write_text(json.dumps(
            [dict(path=str(p[0]), **p[4]) for p in pictures], indent=1, ensure_ascii=False))
        print("생성한 그림과 학습 그림의 '상자 넓이의 %'와 세기를 비교하세요. 선이 어느 자리에 있든 셉니다.")
        return
    if a.preview:
        print("오른쪽 칸에 핏줄만 보이는지 확인하세요. 머리카락이나 옷 선이 보이면 상자를 고치세요.")
        if not a.models:
            return
    elif not torch.cuda.is_available():
        raise SystemExit("Needs a CUDA GPU with about 24 GiB free")
    from library import flux2_vae, moss_image_utils
    from paired_eval import add_lora
    from safetensors.torch import load_file
    device = torch.device("cpu" if a.preview else "cuda")
    vae = flux2_vae.load_flux2_vae(str(a.models / "vae/flux2-vae.safetensors"), torch.float32, device).eval()

    def encode(picture, cache=None):
        x = torch.from_numpy(picture).to(device).permute(2, 0, 1)[None].float() / 127.5 - 1
        latent = tiled.tiled(vae.encode, x)
        if cache is not None:  # The trainer's own latent of this picture must come out again.
            print(f"{cache[0].name}: 캐시와의 차이 {same_as_cache(latent, *cache):.4f}", flush=True)
        return vae.patchify_and_normalize(latent).float()

    if a.preview:  # With --models: is each picture, as loaded here, the one in the training cache? On the CPU.
        try:
            for _, real, _, _, _, cache in pictures:
                encode(real, cache)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        return
    smooth = lambda picture, radius: np.stack([cv2.GaussianBlur(picture[..., c], (0, 0), radius) for c in range(3)], -1)
    try:
        data = [(encode(real, cache), encode(bare), caption(text).to(device), [encode(smooth(bare, r)) for r in (1.5, 3)])
                for _, real, bare, text, _, cache in pictures]
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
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
                results[name].append(measure(model, *one[:3], SIGMAS, a.draws, a.seed + i, one[3]))
            print(f"{name} {i + 1}/{len(data)}", flush=True)
    rows = summary(results["base"], results["lora"])
    text = report(rows, SIGMAS, len(data))
    (a.out / "result.json").write_text(json.dumps(dict(
        lora=str(a.lora), sigmas=SIGMAS, draws=a.draws, seed=a.seed, summary=rows, values=results,
        pictures=[dict(path=str(p[0]), **p[4]) for p in pictures]), indent=1, ensure_ascii=False))
    (a.out / "result.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
