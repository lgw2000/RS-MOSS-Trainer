"""Score LoRA files or full checkpoints on the same images, noise and sigmas.

Every candidate runs the plain BF16 forward, whatever mode trained it, so the
result shows what a lossy mode did to the weights and not its own forward error.
Differences are paired and the interval resamples images.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import torch.nn.functional as F


def draws(shape, item, count, seed):
    """One sigma per quantile bin of the training distribution, sigmoid(N(0, 1))."""
    for k in range(count):
        # The CPU generator gives every device and candidate the same input.
        rng = torch.Generator().manual_seed((seed * 1_000_003 + item) * 1009 + k)
        u = (k + torch.rand((1,), generator=rng, dtype=torch.float64)) / count
        sigma = torch.special.ndtri(u.clamp(1e-6, 1 - 1e-6)).sigmoid().float()
        yield torch.randn(shape, generator=rng), sigma


def add_lora(model, state):
    """Attach a kohya-format LoRA with forward hooks. Returns the hook handles."""
    modules = {"lora_unet_" + n.replace(".", "_"): m for n, m in model.named_modules()
               if isinstance(m, torch.nn.Linear)}
    names = {k.rsplit(".lora_down.", 1)[0] for k in state if ".lora_down." in k}
    if not names or names - modules.keys():
        raise ValueError(f"Not a MOSS Linear LoRA: {sorted(names - modules.keys())[:3] or 'no LoRA keys'}")
    known = {f"{n}.{k}" for n in names for k in ("lora_down.weight", "lora_up.weight", "alpha")}
    if state.keys() - known:
        raise ValueError(f"Unsupported LoRA tensors: {sorted(state.keys() - known)[:3]}")
    handles = []
    for name in sorted(names):
        weight = modules[name].weight
        down, up = (state[f"{name}.lora_{k}.weight"].to(weight.device, weight.dtype) for k in ("down", "up"))
        scale = float(state.get(name + ".alpha", len(down))) / len(down)

        def hook(module, args, out, down=down, up=up, scale=scale):
            return out + F.linear(F.linear(args[0], down), up) * scale

        handles.append(modules[name].register_forward_hook(hook))
    return handles


@torch.no_grad()
def score(model, data, bn, count, seed, device):
    """data yields (latent, context, mask). Returns losses as [image][draw]."""
    from library.flux2_vae import normalize_latents, patchify_latents
    rows = []
    for item, (z, ctx, mask) in enumerate(data):
        x = normalize_latents(patchify_latents(z.to(device)), *bn)
        ctx, mask = ctx.to(device), mask.to(device)
        losses = []
        for noise, sigma in draws(x.shape, item, count, seed):
            noise, sigma = noise.to(x), sigma.to(device)
            scale = sigma.view(-1, 1, 1, 1)
            pred = model((1 - scale) * x + scale * noise, sigma * 1000, ctx, mask)
            losses.append(F.mse_loss(pred.float(), noise - x))
        rows.append(torch.stack(losses).tolist())
    return rows


def compare(reference, candidate, resamples=20_000, seed=0):
    """Mean paired loss difference with a 95% bootstrap interval over images."""
    a, b = (torch.tensor(x, dtype=torch.float64) for x in (reference, candidate))
    if a.shape != b.shape or a.ndim != 2 or not (a.isfinite().all() and b.isfinite().all()):
        raise ValueError("Expected equal, finite [image][draw] losses")
    d = (b - a).mean(1)
    rng = torch.Generator().manual_seed(seed)
    means = torch.stack([d[torch.randint(len(d), (len(d),), generator=rng)].mean() for _ in range(resamples)])
    low, high = means.quantile(torch.tensor([.025, .975], dtype=torch.float64)).tolist()
    return {"reference": a.mean().item(), "candidate": b.mean().item(), "difference": d.mean().item(),
            "percent": 100 * d.mean().item() / a.mean().item(), "low": low, "high": high,
            "images": len(d), "worse": int((d > 0).sum()), "better": int((d < 0).sum()),
            "clear": low > 0 or high < 0}


def by_level(reference, candidate, resamples=5_000, seed=0):
    """The same comparison within each noise level: draw k uses sigma quantile bin k.

    It shows where two runs differ, e.g. only at high noise (layout) or low noise (detail).
    """
    count = len(reference[0])
    edges = torch.special.ndtri(torch.linspace(0, 1, count + 1, dtype=torch.float64).clamp(1e-6, 1 - 1e-6)).sigmoid()
    rows = []
    for k in range(count):
        one = compare([[r[k]] for r in reference], [[c[k]] for c in candidate], resamples, seed)
        rows.append({"sigma": [round(edges[k].item(), 3), round(edges[k + 1].item(), 3)],
                     **{key: one[key] for key in ("percent", "difference", "low", "high", "clear")}})
    return rows


def main():
    import train
    from safetensors import safe_open
    from safetensors.torch import load_file
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sd-scripts", type=Path, default=train.SD)
    p.add_argument("--dit", type=Path, required=True, help="BF16 MOSS Image Base")
    p.add_argument("--vae", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True, help="sd-scripts caches, ideally of images not trained on")
    p.add_argument("--lora", action="append", default=[], metavar="NAME=FILE")
    p.add_argument("--model", action="append", default=[], metavar="NAME=FILE", help="Full DiT checkpoint")
    p.add_argument("--reference", help="Compare against this name (default: the first candidate)")
    p.add_argument("--draws", type=int, default=8, help="Noise levels per image")
    p.add_argument("--images", type=int, help="Use the first N cached images")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--output", type=Path, required=True, help="New CSV file")
    args = p.parse_args()
    candidates = []
    for kind in ("lora", "model"):
        for item in getattr(args, kind):
            name, _, path = item.partition("=")
            if not name or not Path(path).is_file():
                p.error(f"Expected NAME=FILE, got {item}")
            candidates.append((name, kind, Path(path)))
    names = [c[0] for c in candidates]
    if len(set(names)) != len(names) or len(names) < 2 or "base" in names:
        p.error("Give at least two candidates with different names other than base")
    if args.reference and args.reference not in names:
        p.error("--reference must name a candidate")
    if args.draws < 1 or (args.images is not None and args.images < 1) or args.output.exists():
        p.error("Use positive counts and a new output file")
    if not torch.cuda.is_available():
        p.error("Needs a CUDA GPU with room for the 9.5 GiB BF16 DiT")
    sys.path.insert(0, str(args.sd_scripts.resolve()))
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda")
    pairs = train.examples(args.cache)[:args.images]
    with safe_open(args.vae, framework="pt") as f:
        bn = [f.get_tensor("bn.running_" + k).float().to(device) for k in ("mean", "var")]
    results, model, loaded = {}, None, None
    for name, kind, path in [("base", "lora", None), *candidates]:
        source = path if kind == "model" else args.dit
        if source != loaded:
            model = None  # free the previous weights first
            model, loaded = train.load_model(source, device).eval(), source
        handles = add_lora(model, load_file(path)) if kind == "lora" and path else []
        results[name] = score(model, map(train.load_example, pairs), bn, args.draws, args.seed, device)
        for handle in handles:
            handle.remove()
        print(f"scored {name}", flush=True)
    with args.output.open("x", newline="") as f:
        out = csv.writer(f)
        out.writerow(["image", "draw", *results])
        for i, pair in enumerate(pairs):
            for k in range(args.draws):
                out.writerow([pair[1].name, k, *(results[n][i][k] for n in results)])
    reference = args.reference or names[0]
    if len(pairs) < 10:
        print(f"Only {len(pairs)} images. The interval is too optimistic below about 10.")
    for name in results:
        if name != reference:
            print(json.dumps({"name": name, "against": reference, **compare(results[reference], results[name]),
                              "levels": by_level(results[reference], results[name])}))


if __name__ == "__main__":
    main()
