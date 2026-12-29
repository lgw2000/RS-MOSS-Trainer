"""Train a MOSS-Image Base LoRA with the reference or RS profile."""

import argparse
import json
from contextlib import ExitStack
from itertools import count
import os
from pathlib import Path
import random
import sys
import tomllib
from unittest.mock import patch
from bootstrap import COMMIT, RUNTIME


def positive(value):
    x = int(value)
    if x < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return x


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("stock", "boost"), default="boost")
    p.add_argument("--native-backward", action="store_true", help="Disable custom attention backward")
    for name in ("dit", "text-encoder", "vae", "dataset", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, help="Local MOSS tokenizer directory")
    p.add_argument("--epochs", type=positive, default=1, help="Total epochs, including resumed epochs")
    p.add_argument("--resume", type=Path, help="Trusted epoch-end state directory from this trainer")
    p.add_argument("--save-state", action="store_true", help="Also save optimizer and RNG state each epoch")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument(
        "--noise-levels",
        choices=("sigmoid", "pretrain"),
        default="sigmoid",
        help="Noise level distribution. pretrain: the one MOSS-Image was trained with. Changes results.",
    )
    p.add_argument(
        "--stratified-sigma",
        type=int,
        metavar="N",
        help="Experimental: visit each of N equally likely noise ranges once every N steps. Changes results.",
    )
    p.add_argument(
        "--audit",
        type=positive,
        help="Measure this many updates, then exit without saving a LoRA. First four are warmup.",
    )
    a = p.parse_args(argv)
    if not 0 < a.lr < float("inf") or a.audit and a.audit <= 4:
        p.error("Require a finite positive LR and at least five updates if auditing")
    if not __debug__ or int(os.getenv("WORLD_SIZE", "1")) != 1:
        p.error("Run a single Python process without -O")
    if a.stratified_sigma is not None and a.stratified_sigma < 2:
        p.error("--stratified-sigma needs at least two ranges")
    return a


def dataset_check(path):
    with path.open("rb") as f:
        spec = tomllib.load(f)
    if not spec.get("datasets"):
        raise ValueError("No datasets found")
    for ds in spec["datasets"]:
        if (
            not ds.get("subsets")
            or ds.get("validation_split")
            or spec.get("general", {}).get("validation_split")
        ):
            raise ValueError("Expected training subsets without validation")
        if ds.get("batch_size", spec.get("general", {}).get("batch_size", 1)) != 1:
            raise ValueError("Only batch size 1 is supported")
        for subset in ds["subsets"]:
            if (
                subset.get("validation_split")
                or not subset.get("image_dir")
                or not Path(subset["image_dir"]).is_dir()
            ):
                raise ValueError("Expected an existing image_dir without validation_split")


def resume_position(folder, total):
    state = json.loads((folder / "train_state.json").read_text())
    epoch, step = state["current_epoch"], state["current_step"]
    if (
        type(epoch) is not int
        or type(step) is not int
        or not 0 < epoch < total
        or step <= 0
        or step % epoch
    ):
        raise ValueError("Expected a completed epoch boundary below the total --epochs")
    return epoch, step


def record_cumulative_step(offset, output_dir):
    # sd-scripts v0.12.2 saves the step within this invocation when resuming.
    # Its own save-state pre-hook writes train_state.json before this one.
    path = Path(output_dir) / "train_state.json"
    state = json.loads(path.read_text())
    state["current_step"] += offset
    path.write_text(json.dumps(state))


def restore_epoch_order(dataset, completed):
    # Each epoch reshuffles the previous order in place, and the first item of an
    # epoch is fetched before that. Replay the completed epochs before resuming.
    state = random.getstate()
    try:
        dataset.set_current_epoch(completed)
    finally:
        random.setstate(state)


def longest_input(group, limit=4352):
    """Longest image + caption in tokens, read from the caches before step 1."""
    import numpy as np

    longest = 0
    for dataset in group.datasets:
        for info in dataset.image_data.values():
            width, height = info.bucket_reso
            with np.load(info.text_encoder_outputs_npz) as cache:
                text = max(
                    cache[key].size
                    for key in cache.files
                    if key.startswith(("attn_mask", "uncond_mask"))
                )
            rows = (width // 16) * (height // 16) + text
            if rows > limit:
                raise SystemExit(
                    f"{info.absolute_path} needs {rows} tokens with its caption. "
                    f"Boost supports {limit}. Shorten the caption or use a smaller bucket."
                )
            longest = max(longest, rows)
    return longest


# MOSS-Image pre-training, from the sd-scripts MOSS guide (section 7.2). The scheduler grid
# descends, so a negative mean favours high noise: sigma is about sigmoid(N(1.09, 0.95)).
PRETRAIN = (-1.09, 0.95)


def noise_options(mean, std):
    return (
        ["--timestep_sampling", "sigma", "--weighting_scheme", "logit_normal"]
        + [f"--logit_mean={mean}", f"--logit_std={std}", "--discrete_flow_shift=1.0"]
    )


def stratified_level(seed, window, step, mean, std):
    """Logit-normal draw for one step. Each quantile bin occurs once per window of steps.

    The marginal distribution is unchanged. The value depends only on seed and step, so
    stock, boost and a resumed run agree.
    """
    import torch

    block, position = divmod(step, window)
    rng = torch.Generator().manual_seed(seed * 1_000_003 + block)
    bins = torch.randperm(window, generator=rng)
    u = (bins + torch.rand(window, generator=rng, dtype=torch.float64))[position] / window
    # Stay below 1.0, which would index past the 1000-step grid.
    return torch.sigmoid(mean + std * torch.special.ndtri(u.clamp(1e-9, 1 - 1e-9))).clamp(max=1 - 1e-6)


def command(a):
    cmd = [
        "--pretrained_model_name_or_path",
        str(a.dit),
        "--dataset_config",
        str(a.dataset),
        "--output_dir",
        str(a.output),
        "--output_name",
        "moss_lora",
        "--save_model_as",
        "safetensors",
        "--mixed_precision",
        "bf16",
        "--save_precision",
        "bf16",
        "--network_module",
        "networks.lora_generic",
        "--network_dim",
        "32",
        "--network_alpha",
        "32",
        "--network_train_unet_only",
        "--learning_rate",
        str(a.lr),
        "--optimizer_type",
        "AdamW",
        "--lr_scheduler",
        "constant",
        "--gradient_checkpointing",
        "--cache_latents_to_disk",
        "--vae_batch_size",
        "1",
        "--gradient_accumulation_steps",
        "1",
        "--max_data_loader_n_workers",
        "0",
        "--seed",
        str(a.seed),
        "--save_every_n_epochs",
        "1",
        "--attn_mode",
        "torch",
        "--text_encoder",
        str(a.text_encoder),
        "--vae",
        str(a.vae),
        "--cache_text_encoder_outputs_to_disk",
        "--blocks_to_swap",
        "16",
        "--block_swap_h2d_only",
        "--block_swap_ring_size",
        "2",
        "--use_pinned_memory_for_block_swap",
        "--max_train_epochs",
        str(a.epochs),
    ]
    if a.noise_levels == "pretrain":
        cmd += noise_options(*PRETRAIN)
    elif a.stratified_sigma:
        cmd += noise_options(0.0, 1.0)  # the default distribution, on the scheduler grid
    if a.save_state:
        cmd += ["--save_state", "--save_state_on_train_end"]
    if a.resume:
        epoch, _ = resume_position(a.resume, a.epochs)
        cmd += ["--resume", str(a.resume), "--initial_epoch", str(epoch + 1)]
    if a.tokenizer:
        cmd += ["--tokenizer_cache_dir", str(a.tokenizer)]
    if a.mode != "stock":
        cmd += ["--moss_boost", "--moss_deterministic"]
    return cmd


def main():
    a = options()
    dataset_check(a.dataset)
    if a.resume:
        resume_position(a.resume, a.epochs)
    fast = a.mode != "stock"
    if not (RUNTIME / "revision").is_file() or (RUNTIME / "revision").read_text().strip() != COMMIT:
        raise SystemExit("Run python bootstrap.py first")
    if a.output.exists() and (not a.output.is_dir() or any(a.output.iterdir())):
        raise SystemExit("Choose a new output directory to protect existing runs")
    if a.resume and not (a.resume / "train_state.json").is_file():
        raise SystemExit("Expected a saved Accelerate state directory")
    for item in [a.dit, a.text_encoder, a.vae, a.tokenizer]:
        if item is not None and not item.exists():
            raise SystemExit(f"Missing path {item}")
    if os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8") not in (":4096:8", ":16:8"):
        raise SystemExit("Use CUBLAS_WORKSPACE_CONFIG=:4096:8")
    # Large pinned buffers live for the whole run. Skip the host allocator's
    # power-of-two rounding for them.
    os.environ.setdefault(
        "PYTORCH_ALLOC_CONF", "expandable_segments:True,pinned_max_round_threshold_mb:64"
    )
    import torch

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise SystemExit("Select one BF16 CUDA device with CUDA_VISIBLE_DEVICES")
    if fast:
        import triton
        from rs_moss.staging import available

        if torch.__version__ != "2.14.0+cu130" or triton.__version__ != "3.8.0":
            raise SystemExit("Boost requires PyTorch 2.14.0+cu130 and Triton 3.8.0")
        if available() < 28000 * 2**20:
            raise SystemExit("Need at least 28000 MiB available system RAM to start Boost")
    if a.audit:
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, 13600 * 2**20 / torch.cuda.get_device_properties(0).total_memory)
        )
    torch.use_deterministic_algorithms(True)
    tree = RUNTIME / ("accelerated" if fast else "stock")
    sys.path.insert(0, str(tree))
    import moss_image_train_network as mt
    import library, train_network

    for mod in [mt, library, train_network]:
        if not Path(mod.__file__).resolve().is_relative_to(tree):
            raise RuntimeError("Another sd-scripts checkout was imported")
    args = mt.setup_parser().parse_args(command(a))
    mt.args_util.verify_command_line_training_args(args)
    a.output.mkdir(exist_ok=True, parents=True)

    resumed_steps = resume_position(a.resume, a.epochs)[1] if a.resume else 0

    class Trainer(mt.MossImageNetworkTrainer):
        cycle = None
        offset_registered = False

        def _save_model(self, *, steps, **kwargs):
            return super()._save_model(steps=steps + resumed_steps, **kwargs)

        def assert_extra_args(self, args, train_dataset_group, val_dataset_group):
            if val_dataset_group is not None:
                raise ValueError("Validation datasets are unsupported in this profile")
            if resumed_steps:
                restore_epoch_order(train_dataset_group, args.initial_epoch - 1)
            self.train_group = train_dataset_group
            return super().assert_extra_args(args, train_dataset_group, val_dataset_group)

        def on_step_start(
            self, args, accelerator, network, text_encoders, unet, batch, weight_dtype, is_train=True
        ):
            super().on_step_start(
                args, accelerator, network, text_encoders, unet, batch, weight_dtype, is_train
            )
            if resumed_steps and not self.offset_registered:
                if accelerator._schedulers[0].scheduler.state_dict()["last_epoch"] != resumed_steps:
                    raise ValueError("Expected matching optimizer schedule and saved step")
                if (
                    int(self._metadata["ss_num_batches_per_epoch"]) * (args.initial_epoch - 1)
                    != resumed_steps
                ):
                    raise ValueError("Batch count changed since epoch-end snapshot")
                handle = accelerator.register_save_state_pre_hook(
                    lambda models, weights, output_dir: record_cumulative_step(resumed_steps, output_dir)
                )
                stack.callback(handle.remove)
                self.offset_registered = True
            if fast and self.cycle is None:
                from rs_moss.runtime import activate

                self.cycle = stack.enter_context(
                    activate(
                        accelerator.unwrap_model(unet),
                        split=not a.native_backward,
                        rows=longest_input(self.train_group),
                    )
                )

        def sample_images(self, accelerator, args, epoch, global_step, *rest, **kw):
            if self.cycle and epoch is None:
                self.cycle()
            return super().sample_images(accelerator, args, epoch, global_step, *rest, **kw)

    with ExitStack() as stack:
        if a.stratified_sigma:
            from library import flux_train_utils

            steps = count(resumed_steps)

            def density(weighting_scheme, batch_size, logit_mean=None, logit_std=None, mode_scale=None):
                if weighting_scheme != "logit_normal" or batch_size != 1:
                    raise RuntimeError("Stratified noise levels expect one logit-normal draw per step")
                level = stratified_level(a.seed, a.stratified_sigma, next(steps), logit_mean, logit_std)
                return level.float().reshape(1)

            stack.enter_context(
                patch.object(flux_train_utils, "compute_density_for_timestep_sampling", density)
            )
        if a.audit:
            from rs_moss.measure import audit

            audit(Trainer, args, a)
        else:
            Trainer().train(args)


if __name__ == "__main__":
    main()
