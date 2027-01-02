"""Train a MOSS-Image Base LoRA with the reference or RS profile."""

import argparse
import json
from contextlib import ExitStack
import os
from pathlib import Path
import random
import sys
import tomllib
from bootstrap import COMMIT, RUNTIME


def positive(value):
    x = int(value)
    if x < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return x


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("stock", "boost"), default="boost")
    profiles = p.add_mutually_exclusive_group()
    profiles.add_argument("--blackwell", action="store_true", help="Opt in to SM 12.0 MOSS training (see BLACKWELL.md)")
    profiles.add_argument("--ada-1k", action="store_true", help="Opt in to variable-length Ada MOSS training (see ADA.md)")
    p.add_argument("--audit-warmup", type=int, help="Number of updates to exclude from --audit timing")
    p.add_argument("--native-backward", action="store_true", help="Disable custom attention backward")
    for name in ("dit", "text-encoder", "vae", "dataset", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, help="Local MOSS tokenizer directory")
    p.add_argument("--epochs", type=positive, default=1, help="Total epochs, including resumed epochs")
    p.add_argument("--resume", type=Path, help="Trusted epoch-end state directory from this trainer")
    p.add_argument("--save-state", action="store_true", help="Also save optimizer and RNG state each epoch")
    p.add_argument(
        "--save-every-steps",
        type=positive,
        metavar="N",
        help="Also save the LoRA and a resumable state every N steps, keeping the newest two states",
    )
    p.add_argument(
        "--stop-every-rounds",
        type=positive,
        metavar="N",
        help="With --schedule-rounds: stop when every Nth round of the whole run ends, after saving the LoRA and a resumable "
             "state there (stopped.json names them). --resume from that state continues as if nothing had stopped. "
             "The results do not change",
    )
    p.add_argument(
        "--short-epoch",
        type=positive,
        metavar="N",
        help="With --stop-every-rounds: the short epoch this run is meant to train (rs_moss.segments passes it). "
             "Refuses to start when --resume is at another place in the chain",
    )
    p.add_argument("--rank", type=positive, default=32, help="LoRA rank for stock or Ada/Blackwell")
    p.add_argument("--alpha", type=float, help="Positive LoRA alpha (defaults to rank)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument(
        "--noise-levels",
        choices=("sigmoid", "pretrain"),
        default="sigmoid",
        help="Noise level distribution. pretrain: the one MOSS-Image was trained with. Changes results.",
    )
    p.add_argument(
        "--audit",
        type=positive,
        help="Measure this many updates, then exit without saving a LoRA. Default warmup is at most two updates.",
    )
    p.add_argument("--gb206", "--moss-gb206", choices=("exact", "linear8", "linear8-cal", "linear8-pack", "linear8-dense"),
                   help="Blackwell LoRA only. linear8 modes use lossy MXFP8 forward and input gradients.")
    p.add_argument("--big-vram", action="store_true",
                   help="With --blackwell or --ada-1k on a 48 GB or larger card: use spare VRAM for speed. Same results.")
    p.add_argument("--crop", type=positive, metavar="PIXELS",
                   help="Train larger images on random windows of this area and their own aspect ratio, at their true position. Changes results.")
    p.add_argument("--crop-rate", type=float, default=0.75, help="Share of those images to crop (default 0.75)")
    p.add_argument("--schedule", metavar="PLAN",
                   help="Split each epoch into resolution phases by share, such as 2560:75%%,3072:25%% or 2560:3,3072:1. Changes results.")
    p.add_argument("--schedule-by", choices=("turn", "size"), default="turn",
                   help="Who gets the higher resolutions. turn: all images in turn. size: the largest originals of each group.")
    p.add_argument("--schedule-group", metavar="RULE",
                   help="With --schedule-by size: the part of a file name shared by one group, or of the whole path if it has a slash. Or a .json file with {path: group}. Default: its folder.")
    p.add_argument("--schedule-rounds", type=positive, default=1, metavar="N",
                   help="Go through the phases N times per epoch, with the same images at the same resolutions. Changes results.")
    p.add_argument("--lr-fall-rounds", type=positive, metavar="N",
                   help="Lower the learning rate in N equal steps over the last N of all --schedule-rounds, reaching 0 when training "
                        "ends. It never changes inside a round. Changes results.")
    p.add_argument("--focus", type=Path, metavar="FOLDER",
                   help="Masks from focus.py. Errors inside them count more. Other pictures are not affected. Changes results.")
    p.add_argument("--focus-weight", type=float, default=3.0, metavar="W", help="How often errors count where a mask is grey: skin (default 3)")
    p.add_argument("--focus-lines", type=float, default=5.0, metavar="W", help="And where it is white: the veins on it (default 5)")
    p.add_argument("--focus-below", type=float, default=1.0, metavar="LEVEL",
                   help="Only at noise levels below this, such as 0.8 to leave out those that hide faint lines (default 1, all of them)")
    p.add_argument("--code-first", action="store_true",
                   help="Read the outfit code of a caption, six digits between commas as in 003393 or 003393_c, right behind the artist: "
                        "'artist, code, name, tags'. Caption files and other captions do not change. Changes results.")
    p.add_argument("--background", metavar="COLOUR",
                   help="Put transparent images on this colour, such as white. Changes results. Needs fresh latent caches.")
    p.add_argument("--even-noise", action="store_true",
                   help="With --schedule and --noise-levels pretrain: spread the noise levels of each group, of its largest images "
                        "and of each image's epochs evenly over that distribution, instead of drawing every step by itself. "
                        "The distribution, the images and their order stay. Changes results.")
    a = p.parse_args(argv)
    if a.big_vram and not (a.blackwell or a.ada_1k):
        p.error("--big-vram requires --blackwell or --ada-1k")
    if a.crop and (a.crop < 256 or a.crop % 16) or not 0 < a.crop_rate <= 1:
        p.error("--crop must be a multiple of 16 from 256, with --crop-rate above 0 and at most 1")
    if a.schedule:
        from rs_moss.schedule import parse
        try:
            parse(a.schedule)
        except ValueError as exc:
            p.error(f"--schedule: {exc}")
    if a.schedule_by == "size" and not a.schedule or a.schedule_group and a.schedule_by != "size":
        p.error("--schedule-group needs --schedule-by size, which needs --schedule")
    if a.schedule_rounds > 1 and not a.schedule:
        p.error("--schedule-rounds needs --schedule")
    if a.stop_every_rounds and not (a.schedule and a.stop_every_rounds < a.schedule_rounds * a.epochs) or a.stop_every_rounds and a.audit:
        p.error("--stop-every-rounds must be below --schedule-rounds times --epochs, and needs --schedule and no --audit")
    if a.short_epoch and not a.stop_every_rounds:
        p.error("--short-epoch needs --stop-every-rounds")
    if a.lr_fall_rounds and not (a.schedule and a.lr_fall_rounds < a.schedule_rounds * a.epochs):
        p.error("--lr-fall-rounds must be below --schedule-rounds times --epochs, and needs --schedule")
    if a.focus and (a.crop or not 0 < min(a.focus_weight, a.focus_lines) <= max(a.focus_weight, a.focus_lines) < float("inf")
                    or not 0 < a.focus_below <= 1):
        p.error("--focus needs positive --focus-weight and --focus-lines, --focus-below above 0 and at most 1, and no --crop")
    if a.even_noise and not (a.schedule and a.noise_levels == "pretrain"):
        p.error("--even-noise needs --schedule and --noise-levels pretrain")
    if a.schedule_group:
        from rs_moss.schedule import grouping
        try:
            grouping(a.schedule_group)
        except (OSError, ValueError) as exc:
            p.error(f"--schedule-group: {exc}")
    if a.background:
        from PIL import ImageColor
        try:
            ImageColor.getrgb(a.background)
        except ValueError:
            p.error("--background expects a colour such as white or #808080")
    if a.gb206 and not a.blackwell:
        p.error("--gb206 requires --blackwell")
    a.single_pass = a.ada_1k or a.blackwell
    if a.single_pass and (a.mode != "boost" or a.native_backward):
        p.error("Ada and Blackwell require --mode boost and custom backward")
    if a.alpha is None:
        a.alpha = a.rank
    if not 0 < a.alpha < float("inf"):
        p.error("--alpha must be positive and finite")
    if a.mode == "boost" and not a.single_pass and (a.rank, a.alpha) != (32, 32):
        p.error("Variable rank and alpha require --ada-1k or --blackwell for boost")
    if a.audit_warmup is not None and (not a.audit or not 0 < a.audit_warmup < a.audit):
        p.error("--audit-warmup requires --audit with at least one warmup and one timed update")
    if not 0 < a.lr < float("inf") or a.audit and a.audit <= 0:
        p.error("Require a finite positive LR and at least one update if auditing")
    if a.audit and a.save_every_steps:
        p.error("--audit does not save. Drop --save-every-steps")
    if not __debug__ or int(os.getenv("WORLD_SIZE", "1")) != 1:
        p.error("Run a single Python process without -O")
    return a


class Stopped(Exception):
    """--stop-every-rounds: the LoRA and the state of this step are saved. Training ends here for now."""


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
    """Completed epochs and trained steps. The steps can end inside the next epoch."""
    state = json.loads((folder / "train_state.json").read_text())
    epoch, step = state["current_epoch"], state["current_step"]
    position = data_position(folder)
    if position is not None and position["done"] < position["items"]:
        completed = epoch - 1
        if not 0 <= completed < total or step != completed * position["items"] + position["done"]:
            raise ValueError("Expected a saved position below the total --epochs")
        return completed, step
    if (
        type(epoch) is not int
        or type(step) is not int
        or not 0 < epoch < total
        or step <= 0
        or step % epoch
    ):
        raise ValueError("Expected a completed epoch boundary below the total --epochs")
    return epoch, step


def data_position(folder):
    # Written by rs_moss.midrun. States from older versions lack it.
    path = folder / "data_position.json"
    return json.loads(path.read_text()) if path.is_file() else None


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


# MOSS-Image pre-training, from the sd-scripts MOSS guide (section 7.2). The scheduler grid
# descends, so a negative mean favours high noise: sigma is about sigmoid(N(1.09, 0.95)).
PRETRAIN = (-1.09, 0.95)


def noise_options(mean, std):
    return (
        ["--timestep_sampling", "sigma", "--weighting_scheme", "logit_normal"]
        + [f"--logit_mean={mean}", f"--logit_std={std}", "--discrete_flow_shift=1.0"]
    )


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
        str(a.rank),
        "--network_alpha",
        str(a.alpha),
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
        os.environ.get("MOSS_SWAP","32"),
        "--block_swap_h2d_only",
        "--block_swap_ring_size",
        "2",
        "--use_pinned_memory_for_block_swap",
        "--max_train_epochs",
        str(a.epochs),
    ]
    if a.noise_levels == "pretrain":
        cmd += noise_options(*PRETRAIN)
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
    if a.single_pass:
        from rs_moss import ada
        if a.big_vram:
            from rs_moss.ada.roomy import host_budget
            os.environ.setdefault("MOSS_RAM", str(host_budget(a.rank)))
        ada.configure(os.environ)
    control = os.getenv("MOSS_STOCK_STREAM") == "1"
    if control and (a.mode != "stock" or not a.audit or a.native_backward or
                    os.getenv("MOSS_ROUTE") != "a" or os.getenv("MOSS_HOST") == "1"):
        raise ValueError("MOSS_STOCK_STREAM requires a stock audit, route a, no extra host hooks")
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
    if sys.platform == "linux":
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True,pinned_max_round_threshold_mb:64")
    import torch

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise SystemExit("Select one BF16 CUDA device with CUDA_VISIBLE_DEVICES")
    projection = None
    if fast:
        import triton

        from rs_moss.compat import BOOST_REQUIREMENT, supports_boost
        from rs_moss.staging import available

        if not supports_boost(torch, triton):
            raise SystemExit(f"Boost requires {BOOST_REQUIREMENT}")
        if a.single_pass:
            ada.check_device(torch, blackwell=a.blackwell)
            if a.big_vram:
                from rs_moss.ada.roomy import MIN_VRAM
                if torch.cuda.get_device_properties(0).total_memory < MIN_VRAM:
                    raise SystemExit("--big-vram needs a card with at least 40 GiB")
        if a.gb206:
            from rs_moss.ada.gb206 import Projection
            projection = Projection(a.gb206)
            if a.gb206 != "exact":
                print(f"Blackwell 손실 가속 {a.gb206} · MXFP8 changes training results", flush=True)
        if available() < 28000 * 2**20:
            raise SystemExit("Need at least 28000 MiB available system RAM to start Boost")
    # Audits default to a 16 GB card's budget. --big-vram measures the card as it will train.
    if (a.audit and not a.big_vram) or 'MOSS_LIMIT' in os.environ:
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, int(os.getenv("MOSS_LIMIT","13600")) * 2**20 / torch.cuda.get_device_properties(0).total_memory)
        )
    torch.use_deterministic_algorithms(True)
    tree = RUNTIME / ("accelerated" if fast else "stock")
    tree = tree.resolve()
    sys.path.insert(0, str(tree))
    import moss_image_train_network as mt
    import library, train_network

    for mod in [mt, library, train_network]:
        if not Path(mod.__file__).resolve().is_relative_to(tree):
            raise RuntimeError("Another sd-scripts checkout was imported")
    tile_suffix = None
    if os.getenv("MOSS_TILE"):
        from rs_moss.tiled import cache_suffix, install
        tile = int(os.environ["MOSS_TILE"])
        overlap = int(os.getenv("MOSS_OVERLAP","192"))
        tile_suffix = cache_suffix(tile, overlap)
        install(mt.flux2_vae, tile, overlap)
    if os.getenv("MOSS_LIGHT_VAE")=="1":
        from rs_moss.cache import install
        install(mt.flux2_vae)
    if os.getenv("MOSS_CACHED")=="1":
        # Training only. When complete cache exists the frozen encoder never runs.
        # Missing/mismatched captions must fail closed rather than generate new data.
        class CachedOnly(torch.nn.Module):
            device = torch.device("cpu")
            dtype = torch.bfloat16
            def forward(self,*a,**kw):
                raise RuntimeError("Missing validated caption cache, disable MOSS_CACHED")
        mt.moss_image_utils.load_text_encoder = lambda *a, **kw: CachedOnly()
    args = mt.setup_parser().parse_args(command(a))
    mt.args_util.verify_command_line_training_args(args)
    a.output.mkdir(exist_ok=True, parents=True)

    completed, resumed_steps = resume_position(a.resume, a.epochs) if a.resume else (0, 0)
    position = data_position(a.resume) if a.resume else None
    if a.even_noise and a.resume and position is None:
        raise SystemExit("--even-noise: this state has no data_position.json, so its run drew every noise level by itself. "
                         "Resume without --even-noise")
    inside = position["done"] % position["items"] if position else 0

    from rs_moss import captions, midrun
    from rs_moss.alpha_export import AlphaExportMixin

    snapshots = midrun.Snapshots(a.output, args.output_name)
    windows = plan = focus = None
    if a.schedule:
        from rs_moss import schedule
        plan = schedule.Plan(a.schedule, a.epochs, a.seed, a.schedule_by, a.schedule_group, a.schedule_rounds)
        with a.dataset.open("rb") as f:
            spec = schedule.expand(tomllib.load(f), plan.entries)
        args.dataset_config = str(a.output / "schedule.json")
        Path(args.dataset_config).write_text(json.dumps(spec, indent=1, ensure_ascii=False))
    if a.crop:
        from rs_moss.window import Windows
        windows = Windows(a.crop, a.crop_rate)

    if a.focus:
        from rs_moss.focus import Focus
        focus = Focus(a.focus, a.focus_weight, a.focus_lines, a.focus_below)

    levels = None
    if a.even_noise:
        from rs_moss.levels import Even
        levels = Even()

    gradients = None
    if not a.audit:
        from rs_moss.gradlog import Log
        gradients = Log(a.output / "grad.jsonl", args.max_grad_norm, resumed_steps)

    class Trainer(AlphaExportMixin, mt.MossImageNetworkTrainer):
        cycle = None
        position_registered = False
        stop = None  # --stop-every-rounds: (step, rounds done) where this invocation ends
        last = False  # --stop-every-rounds: no stop is left, so this invocation trains to the end

        def shift_scale_latents(self, args, latents):
            latents = super().shift_scale_latents(args, latents)
            return latents if windows is None else windows.pick(latents)

        def process_batch(self, batch, *rest, **kw):
            if windows is not None:
                windows.batch = batch
            return super().process_batch(batch, *rest, **kw)

        def get_noise_pred_and_target(self, args, accelerator, noise_scheduler, latents, batch, *rest, **kw):
            if levels is not None:
                levels.take(batch)
            predicted, target, timesteps, weighting = super().get_noise_pred_and_target(
                args, accelerator, noise_scheduler, latents, batch, *rest, **kw)
            if levels is not None:
                levels.check()
            if focus is not None:
                weighting = focus.apply(weighting, timesteps, batch)
            if gradients is not None:
                gradients.batch(latents, timesteps, batch)
            return predicted, target, timesteps, weighting

        def update_metadata(self, metadata, args):
            super().update_metadata(metadata, args)
            if a.crop:
                metadata.update(ss_moss_crop=a.crop, ss_moss_crop_rate=a.crop_rate)
            if plan is not None:
                metadata["ss_moss_schedule"] = plan.text
            if a.lr_fall_rounds:
                metadata["ss_moss_lr_fall_rounds"] = a.lr_fall_rounds
            if focus is not None:
                metadata["ss_moss_focus"] = focus.text
            if a.code_first:
                metadata["ss_moss_captions"] = captions.NAME
            if levels is not None:
                metadata["ss_moss_noise_levels"] = levels.text

        def get_latents_caching_strategy(self, args):
            strategy = super().get_latents_caching_strategy(args)
            if tile_suffix:
                strategy.MOSS_IMAGE_LATENTS_NPZ_SUFFIX = tile_suffix
            return strategy

        def _save_model(self, *, steps, **kwargs):
            return super()._save_model(steps=steps + resumed_steps, **kwargs)

        def assert_extra_args(self, args, train_dataset_group, val_dataset_group):
            if val_dataset_group is not None:
                raise ValueError("Validation datasets are unsupported in this profile")
            if plan is not None:
                plan.bind(train_dataset_group)
            if a.lr_fall_rounds:
                # 'factor:until_step,...,factor after the last step'
                rates = plan.rates(a.lr_fall_rounds)
                args.lr_scheduler = "piecewise_constant"
                args.lr_scheduler_args = ["step_rules='" + ",".join(f"{f!r}:{end}" for f, end in rates) + ",0'"]
                print("--lr-fall-rounds: " + ", ".join(f"{a.lr * f:.3g} to step {end}" for f, end in rates), flush=True)
            if a.stop_every_rounds:
                stops, every = plan.stops(a.stop_every_rounds, resumed_steps), plan.stops(a.stop_every_rounds)
                self.stop = stops[0] if stops else None
                self.last = not stops
                total = plan.rounds * plan.epochs
                # Before the models load: a label that named another short epoch would shift every one after it.
                if a.short_epoch and a.short_epoch != len(every) - len(stops) + 1:
                    raise ValueError(f"--short-epoch {a.short_epoch}: the state at step {resumed_steps} is past "
                                     f"{len(every) - len(stops)} stop(s), so this run would train short epoch "
                                     f"{len(every) - len(stops) + 1}. Nothing was trained")
                print("--stop-every-rounds: " + (f"stops at step {self.stop[0]}, when round {self.stop[1]} of {total} ends"
                                                 if stops else "no stop left. Training runs to the end"), flush=True)
                if self.stop:  # A run that ends after saving its stop but before stopped.json is still seen as stopped
                    planned = a.output / "stop_at.json.partial"
                    planned.write_text(json.dumps(dict(step=self.stop[0], rounds=self.stop[1], of=total, stops=every)))
                    os.replace(planned, a.output / "stop_at.json")
            if focus is not None:
                focus.bind(train_dataset_group)
            if levels is not None:
                print(f"--even-noise: noise levels spread evenly over each of {len(plan.groups) or 1} group(s) of images", flush=True)
            if a.code_first:
                captions.bind(train_dataset_group)
            if resumed_steps:
                # Inside an epoch, its own shuffle has already happened as well.
                restore_epoch_order(train_dataset_group, completed + bool(inside))
            return super().assert_extra_args(args, train_dataset_group, val_dataset_group)

        def on_step_start(
            self, args, accelerator, network, text_encoders, unet, batch, weight_dtype, is_train=True
        ):
            super().on_step_start(
                args, accelerator, network, text_encoders, unet, batch, weight_dtype, is_train
            )
            if not self.position_registered:
                if self.stop and int(self._metadata["ss_num_batches_per_epoch"]) != len(plan):
                    raise ValueError(f"--stop-every-rounds: {self._metadata['ss_num_batches_per_epoch']} steps per epoch, "
                                     f"the schedule has {len(plan)}")
                if resumed_steps:
                    if accelerator._schedulers[0].scheduler.state_dict()["last_epoch"] != resumed_steps:
                        raise ValueError("Expected matching optimizer schedule and saved step")
                    if int(self._metadata["ss_num_batches_per_epoch"]) * completed + inside != resumed_steps:
                        raise ValueError("Batch count changed since the saved state")
                    # The state brings the rate of its own plan. Later rounds may fall now, or no longer.
                    rates = accelerator._schedulers[0].scheduler
                    if any(base != a.lr for base in rates.base_lrs):
                        raise ValueError(f"The saved run used --lr {rates.base_lrs[0]:g}, not {a.lr:g}. Resume with the same rate")
                    for group, base, factor in zip(rates.optimizer.param_groups, rates.base_lrs, rates.lr_lambdas):
                        group["lr"] = base * factor(rates.last_epoch)

                def record_position(models, weights, output_dir):
                    record_cumulative_step(resumed_steps, output_dir)
                    midrun.write(samplers[0], output_dir)

                if gradients is not None:
                    gradients.watch(accelerator)
                handle = accelerator.register_save_state_pre_hook(record_position)
                stack.callback(handle.remove)
                self.network = accelerator.unwrap_model(network)
                if windows is not None:
                    stack.enter_context(windows.attach(accelerator.unwrap_model(unet).rope))
                self.position_registered = True
            if not fast and os.getenv("MOSS_HOST")=="1" and not getattr(self,"host_setup",False):
                from rs_moss.reference import host_inputs
                stack.enter_context(host_inputs(accelerator.unwrap_model(unet)))
                self.host_setup=True
            if control and self.cycle is None:
                from rs_moss.low_control import stock_stream
                self.cycle = stack.enter_context(stock_stream(accelerator.unwrap_model(unet)))
            if fast and self.cycle is None:
                if a.single_pass:
                    from rs_moss.ada.single_pass import activate
                else:
                    from rs_moss.runtime import activate

                from rs_moss.guard import isolate_probes
                with isolate_probes():
                    self.cycle = stack.enter_context(
                        activate(accelerator.unwrap_model(unet), split=not a.native_backward,
                                 **({"projection": projection} if projection is not None else {}),
                                 **({"roomy": True} if a.big_vram else {}))
                    )

        def sample_images(self, accelerator, args, epoch, global_step, *rest, **kw):
            if self.cycle and epoch is None:
                self.cycle()
                if os.getenv("MOSS_STATS") == "1":
                    # Cumulative high-water marks in normal training, including setup.
                    # Host RSS also counts file-backed pages and pinned buffers.
                    import resource
                    extra = dict(peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                                 peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                                 host_maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                    with (a.output / "stream.jsonl").open("a") as out:
                        print(json.dumps(dict(step=global_step, **extra, **self.cycle.stats)), file=out)
            total = global_step + resumed_steps
            if gradients is not None and epoch is None:
                gradients.step(global_step)
            every = a.save_every_steps and epoch is None and total % a.save_every_steps == 0
            stop = self.stop is not None and epoch is None and total == self.stop[0]
            if every or stop:
                name = f"{args.output_name}-step{total:08d}.safetensors"
                self._save_model(
                    args=args,
                    accelerator=accelerator,
                    save_dtype=torch.bfloat16,
                    ckpt_name=name,
                    unwrapped_nw=self.network,
                    steps=global_step,
                    epoch_no=int(self._metadata["ss_epoch"]),
                )
                state = snapshots.save(accelerator, total, prune=not stop)
            if stop:
                # Right after the state, whole or not at all: a folder with stopped.json has a complete LoRA and state of
                # this step. Only then do the older states of this invocation go; the state of the stop replaces them.
                partial = a.output / "stopped.json.partial"
                partial.write_text(json.dumps(dict(
                    step=total, rounds=self.stop[1], of=plan.rounds * plan.epochs, lora=str(a.output / name), state=str(state))))
                os.replace(partial, a.output / "stopped.json")
                snapshots.keep = 1
                snapshots.prune()
                raise Stopped(total)
            return super().sample_images(accelerator, args, epoch, global_step, *rest, **kw)

    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None  # Pillow refuses pictures above 179 megapixels.
    with ExitStack() as stack:
        if gradients is not None:
            stack.callback(gradients.write)
        if a.background:
            from rs_moss import background
            background.install(stack, a.background)
        from rs_moss import prefetch
        prefetch.install(stack, a.background)
        samplers = stack.enter_context(midrun.tracked(position, plan, completed, None if focus is None else focus.text,
                                                     captions.NAME if a.code_first else None, levels))
        if a.code_first:
            captions.install(stack)
        if focus is not None:
            focus.install(stack)
        if levels is not None:
            levels.install(stack, mt.flux_train_utils)
        if fast:
            from rs_moss.guard import guard_kernel_check
            stack.enter_context(guard_kernel_check(mt.moss_image_models.MossImage))
        if a.audit:
            from rs_moss.measure import audit

            audit(Trainer, args, a)
        else:
            trainer = Trainer()
            try:
                trainer.train(args)
            except Stopped as stop:
                print(f"--stop-every-rounds: stopped at step {stop}. Saved: {a.output / 'stopped.json'}", flush=True)
            else:
                if a.stop_every_rounds:  # The end of the chain of short epochs: the final LoRA and state are saved
                    final = a.output / f"{args.output_name}.safetensors"
                    if not (trainer.last and final.is_file()):  # sd-scripts also returns when it finds no images
                        raise SystemExit("--stop-every-rounds: the training returned before its stop or its end "
                                         "(see above, for example 'No data found'). It is not marked as finished")
                    done = a.output / "finished.json.partial"
                    done.write_text(json.dumps(dict(lora=str(final))))
                    os.replace(done, a.output / "finished.json")


if __name__ == "__main__":
    main()
