"""Train a MOSS-Image Base LoRA with the reference or RS profile."""

import argparse
import json
from contextlib import ExitStack
import math
import os
import re
import time
from pathlib import Path
import sys
import tomllib
from bootstrap import COMMIT, RUNTIME


def world():
    """(world size, global rank, local rank) from torchrun's environment."""
    return (
        int(os.getenv("WORLD_SIZE", "1")),
        int(os.getenv("RANK", "0")),
        int(os.getenv("LOCAL_RANK", "0")),
    )


def positive(value):
    x = int(value)
    if x < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return x


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("stock", "boost"), default="boost")
    p.add_argument("--ada-1k", action="store_true", help="Opt in to Ada mixed-1K MOSS training (see ADA.md)")
    p.add_argument("--audit-warmup", type=int, help="Number of updates to exclude from --audit timing")
    p.add_argument("--native-backward", action="store_true", help="Disable custom attention backward")
    for name in ("dit", "text-encoder", "vae", "dataset", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, help="Local MOSS tokenizer directory")
    p.add_argument("--epochs", type=positive, default=1, help="Total epochs, including resumed epochs")
    p.add_argument("--resume", type=Path, help="Trusted epoch-end state directory from this trainer")
    p.add_argument("--save-state", action="store_true", help="Also save optimizer and RNG state each epoch")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=1e-4)
    # Fork additions. Defaults reproduce the original author's settings.
    p.add_argument("--rank", type=positive, default=32, help="LoRA rank, 1-512 (author verified 32)")
    p.add_argument("--alpha", type=float, help="LoRA alpha, defaults to --rank. Boost requires alpha == rank")
    p.add_argument(
        "--grad-accum",
        type=positive,
        default=1,
        help="Gradient accumulation steps. The real batch size stays 1 (author used 1)",
    )
    p.add_argument(
        "--save-every-n-steps",
        type=positive,
        help="Also save the LoRA every N updates. Optimizer state is still saved only at epoch ends",
    )
    p.add_argument(
        "--step-states",
        action="store_true",
        help="With --save-state, also keep the two latest step states so --resume works inside an epoch",
    )
    p.add_argument(
        "--no-latent-cache",
        action="store_true",
        help="Encode images with the VAE every step instead of caching latents (text outputs stay cached)",
    )
    p.add_argument(
        "--loader-workers",
        type=int,
        default=0,
        help="Data loader worker processes (author used 0)",
    )
    p.add_argument(
        "--max-steps",
        type=positive,
        help="Stop after this many updates (replaces --epochs), e.g. for a multi-GPU speed check",
    )
    p.add_argument(
        "--audit",
        type=positive,
        help="Measure this many updates, then exit without saving a LoRA. Default warmup is at most two updates.",
    )
    a = p.parse_args(argv)
    if a.alpha is None:
        a.alpha = float(a.rank)
    if a.rank > 512:
        p.error("--rank must be between 1 and 512")
    if not 0 < a.alpha < float("inf"):
        p.error("--alpha must be finite and positive")
    if a.mode == "boost" and a.alpha != a.rank:
        p.error("Boost requires --alpha equal to --rank (LoRA scale 1)")
    if a.ada_1k and (a.rank != 32 or a.alpha != 32 or a.grad_accum != 1):
        p.error("--ada-1k supports only rank/alpha 32 without gradient accumulation")
    if a.audit and (a.grad_accum != 1 or a.save_every_n_steps):
        p.error("--audit measures single updates. Use --grad-accum 1 and no step saves")
    if a.step_states and not (a.save_state and a.save_every_n_steps and a.grad_accum == 1):
        p.error("--step-states requires --save-state, --save-every-n-steps and --grad-accum 1")
    if a.loader_workers < 0:
        p.error("--loader-workers must be 0 or more")
    if a.ada_1k and (a.mode != "boost" or a.native_backward):
        p.error("--ada-1k requires --mode boost and custom backward")
    if a.audit_warmup is not None and (not a.audit or not 0 < a.audit_warmup < a.audit):
        p.error("--audit-warmup requires --audit with at least one warmup and one timed update")
    if not 0 < a.lr < float("inf") or a.audit and a.audit <= 0:
        p.error("Require a finite positive LR and at least one update if auditing")
    if not __debug__:
        p.error("Run Python without -O")
    size = world()[0]
    if size > 1 and (a.audit or a.ada_1k):
        p.error("--audit and --ada-1k run on one GPU. Use --max-steps for a multi-GPU speed check")
    if a.max_steps and a.resume:
        p.error("--max-steps is for short runs from scratch, not with --resume")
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


STEP_STATE = re.compile(r".+-step\d{8}-state")


def is_step_state(folder):
    """sd-scripts names mid-epoch states <name>-step00001234-state."""
    return STEP_STATE.fullmatch(Path(folder).name) is not None


def resume_position(folder, total):
    state = json.loads((folder / "train_state.json").read_text())
    epoch, step = state["current_epoch"], state["current_step"]
    if is_step_state(folder):
        # Saved during epoch `epoch` (1-based) after `step` updates in total.
        if type(epoch) is not int or type(step) is not int or not 0 < epoch <= total or step <= 0:
            raise ValueError("Expected a step state inside the total --epochs")
        return epoch, step
    if (
        type(epoch) is not int
        or type(step) is not int
        or not 0 < epoch < total
        or step <= 0
        or step % epoch
    ):
        raise ValueError("Expected a completed epoch boundary below the total --epochs")
    return epoch, step


def check_resume_world(folder, size):
    """Batches are split by the number of GPUs, so a state resumes only with the same number."""
    saved = json.loads((Path(folder) / "train_state.json").read_text()).get("world_size", 1)
    if saved != size:
        raise SystemExit(f"This state was saved with {saved} GPU(s). Resume with the same number")


def skip_resume(folder):
    """Resume by skipping finished batches (--initial_step) rather than by epoch.

    Step states need it. With several GPUs epoch states use it too: sd-scripts
    v0.12.2 divides the per-process batch count by the process count again when
    it turns --initial_epoch into a start epoch.
    """
    return is_step_state(folder) or world()[0] > 1


def record_cumulative_step(offset, output_dir, world_size=1):
    # sd-scripts v0.12.2 saves the step within this invocation when resuming.
    # Its own save-state pre-hook writes train_state.json before this one.
    # The number of GPUs is kept because it changes how batches are split.
    path = Path(output_dir) / "train_state.json"
    state = json.loads(path.read_text())
    state["current_step"] += offset
    state["world_size"] = world_size
    path.write_text(json.dumps(state))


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
        format(a.alpha, "g"),
        "--network_train_unet_only",
        "--learning_rate",
        str(a.lr),
        "--optimizer_type",
        "AdamW",
        "--lr_scheduler",
        "constant",
        "--gradient_checkpointing",
        "--vae_batch_size",
        "1",
        "--gradient_accumulation_steps",
        str(a.grad_accum),
        "--max_data_loader_n_workers",
        str(a.loader_workers),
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
    ]
    if a.max_steps:
        cmd += ["--max_train_steps", str(a.max_steps)]
    else:
        cmd += ["--max_train_epochs", str(a.epochs)]
    if world()[0] > 1:
        # Rank 0 alone writes LoRAs and states (about 14 GB at rank 512) while
        # the other ranks wait at the next gradient all-reduce.
        cmd += ["--ddp_timeout", "60"]
    if a.save_state:
        cmd += ["--save_state", "--save_state_on_train_end"]
    if a.save_every_n_steps:
        cmd += ["--save_every_n_steps", str(a.save_every_n_steps)]
    if a.step_states:
        # Keep the current and the previous step state only.
        cmd += ["--save_last_n_steps_state", str(a.save_every_n_steps)]
    if not a.no_latent_cache:
        cmd += ["--cache_latents_to_disk"]
    if a.loader_workers:
        cmd += ["--persistent_data_loader_workers"]
    if a.resume:
        epoch, step = resume_position(a.resume, a.epochs)
        if skip_resume(a.resume):
            # Skip exactly the batches the interrupted run already trained on.
            cmd += ["--resume", str(a.resume), "--initial_step", str(step), "--skip_until_initial_step"]
        else:
            cmd += ["--resume", str(a.resume), "--initial_epoch", str(epoch + 1)]
    if a.tokenizer:
        cmd += ["--tokenizer_cache_dir", str(a.tokenizer)]
    if a.mode != "stock":
        cmd += ["--moss_boost", "--moss_deterministic"]
    return cmd


def main():
    a = options()
    size, rank, local_rank = world()
    if size > 1:
        # One Triton cache per process: both compile the same kernels at start.
        base = os.environ.get("TRITON_CACHE_DIR", str(Path.home() / ".triton" / "cache"))
        os.environ["TRITON_CACHE_DIR"] = str(Path(base) / f"rank{local_rank}")
    if a.ada_1k:
        from rs_moss import ada
        ada.configure(os.environ)
    control = os.getenv("MOSS_STOCK_STREAM") == "1"
    if control and (a.mode != "stock" or not a.audit or a.native_backward or
                    os.getenv("MOSS_ROUTE") != "a" or os.getenv("MOSS_HOST") == "1"):
        raise ValueError("MOSS_STOCK_STREAM requires a stock audit, route a, no extra host hooks")
    dataset_check(a.dataset)
    if a.resume:
        resume_position(a.resume, a.epochs)
        if skip_resume(a.resume) and a.grad_accum != 1:
            raise SystemExit("Resuming a step state or on several GPUs requires --grad-accum 1")
        check_resume_world(a.resume, size)
    fast = a.mode != "stock"
    if not (RUNTIME / "revision").is_file() or (RUNTIME / "revision").read_text().strip() != COMMIT:
        raise SystemExit("Run python bootstrap.py first")
    if rank == 0 and a.output.exists() and (not a.output.is_dir() or any(a.output.iterdir())):
        raise SystemExit("Choose a new output directory to protect existing runs")
    if a.resume and not (a.resume / "train_state.json").is_file():
        raise SystemExit("Expected a saved Accelerate state directory")
    for item in [a.dit, a.text_encoder, a.vae, a.tokenizer]:
        if item is not None and not item.exists():
            raise SystemExit(f"Missing path {item}")
    if os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8") not in (":4096:8", ":16:8"):
        raise SystemExit("Use CUBLAS_WORKSPACE_CONFIG=:4096:8")
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    import torch

    if size > 1:
        # torchrun: every process sees the pod's GPUs and uses LOCAL_RANK. The
        # boost code works on the current device, so select it before anything
        # touches CUDA. Accelerate later picks the same device.
        if torch.cuda.device_count() <= local_rank:
            raise SystemExit(f"LOCAL_RANK {local_rank} has no GPU; check CUDA_VISIBLE_DEVICES")
        torch.cuda.set_device(local_rank)
        if not torch.cuda.is_bf16_supported():
            raise SystemExit("Select BF16 CUDA devices")
    elif torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise SystemExit("Select one BF16 CUDA device with CUDA_VISIBLE_DEVICES")
    if fast:
        import triton

        from rs_moss.compat import BOOST_REQUIREMENT, supports_boost
        from rs_moss.staging import available

        if not supports_boost(torch, triton):
            raise SystemExit(f"Boost requires {BOOST_REQUIREMENT}")
        if a.ada_1k:
            ada.check_device(torch)
        # Each process on this machine needs its own pinned host buffers.
        local_size = int(os.getenv("LOCAL_WORLD_SIZE", "1"))
        if available() < 28000 * 2**20 * local_size:
            raise SystemExit(f"Need at least {28000 * local_size} MiB available system RAM to start Boost")
    if a.audit or 'MOSS_LIMIT' in os.environ:
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, int(os.getenv("MOSS_LIMIT","13600")) * 2**20
                / torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory)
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
    if a.save_every_n_steps and not a.step_states:
        # Without --step-states only epoch-end states are kept. Skip mid-epoch
        # optimizer states, which are large at high rank, and keep the LoRA saves.
        train_network.checkpoint_io.save_and_remove_state_stepwise = lambda *args, **kwargs: None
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

    resumed_epoch, resumed_steps = resume_position(a.resume, a.epochs) if a.resume else (0, 0)
    mid_resume = bool(a.resume) and skip_resume(a.resume)
    # Updates finished before this run's global_step 0. sd-scripts restarts at 0
    # after an epoch-end resume, and at the position inside the epoch after a
    # step-state resume; the latter is corrected in on_step_start.
    step_offset = [resumed_steps]

    class Trainer(mt.MossImageNetworkTrainer):
        cycle = None
        offset_registered = False
        # True after a micro-batch started and before its forward/backward cycle was checked.
        pending = False

        def get_latents_caching_strategy(self, args):
            strategy = super().get_latents_caching_strategy(args)
            if tile_suffix:
                strategy.MOSS_IMAGE_LATENTS_NPZ_SUFFIX = tile_suffix
            return strategy

        def _save_model(self, *, steps, **kwargs):
            return super()._save_model(steps=steps + step_offset[0], **kwargs)

        def assert_extra_args(self, args, train_dataset_group, val_dataset_group):
            if val_dataset_group is not None:
                raise ValueError("Validation datasets are unsupported in this profile")
            return super().assert_extra_args(args, train_dataset_group, val_dataset_group)

        def on_step_start(
            self, args, accelerator, network, text_encoders, unet, batch, weight_dtype, is_train=True
        ):
            super().on_step_start(
                args, accelerator, network, text_encoders, unet, batch, weight_dtype, is_train
            )
            if self.cycle is not None and self.pending:
                # Gradient accumulation: the previous micro-batch has finished its
                # single forward/backward pair. Check and reset before the next one.
                self.cycle()
                self.pending = False
            if not self.offset_registered:
                if resumed_steps:
                    if accelerator._schedulers[0].scheduler.state_dict()["last_epoch"] != resumed_steps:
                        raise ValueError("Expected matching optimizer schedule and saved step")
                    # Batches per process per epoch (each GPU takes every size-th batch).
                    batches = int(self._metadata["ss_num_batches_per_epoch"])
                    if mid_resume:
                        if (resumed_steps - 1) // batches + 1 != resumed_epoch:
                            raise ValueError("Batch count changed since the step state was saved")
                        step_offset[0] = resumed_steps // batches * batches
                    else:
                        updates_per_epoch = math.ceil(batches / args.gradient_accumulation_steps)
                        if updates_per_epoch * (args.initial_epoch - 1) != resumed_steps:
                            raise ValueError("Batch count changed since epoch-end snapshot")
                handle = accelerator.register_save_state_pre_hook(
                    lambda models, weights, output_dir: record_cumulative_step(step_offset[0], output_dir, size)
                )
                stack.callback(handle.remove)
                if size > 1:
                    # Accelerate seeds every process alike, which would give both GPUs
                    # the same noise and timesteps. Seed each rank differently instead.
                    torch.manual_seed(a.seed * 1_000_003 + rank * 7_919 + resumed_steps)
                self.offset_registered = True
            if not fast and os.getenv("MOSS_HOST")=="1" and not getattr(self,"host_setup",False):
                from rs_moss.reference import host_inputs
                stack.enter_context(host_inputs(accelerator.unwrap_model(unet)))
                self.host_setup=True
            if control and self.cycle is None:
                from rs_moss.low_control import stock_stream
                self.cycle = stack.enter_context(stock_stream(accelerator.unwrap_model(unet)))
            if fast and self.cycle is None:
                if a.ada_1k:
                    from rs_moss.ada.single_pass import activate
                else:
                    from rs_moss.runtime import activate

                from rs_moss.guard import isolate_probes
                with isolate_probes():
                    self.cycle = stack.enter_context(
                        activate(accelerator.unwrap_model(unet), split=not a.native_backward)
                    )
            if self.cycle is not None:
                self.pending = True

        def log_step_time(self, global_step, every=50):
            """Print the mean wall time per update every `every` updates (saves included)."""
            now = time.perf_counter()
            last, self.last_update = getattr(self, "last_update", None), now
            if last is None:
                return
            times = self.__dict__.setdefault("update_times", [])
            times.append(now - last)
            if len(times) == every:
                print(
                    f"STEP_TIME update={global_step + step_offset[0]} "
                    f"mean={sum(times) / every:.2f}s over {every} updates, {size} GPU(s)",
                    flush=True,
                )
                times.clear()

        def sample_images(self, accelerator, args, epoch, global_step, *rest, **kw):
            # Called once per optimizer update. With accumulation the earlier
            # micro-batches were already checked in on_step_start.
            if epoch is None and accelerator.is_main_process:
                self.log_step_time(global_step)
            if self.cycle and epoch is None and self.pending:
                self.cycle()
                self.pending = False
                if os.getenv("MOSS_STATS") == "1" and accelerator.is_main_process:
                    # Cumulative high-water marks in normal training, including setup.
                    # Host RSS also counts file-backed pages and pinned buffers.
                    import resource
                    extra = dict(peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                                 peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                                 host_maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                    with (a.output / "stream.jsonl").open("a") as out:
                        print(json.dumps(dict(step=global_step, **extra, **self.cycle.stats)), file=out)
            return super().sample_images(accelerator, args, epoch, global_step, *rest, **kw)

    with ExitStack() as stack:
        if a.step_states or mid_resume:
            from rs_moss.epoch_order import epoch_order

            stack.enter_context(epoch_order(a.seed, resumed_steps, processes=size))
        if fast:
            from rs_moss.guard import guard_kernel_check
            stack.enter_context(guard_kernel_check(mt.moss_image_models.MossImage))
        if a.audit:
            from rs_moss.measure import audit

            audit(Trainer, args, a)
        else:
            Trainer().train(args)


if __name__ == "__main__":
    main()
