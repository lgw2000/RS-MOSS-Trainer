"""Opt-in, bounded audit of real optimizer updates in the same trainer."""

import hashlib
import json
import pickle
import random
import time

import numpy as np
import torch


def digest(tensors):
    h = hashlib.sha256()
    count = 0
    for tensor in tensors:
        t = tensor.detach().cpu().contiguous()
        if not torch.isfinite(t).all():
            raise FloatingPointError("non-finite training tensor")
        h.update(f"{tuple(t.shape)} {t.dtype} ".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().data)
        count += 1
    if not count:
        raise RuntimeError("empty comparison")
    return {"n": count, "sha256": h.hexdigest()}


def host():
    return hashlib.sha256(pickle.dumps((random.getstate(), np.random.get_state()))).hexdigest()


class Finished(Exception):
    """Unwind the trainer before another epoch or a final checkpoint."""


def audit(trainer, args, config):
    rows = []
    warm = 4
    total = config.audit
    args.save_every_n_epochs = None
    args.save_state = args.save_state_on_train_end = False
    report = dict(
        mode=config.mode,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        warmup=warm,
        steps=rows,
        rank=args.network_dim,
        alpha=args.network_alpha,
        optimizer=args.optimizer_type,
        swap=args.blocks_to_swap,
        deterministic=True,
        seed=config.seed,
        native_backward=config.native_backward,
    )

    class Measure(trainer):
        def on_step_start(
            self, args, accelerator, network, text_encoders, unet, batch, weight_dtype, is_train=True
        ):
            super().on_step_start(
                args, accelerator, network, text_encoders, unet, batch, weight_dtype, is_train
            )
            if not is_train or not torch.are_deterministic_algorithms_enabled():
                raise RuntimeError("expected deterministic training")
            if not rows:
                torch.cuda.reset_peak_memory_stats()
                old = accelerator.clip_grad_norm_

                def clip(*a, **kw):
                    n = old(*a, **kw)
                    self.norm = n.detach()
                    if len(rows) < warm or len(rows) + 1 == total:
                        self.grads = [p.grad.detach() for p in self.ps]
                    return n

                accelerator.clip_grad_norm_ = clip
            self.shape = list(batch["latents"].shape[-2:])
            self.norm = None
            torch.cuda.synchronize()
            self.t0 = time.perf_counter()
            if len(rows) == warm:
                self.begin = self.t0

        def process_batch(self, *a, **kw):
            loss = super().process_batch(*a, **kw)
            self.loss = loss.detach()
            if not torch.isfinite(self.loss).item():
                raise FloatingPointError("non-finite loss")
            return loss

        def sample_images(self, accelerator, args, epoch, global_step, *a, **kw):
            opt = accelerator._optimizers[0]
            if epoch == 0:
                self.ps = [p for g in opt.param_groups for p in g["params"] if p.requires_grad]
                report.update(
                    original=digest(self.ps),
                    rng_initial=digest([torch.get_rng_state(), torch.cuda.get_rng_state()]),
                    host_initial=host(),
                )
                return
            if epoch is not None:
                return
            if accelerator.optimizer_step_was_skipped or self.norm is None:
                raise RuntimeError("missing optimizer step or gradient norm")
            torch.cuda.synchronize()
            end = time.perf_counter()
            if self.cycle:
                self.cycle()
            step = accelerator._schedulers[0].scheduler.state_dict()["last_epoch"]
            row = dict(
                step=step,
                shape=self.shape,
                seconds=end - self.t0,
                output=digest([self.loss, self.norm]),
                lr=opt.param_groups[0]["lr"],
            )
            if len(rows) < warm or len(rows) + 1 == total:
                if len(opt.state) != len(self.ps) or not all(
                    s["step"].item() == step for s in opt.state.values()
                ):
                    raise RuntimeError("optimizer and scheduler disagree")
                row.update(
                    weights=digest(self.ps),
                    gradients=digest(self.grads),
                    adam=digest(
                        v
                        for p in self.ps
                        for k, v in sorted(opt.state[p].items())
                        if isinstance(v, torch.Tensor)
                    ),
                    rng=digest([torch.get_rng_state(), torch.cuda.get_rng_state()]),
                    host_rng=host(),
                )
                self.grads = None
            rows.append(row)
            print("STEP", step, round(row["seconds"], 4), flush=True)
            if len(rows) == total:
                report.update(
                    loop_seconds=end - self.begin,
                    mean=(end - self.begin) / (total - warm),
                    peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
                )
                if self.cycle:
                    report["kernels"] = dict(self.cycle.counters)
                path = config.output / "audit.json"
                with path.open("x") as f:
                    json.dump(report, f, indent=2, allow_nan=False)
                print("RESULT", path, report["mean"], report["peak_MiB"], flush=True)
                raise Finished

        def _save_model(self, *args, **kwargs):
            raise RuntimeError("Not enough updates for --audit. Increase --epochs.")

    try:
        Measure().train(args)
    except Finished:
        return
    raise RuntimeError("Not enough updates for --audit. Increase --epochs.")
