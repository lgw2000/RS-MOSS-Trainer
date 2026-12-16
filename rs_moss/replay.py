"""Experimental MOSS block schedule for a single backward per forward.
Use the unmodified v4 kernels and projections. All overrides are instance-local.
"""
from contextlib import contextmanager, ExitStack, nullcontext
from functools import partial

import torch
from torch.utils.checkpoint import checkpoint, CheckpointPolicy, create_selective_checkpoint_contexts
from .ops import adapter, epilogue
from networks.lora_generic import LoRAModule


def split_tail(layer, original, x, residual_pair=None):
    # The gate is frozen. Apply it immediately outside checkpoint(), but inside
    # block.forward, so the offloader's backward boundary remains unchanged.
    if residual_pair is None:
        return original(x)
    owner = original.args[1].__self__
    if not (owner.training and layer.training and torch.is_grad_enabled()
            and x.dtype == layer.weight.dtype == torch.bfloat16
            and not layer.weight.requires_grad and not residual_pair[1].requires_grad):
        raise ValueError("expected frozen BF16 MOSS FFN and gate")
    delta = owner.lora_up(owner.lora_down(x))
    if delta.dtype != torch.bfloat16:
        raise ValueError("BF16 LoRA required")
    # The only remaining backward input of the base linear is its fixed weight.
    # With early stop, replay ends before the actual matrix multiplication.
    base = owner.org_forward(x)
    return residual_pair[0], base, delta


def contexts(hits, block, store):
    # Only save the frozen attention output projection. Matching the live
    # parameter's pointer also works for blocks bound to the two-slot H2D ring.
    # No weight (or reference to a stale ring slot) is retained here.
    def policy(ctx, op, *args, **kwargs):
        if op is torch.ops.aten._scaled_dot_product_flash_attention.default:
            if not ctx.is_recompute:
                hits['flash_save'] += 1
            return CheckpointPolicy.MUST_SAVE
        if op is torch.ops.aten.mm.default:
            rhs = args[1]
            if rhs.shape == (3072, 3072) and rhs.data_ptr() == block.proj.o.weight.data_ptr():
                if not ctx.is_recompute:
                    hits['out_save'] += 1
                return CheckpointPolicy.MUST_SAVE
            if store is not None and store.keep(rhs, ctx.op_output):
                if not ctx.is_recompute:
                    hits['host_save'] += 1
                return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE
    return create_selective_checkpoint_contexts(policy)


def cached(i, hits, store, block, original, x, rope, modulation, attn_params):
    if not (block.training and torch.is_grad_enabled() and block.gradient_checkpointing):
        raise RuntimeError("tested with checkpointed training only")
    with store.hooks(i, x) if store is not None else nullcontext():
        skip, base, delta = checkpoint(
            block._forward, x, rope, modulation, attn_params, use_reentrant=False,
            context_fn=partial(contexts, hits, block, store), early_stop=True,
            respect_saved_tensors_hooks=store is not None)
    y = epilogue.residual(skip, base, modulation[:, 5], hits, delta)
    if store is not None:
        store.finish(i, y)
    return y


@contextmanager
def run(model, factory):
    with adapter.run(model) as hits, ExitStack() as stack:
        store = factory(model.device, hits, 'host')
        stack.callback(store.close)
        for i, block in enumerate(model.layers):
            layer = block.proj.ffn_down
            if not (getattr(layer.forward, 'rs_epilogue', False)
                    and not layer._forward_hooks and not layer._backward_hooks
                    and not layer._forward_pre_hooks and layer.bias is None):
                raise ValueError("unsupported FFN output projection")
            owner = layer.forward.args[1].__self__
            if not (type(owner) is LoRAModule and owner.scale == owner.multiplier == 1
                    and owner.dropout is owner.module_dropout is owner.rank_dropout is None
                    and owner.lora_down.out_features == 32):
                raise ValueError("requires rank=alpha=32, multiplier=1, no dropout")
            adapter._override(stack, layer, split_tail)
            layer.forward.rs_epilogue = True
            adapter._override(stack, block, partial(cached, i, hits, store))
        yield hits
