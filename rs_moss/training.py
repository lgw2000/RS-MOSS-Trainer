"""MOSS split backward. Reuse the original SDPA forward and cache."""
from contextlib import contextmanager, ExitStack
from types import FunctionType, SimpleNamespace
from functools import partial
import torch
from .det import scale
from .preflight import select

def _bind(fn, **overrides):
    bound = FunctionType(fn.__code__, dict(fn.__globals__, **overrides), fn.__name__, fn.__defaults__, fn.__closure__)
    bound.__kwdefaults__ = fn.__kwdefaults__
    return bound

def _proxy(module, **overrides):
    return SimpleNamespace(**dict(vars(module), **overrides))

def _aligned_native(t):
    """This ATen flash build can fault on a BF16 view offset by one element.
    A contiguous view can still have a nonzero storage offset, so force a copy.
    """
    if (t.is_cuda and t.dtype==torch.bfloat16 and t.layout==torch.strided
            and t.ndim==4 and t.stride(-1)==1 and
            (t.data_ptr()%16 or any(s%8 for s in t.stride()[:-1]))):
        return t.clone(memory_format=torch.contiguous_format)
    return t

def make_sdpa(hits,mode=3):
    if mode != 3:
        raise ValueError("unsupported kernel mode")
    kernel=select(hits)
    if kernel is None:
        def native(q,k,v,attn_mask=None,dropout_p=0.0):
            hits['fallback']+=1
            return torch.nn.functional.scaled_dot_product_attention(
                *map(_aligned_native,(q,k,v)),attn_mask=attn_mask,dropout_p=dropout_p)
        return native
    aten=torch.ops.aten
    class Split(torch.autograd.Function):
        @staticmethod
        def forward(ctx,q,k,v):
            out,lse,cq,ck,mq,mk,seed,offset,_ = aten._scaled_dot_product_flash_attention.default(q,k,v,scale=scale)
            # Fixed-length, no-dropout FA2 metadata for the native fallback.
            ctx.flash_meta = (cq,ck,mq,mk,seed,offset)
            ctx.save_for_backward(q,k,v,out,lse)
            return out
        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx,dy):
            q,k,v,out,lse=ctx.saved_tensors
            if not kernel.compatible(q,k,v,dy,out,lse):
                hits['fallback_bwd'] += 1
                cq,ck,mq,mk,seed,offset = ctx.flash_meta
                return aten._scaled_dot_product_flash_attention_backward.default(
                    _aligned_native(dy.resolve_neg().contiguous()),q,k,v,out,lse,cq,ck,mq,mk,0.,False,seed,offset,scale=scale)
            res=kernel(q,k,v,dy,out,lse,mode)
            hits['split_bwd']+=1
            if kernel.config is not None and len(kernel.config) == 9:
                hits['shared_bwd']+=1
                if kernel.inline:
                    hits["inline_bwd"]+=1
            hits['n_'+str(q.size(2))]+=1
            return res
    def sdpa(q,k,v,attn_mask=None,dropout_p=0.0):
        if (attn_mask is not None or dropout_p!=0. or not torch.are_deterministic_algorithms_enabled()
                or q.ndim!=4 or not q.is_cuda or kernel.device!=q.device or q.shape[:2]!=(1,24) or q.size(-1)!=128 or not 3900<=q.size(2)<=4352
                or not all(kernel.valid_operand(t,q.size(2),q.device) for t in (q,k,v))
                or torch._fused_sdp_choice(q,k,v) != torch.nn.attention.SDPBackend.FLASH_ATTENTION.value):
            hits['fallback']+=1
            q,k,v=(_aligned_native(x) for x in (q,k,v))
            return torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=attn_mask,dropout_p=dropout_p)
        return Split.apply(q,k,v)
    return sdpa

@contextmanager
def activate(model,hits,mode):
    from .ops import packed
    sdpa=make_sdpa(hits,mode)
    # Only the 42 instrumented blocks see our private SDPA. Keep the original torch
    # module, refiner paths and trainer installations untouched.
    functional=_proxy(torch.nn.functional, scaled_dot_product_attention=sdpa)
    local=_proxy(torch, nn=_proxy(torch.nn, functional=functional))
    attention=_bind(packed.mm.attention,torch=local)
    forward=_bind(packed.block_forward,mm=_proxy(packed.mm,attention=attention))
    with ExitStack() as stack:
        for block in model.layers:
            prev=block._forward
            assert prev.func is packed.block_forward
            stack.callback(setattr,block,'_forward',prev)
            block._forward=partial(forward,*prev.args,**prev.keywords)
        yield
