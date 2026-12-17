"""Validate the opt-in direct replay edge cases on a single GPU without a model."""
import json
import torch
from verify_qkv_storage import trial
from verify_qk_kernel import check
from rs_moss.ops import fused_norm as norm
from rs_moss.planes import Encoder
from rs_moss.qk_replay import Project


def gradients(n=191):
    """Nonzero BF16 LoRA branch and frozen projection, including both paths into y."""
    gen = torch.Generator(device='cuda').manual_seed(403)
    def sample(*shape):
        return torch.randn(*shape, device='cuda', generator=gen, dtype=torch.bfloat16)
    frozen = sample(3072,3072) / 64
    w, rope, dy = sample(128), sample(1,n,128), sample(1,n,24,128)
    y, down, up = inputs = tuple(x.requires_grad_() for x in (
        sample(1,n,3072), sample(32,3072)/64, sample(3072,32)/8))
    linear = torch.nn.functional.linear
    def delta():
        return linear(linear(y,down),up)
    base = linear(y,frozen)
    ref = norm.Fused.apply((base + delta()).view(1,n,24,128), w, None, None, rope)
    expected = torch.autograd.grad(ref, inputs, dy)
    enc = Encoder(base.nbytes, base.device)
    packet, layout = enc.finish(base.detach(),enc.start(base.detach()))
    assert layout is not None
    for data, meta in ((base.detach(), None), (packet,layout)):
        result = Project.apply(y.view_as(y), frozen, delta(), w, rope, data, meta)
        check(ref,result,'rotary')
        for name,a,b in zip(('input','down','up'),expected,torch.autograd.grad(result,inputs,dy),strict=True):
            check(a,b,name)
    try:
        Project.apply(y.view_as(y), frozen, delta(), w, rope, packet[:-1], layout)
    except ValueError:
        pass
    else:
        raise AssertionError('accepted incomplete compressed input')
    return dict(rows=n, ordinary=True, fused=True, invalid_size_rejected=True)


if __name__ == '__main__':
    if not __debug__ or torch.cuda.device_count()!=1:
        raise RuntimeError('requires assertions enabled and exactly one visible GPU')
    torch.use_deterministic_algorithms(True)
    g = gradients()
    checks = [trial(rows, kind, direct=d) for d in (False,True)
              for rows, kind in [(32414,'words'),(43691,'tail'),(32415,'raw')]]
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), gradients=g, checks=checks)))
