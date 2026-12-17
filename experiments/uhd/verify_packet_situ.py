"""Check compressed BF16 SiTU and dense escape handling, including checkpoint replay."""
from collections import Counter
import json
from pathlib import Path
import sys
import torch
from torch.utils.checkpoint import checkpoint
sys.path.insert(0, str((Path(__file__).parent/".runtime/accelerated").resolve()))
from rs_moss.ops import packet_situ as op
from rs_moss.ops.packed import Packed


def check(x, grad, *, fallback=False, replay=False):
    hits = Counter()
    x.requires_grad_(True)
    def run(z):
        return op.activate(z, hits)
    ref = Packed.apply(x)
    expected, = torch.autograd.grad(ref, x, grad)
    y = checkpoint(run, x, use_reentrant=False) if replay else run(x)
    dx, = torch.autograd.grad(y, x, grad)
    for candidate, baseline in [(y, ref), (dx, expected)]:
        if not (candidate.shape == baseline.shape and
                torch.equal(candidate.view(torch.int16), baseline.view(torch.int16))):
            raise AssertionError(("bits", hits))
    if fallback:
        if not hits["situ_dense_fallback"] or hits["situ_direct_backward"]:
            raise AssertionError(("unexpected direct execution", hits))
    elif not (hits["situ_direct_forward"] == 1 + replay and hits["situ_direct_backward"] == 1):
        raise AssertionError(("packet not used", hits))
    return hits


def main():
    if torch.cuda.device_count() != 1:
        raise ValueError("select one GPU")
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(414)
    def sample(rows, cols=16384):
        return torch.randn(1, rows, cols, generator=gen, dtype=torch.bfloat16, device=device)
    data = []
    for rows in (1, 17, 257):
        x = sample(rows)
        dy = sample(rows)[:, :, ::2]
        data.append(check(x, dy, replay=rows != 1))
    x = torch.ones_like(sample(2))
    x[0,0,0] = -0.
    x[0,-1,-1] = 0
    data.append(check(x, sample(2,8192)))
    x = torch.zeros_like(sample(4))
    data.append(check(x, sample(4,8192)))
    x = torch.ones_like(sample(4))
    x[:, :, ::2] = 0
    data.append(check(x, sample(4,8192), fallback=True, replay=True))
    for x in (sample(2).float(), sample(2,8192), sample(4)[:,::2,:], sample(0)):
        try:
            op.activate(x, Counter())
        except ValueError:
            continue
        raise AssertionError("invalid input not rejected")
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), cases=data, rejected=4)))


if __name__ == "__main__":
    main()
