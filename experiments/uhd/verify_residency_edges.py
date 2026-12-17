"""Exercise the real two-slot CUDA ring with varying checkpoint budgets."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch.utils.checkpoint import checkpoint

from compare import require
from rs_moss.budget import ROW_BYTES
from rs_moss.residency import Residency
from rs_moss.transfer import Weights


def main():
    require(os.getenv("CUBLAS_WORKSPACE_CONFIG") == ":4096:8" and torch.cuda.device_count() == 1,
            "isolate one CUDA device and set the deterministic workspace")
    sys.path.insert(0, str(Path(__file__).resolve().parent / ".runtime/accelerated"))
    from library.custom_offloading_utils import LoRAStreamOffloader
    os.environ["MOSS_CODEC"] = "tile128"
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(337)
    device = torch.device("cuda", 0)
    blocks = [torch.nn.Linear(512, 512, bias=False, dtype=torch.bfloat16).requires_grad_(False)
              for _ in range(12)]
    ref = [b.weight.detach().clone().to(device) for b in blocks]
    off = LoRAStreamOffloader("tiny", blocks, len(blocks), len(blocks), True, device)
    off.prepare_block_devices_before_forward(blocks)
    w = Weights(SimpleNamespace(offloader=off), "b")
    r = w.residency = Residency(w, 3, 2)
    w.engine.submit = w.submit
    pages = SimpleNamespace(main=r.main, size=256 * ROW_BYTES, workspace=1, hits={"verified_256":2})
    cap = 2048 << 20
    try:
        for gpu, forward, backward in [(3,0,0), (3,3,2), (0,0,0), (3,0,2), (3,3,2)]:
            pages.gpu, pages.host_blocks = gpu, len(blocks) - gpu
            w.start(pages, "b")
            r.begin(pages, cap, cap)
            x = torch.randn(32, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
            z = x.detach().clone().requires_grad_()
            y, expected = x, z
            for i, block in enumerate(blocks):
                off.wait_for_block(i)
                y = checkpoint(block, y, use_reentrant=False)
                off.submit_move_blocks_forward(blocks, i)
                expected = torch.nn.functional.linear(expected, ref[i])
            grad = torch.randn_like(y)
            y.backward(grad)
            expected.backward(grad)
            r.finish()
            for actual, wanted in ((y, expected), (x.grad, z.grad)):
                require(torch.isfinite(actual).all() and torch.equal(
                    actual.view(torch.int16), wanted.view(torch.int16)), "replayed tensor changed")
            require((len(r.stats["hits_forward"]), len(r.stats["hits_backward"])) ==
                    (forward, backward) and w.row["w_calls"] == 20 - forward - backward,
                    "unexpected reuse or eviction")
        master = off.cpu_master[2][0]
        master.add_(1)
        try:
            r.begin(pages, cap, cap)
        except RuntimeError as exc:
            require("master parameter changed" in str(exc), str(exc))
        else:
            raise AssertionError("changed parameter was reused")
    finally:
        w.engine.sync()
        w.engine.submit = w.old
        r.close()
    require(not r.cache and off.in_slot == [0,1], "ring not restored")
    print(torch.cuda.get_device_name(), "5 exact forward/backward pairs, eviction and mutation OK")


if __name__ == "__main__":
    main()
