"""Check candidate dQ/dK/dV byte equality at the edges of a query stripe."""
import json

import torch

from rs_moss.det import Waves
from rs_moss.preflight import probe
from rs_moss.routing import variant


def verify():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select a single GPU with CUDA_VISIBLE_DEVICES")
    torch.use_deterministic_algorithms(True)
    # Fill temporary storage with NaNs to expose unwritten padding.
    torch.utils.deterministic.fill_uninitialized_memory = True
    kernel = Waves()
    boundary = variant(kernel, 32414, "shared").stripe
    checks = []
    rng = torch.cuda.get_rng_state()
    for n in (boundary - 1, boundary, boundary + 1, boundary + 33, boundary + 65):
        for mode in ("wide", "shared"):
            runner = variant(kernel, n, mode)
            row = probe(runner, n, False)
            checks.append(dict(mode=mode, stripe=runner.stripe, **row))
    if not torch.equal(torch.cuda.get_rng_state(), rng):
        raise RuntimeError("gradient verification consumed training RNG")
    return dict(gpu=torch.cuda.get_device_name(), splits=kernel.splits,
                boundary=boundary, checked=checks, cuda_rng_unchanged=True)


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
