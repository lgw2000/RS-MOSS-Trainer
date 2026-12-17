"""Isolate the 4K no-tile peak. No stock whole-frame retry on a 16 GiB card."""
import sys, json, hashlib, time
from pathlib import Path
import os
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(".runtime/stock").resolve()))
from library import flux2_vae
from rs_moss import cache

@torch.no_grad()
def run(path):
    assert torch.cuda.device_count() == 1
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(0.89)
    vae = flux2_vae.load_flux2_vae(path,torch.float32,"cpu").eval().to("cuda")
    cache.install(flux2_vae)
    report = {"gpu":torch.cuda.get_device_name(),"size":[3840,2160],"runs":[]}
    for name in ("Altai","Coast"):
        with Image.open(Path(os.getenv("MOSS_RUNS", "runs"))/"square"/(name+".png")) as source:
            arr = np.array(source.convert("RGB").resize((3840,2160), Image.Resampling.LANCZOS))
        x = torch.from_numpy(arr).permute(2,0,1).unsqueeze(0).contiguous().to("cuda",torch.float32)/127.5-1.
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        z=vae.encode(x)
        torch.cuda.synchronize()
        stats=dict(name=name,seconds=time.perf_counter()-start,peak_MiB=torch.cuda.max_memory_allocated()/2**20)
        assert z.shape == (1,32,270,480) and torch.isfinite(z).all()
        stats["hash"]=hashlib.sha256(z.contiguous().cpu().numpy().tobytes()).hexdigest()
        report["runs"].append(stats)
        print(stats,flush=True)
        del z,x
    Path("results/verify_full.json").write_text(json.dumps(report,indent=2))

if __name__=="__main__":
    run(sys.argv[1])
