"""Independent GPU checks for the low-peak encoder and BF16 packets, offline only."""
import hashlib
import json
from pathlib import Path
import os
import sys
import time

import numpy as np
from PIL import Image
import torch

sys.path.insert(0,str(Path('.runtime/stock').resolve()))
from library import flux2_vae
from rs_moss import tiled, cache
from rs_moss.planes import Encoder, raw, restore

@torch.no_grad()
def packets():
    rng=torch.Generator(device="cuda").manual_seed(59)
    nmax=32415
    enc=Encoder(nmax*6144,'cuda')
    lines=[]
    def exercise(x,kind):
        original=raw(x)
        data, layout=enc.finish(x,enc.start(x))
        host=torch.empty(data.numel(),dtype=torch.uint8,pin_memory=True)
        host.copy_(data)
        output=torch.empty_like(x)
        packet=torch.empty_like(data)
        packet.copy_(host,non_blocking=True)
        restore(packet,layout,output)
        if not torch.equal(raw(output),original):
            raise RuntimeError("codec bytes differ")
        lines.append(dict(kind=kind,bytes=x.nbytes,sent=packet.numel(),packed=bool(layout),equal=True))
    for n in (16398,16399,32414,32415):
        x=torch.randn((n,3072),device="cuda",dtype=torch.bfloat16,generator=rng)
        exercise(x,'normal-'+str(n))
        del x
    # All bit patterns including NaNs, subnormals, and signed zero, in sparse escape positions.
    x=torch.ones((65536,256),dtype=torch.bfloat16,device='cuda')
    x.view(torch.int16)[:,0]=torch.arange(-32768,32768,device="cuda",dtype=torch.int32).short()
    exercise(x,'all words')
    exercise(torch.randint(-32768,32768,(65536,256),dtype=torch.int16,device='cuda',generator=rng).view(torch.bfloat16),'raw fallback')
    assert all(r['packed'] for r in lines[:-1]) and not lines[-1]['packed']
    return lines

@torch.no_grad()
def vae_test(path):
    vae=flux2_vae.load_flux2_vae(path,torch.float32,'cpu').eval().to('cuda')
    original=flux2_vae.Encoder.forward,flux2_vae.swish
    def run(x,mode,kind):
        flux2_vae.Encoder.forward,flux2_vae.swish=original
        if mode=='last':
            cache.install(flux2_vae)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter()
        z=vae.encode(x) if kind=='whole' else tiled.tiled(vae.encode,x)
        torch.cuda.synchronize()
        stats=dict(seconds=time.perf_counter()-t,peak_MiB=torch.cuda.max_memory_allocated()/2**20)
        a=z.contiguous().cpu().numpy()
        stats['hash']=hashlib.sha256(a.tobytes()).hexdigest()
        assert np.isfinite(a).all()
        return stats
    lines=[]
    try:
        for w,h,kind in [(2048,2048,'whole'),(2048,2048,'tile'),(3840,2160,'tile')]:
            with Image.open(Path(os.getenv("MOSS_RUNS", "runs"))/"square"/"Altai.png") as src:
                image=np.array(src.convert("RGB").resize((w,h),Image.Resampling.LANCZOS))
            x=torch.from_numpy(image).permute(2,0,1).unsqueeze(0).contiguous().to('cuda',torch.float32)/127.5-1.
            row=dict(w=w,h=h,kind=kind)
            for mode in ['stock','last']:
                row[mode]=run(x,mode,kind)
            row['equal']=row['stock']['hash']==row['last']['hash']
            lines.append(row)
            print(row,flush=True)
            del x
    finally:
        flux2_vae.Encoder.forward,flux2_vae.swish=original
    return lines

if __name__=='__main__':
    assert torch.cuda.device_count()==1
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(0.89)
    path=Path('results/verify_device.json')
    report={'gpu':torch.cuda.get_device_name(),'packets':packets()}
    path.write_text(json.dumps(report,indent=2))
    torch.cuda.empty_cache()
    report['vae']=vae_test(sys.argv[1])
    path.write_text(json.dumps(report,indent=2))
    assert all(v['equal'] for v in report['vae'])
