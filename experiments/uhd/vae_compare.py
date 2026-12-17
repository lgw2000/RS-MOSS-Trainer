"""Compare the separate cache variants on the same source and crop. No model loads."""
from pathlib import Path
import os
import hashlib,json
import numpy as np

base=Path(os.getenv("MOSS_RUNS", "runs")).resolve()
def sha(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def compare():
    rows=[]
    for size in ('square','uhd'):
        for name in ('Altai','Coast'):
            full,tile=(base/(size+s) for s in ('','_tiled'))
            for suffix in ('.png','.txt','_moss_te.npz'):
                assert sha(full/(name+suffix))==sha(tile/(name+suffix))
            mid=next(full.glob(name+'_*_moss.npz')).name
            # Legacy files exist only inside dedicated tiled experiment directories.
            tiled_path = tile/mid.replace('_moss.npz', '_mosstilev1t1280o192.npz')
            if not tiled_path.exists():
                tiled_path = tile/mid
            with np.load(full/mid) as a,np.load(tiled_path) as b:
                assert set(a)==set(b)
                key,=[k for k in a if k.startswith('latents_')]
                for k in set(a)-{key}:
                    assert np.array_equal(a[k],b[k])
                x=a[key].astype(np.float64)
                y=b[key].astype(np.float64)
                assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
                delta=x-y
                rows.append(dict(size=size,scene=name,shape=x.shape,full=sha(full/mid),tiled=sha(tiled_path),
                                 te=sha(tile/(name+'_moss_te.npz')),
                                 mae=np.abs(delta).mean(),rmse=np.square(delta).mean()**.5,
                                 equal=bool((delta==0).all()),cosine=(x*y).sum()/(np.square(x).sum()*np.square(y).sum())**.5))
    return rows

if __name__=='__main__':
    rows=compare()
    Path('results/vae.json').write_text(json.dumps(rows,indent=2)+'\n')
    for r in rows: print(r['size'],r['scene'],r['mae'],r['cosine'])
