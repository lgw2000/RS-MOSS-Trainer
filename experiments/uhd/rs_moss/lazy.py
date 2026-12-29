"""Opt-in LOSSY attention backward: dense forward, sampled query blocks (after arXiv 2610.31911).

One block is one 64-row query tile of the FlashAttention backward. Every head ranks its
blocks by the norm of the incoming output gradient dy. Blocks which are not kept are never
loaded or multiplied. The result equals the dense kernel fed with w*dy, where w is 0 on the
skipped blocks. w is a power of two, so scaling BF16 dy and the FP32 dot product is exact.
"""
from collections import Counter
import ctypes as ct
from dataclasses import dataclass
import hashlib
from time import perf_counter

import numpy as np
import torch
import triton
import triton.language as tl

from .det import check, scale
from .policy import Unsupported, shared_width

BLOCK = 64
NAMES = {"MOSS_LAZY_KEEP", "MOSS_LAZY_BUDGET", "MOSS_LAZY_TAIL"}
FLOOR = 2.0**-20  # smallest sampling probability, hence the largest weight is 2**20


@dataclass(frozen=True)
class Options:
    keep: float = 1.0
    budget: float = 0.0
    rule: str = "sample"  # "topk" is biased. Only for checks and comparisons.
    tail: int = 0


@dataclass
class Plan:
    blocks: np.ndarray  # int32 [heads, blocks], the first counts[h] entries, last block first
    weights: np.ndarray  # float32, same positions
    counts: np.ndarray  # int32 [heads]
    dropped: float  # share of the squared dy norm in blocks with weight zero


def options(env):
    """None unless requested. The dense code path is untouched in that case."""
    given = {key for key in env if key.startswith("MOSS_LAZY_")}
    if given - NAMES:
        raise ValueError(f"unknown {sorted(given - NAMES)}, expected {sorted(NAMES)}")
    keep = float(env.get("MOSS_LAZY_KEEP", "1"))
    budget = float(env.get("MOSS_LAZY_BUDGET", "0"))
    tail = int(env.get("MOSS_LAZY_TAIL", "0"))
    if not 0 < keep <= 1 or not 0 <= budget < 1 or tail < 0:
        raise ValueError("require 0 < MOSS_LAZY_KEEP <= 1, 0 <= MOSS_LAZY_BUDGET < 1 and MOSS_LAZY_TAIL >= 0")
    if keep < 1 and budget > 0:
        raise ValueError("set either MOSS_LAZY_KEEP or MOSS_LAZY_BUDGET")
    if keep == 1 and not budget:
        if given:
            print("MOSS_LAZY_* leaves the exact backward in use: set KEEP below 1 or BUDGET above 0", flush=True)
        return None
    return Options(keep, budget, tail=tail)


def _round_up(x):
    """Smallest power of two >= x, limited to [FLOOR, 1]. Zero stays zero."""
    m, e = np.frexp(x)
    q = np.ldexp(1.0, np.where(m == 0.5, e - 1, e))
    return np.where(x > 0, np.clip(q, FLOOR, 1.0), 0.0)


def _probabilities(c, target):
    """q = min(1, lambda*c) as in the paper, rounded up to powers of two. sum(q) <= target."""
    positive = c > 0
    target = np.minimum(target, positive.sum(1))
    top = 2.0 / np.where(positive, c, np.inf).min(1, initial=np.inf, keepdims=True)
    top = np.where(np.isfinite(top) & (top > 0), top, 1.0)
    full = _round_up(top * c).sum(1) <= target
    lo, hi = top * 2.0**-160, top  # covers the FP32 range of the scores
    for _ in range(48):
        mid = np.sqrt(lo * hi)
        fits = (_round_up(mid * c).sum(1) <= target)[:, None]
        lo, hi = np.where(fits, mid, lo), np.where(fits, hi, mid)
    return _round_up(np.where(full[:, None], top, lo) * c)


def _uniform(key, shape):
    """Counter-free random numbers derived from the scores. Never touches a training RNG.
    The same dy gives the same draw after a resume. Independent of library versions."""
    raw = hashlib.shake_128(b"rs-moss-lazy" + key).digest(4 * shape[0] * shape[1])
    return np.frombuffer(raw, dtype="<u4").reshape(shape) / 2.0**32


def select(energy, n, opt):
    """Choose blocks from squared norms [heads, blocks]. None means: run the dense backward.

    A NaN or Inf in dy (or in the dot product of dy with the output) is never ranked. It
    sends the entire call to the dense kernel, which propagates it exactly as before.
    """
    raw = np.ascontiguousarray(energy)
    e = raw.astype(np.float64)
    heads, count = e.shape
    if not np.isfinite(e).all():
        return None
    index = np.arange(count)
    pinned = (index + 1) * BLOCK > n - opt.tail if opt.tail else np.zeros(count, bool)
    total = e.sum(1)
    # Highest energy first, then the lower block index. Pinned blocks precede all others.
    order = np.stack([np.lexsort((index, -row, ~pinned)) for row in e])
    if opt.budget:
        ranked = np.take_along_axis(e, order, 1)
        discarded = np.cumsum(ranked[:, ::-1], 1)
        target = count - (discarded <= opt.budget * total[:, None]).sum(1)
    else:
        target = np.full(heads, int(np.ceil(opt.keep * count)))
    target = np.maximum(target, max(1, pinned.sum()))
    if opt.rule == "topk":
        kept = np.zeros(e.shape, bool)
        np.put_along_axis(kept, order, index[None] < target[:, None], 1)
        w = kept.astype(np.float64)
    else:
        q = _probabilities(np.where(pinned, 0, np.sqrt(e)), target - pinned.sum())
        q[:, pinned] = 1.0
        u = _uniform(np.int64(n).tobytes() + raw.tobytes(), e.shape)
        w = np.where(u < q, 1 / np.where(q > 0, q, 1), 0.0)
    w[e == 0] = 0  # exact: a zero dy block contributes only zeros
    counts = (w > 0).sum(1)
    # Stable: kept blocks first, in the last-to-first order of the dense accumulation.
    blocks = np.argsort(np.where(w > 0, count - 1 - index, count), axis=1, kind="stable")
    dropped = float(e[w == 0].sum() / total.sum()) if total.sum() else 0.0
    return Plan(blocks.astype(np.int32), np.take_along_axis(w, blocks, 1).astype(np.float32),
                counts.astype(np.int32), dropped)


@triton.jit
def _energy(DY,Dot,Out,n,nr,nt,gh,gt,B:tl.constexpr):
    b=tl.program_id(0)
    h=tl.program_id(1)
    m=b*B+tl.arange(0,B)
    d=tl.arange(0,128)
    x=tl.load(DY+h*gh+m[:,None]*gt+d[None,:],m[:,None]<n,other=0.).to(tl.float32)
    z=tl.load(Dot+h*nr+m,m<n,other=0.)
    # 2**40 keeps squares of ordinary diffusion gradients far from underflow. Whatever
    # still leaves the FP32 range becomes NaN or Inf, i.e. dense, rather than "zero".
    y=x*1099511627776.
    s=tl.sum(tl.sum(y*y,1),0)
    peak=tl.max(tl.max(tl.abs(x),1),0)
    # z covers NaN in the attention output where dy is zero. z-z is 0 for finite values.
    bad=tl.sum(z-z,0)
    tl.store(Out+h*nt+b,tl.where((s==0.)&(peak>0.),float("nan"),s+bad))


# The launch bounds change with every selection. Do not compile again for their alignment.
@triton.jit(do_not_specialize=("start","lo","hi"))
def _lazy_kv(Q,K,V,DY,L,Dot,DK,DV,DS,State,Blocks,Weights,Counts,n,nr,nt,start,lo,hi,width,
             qh,qt,kh,kt,vh,vt,gh,gt,B:tl.constexpr,M:tl.constexpr,SCALE:tl.constexpr,
             STRIPED:tl.constexpr,WEIGHTED:tl.constexpr):
    # shared._dkv_ds with a list of query tiles in place of the full descending range.
    hh=tl.program_id(1)
    h=start+hh
    count=tl.load(Counts+h)
    r=tl.program_id(0)*B+tl.arange(0,B)
    d=tl.arange(0,128)
    k=tl.load(K+h*kh+r[:,None]*kt+d[None,:],r[:,None]<n,other=0.)
    v=tl.load(V+h*vh+r[:,None]*vt+d[None,:],r[:,None]<n,other=0.)
    if STRIPED and lo>0:
        idx=r[:,None]*128+d[None,:]
        dk=tl.load(State+idx)
        dv=tl.load(State+nr*128+idx)
    else:
        dk=tl.full((B,128),0.,tl.float32)
        dv=tl.full((B,128),0.,tl.float32)
    for it in range(lo*(64//M),tl.minimum(hi,count)*(64//M)):
        slot=h*nt+it//(64//M)
        u=it*M-lo*64+tl.arange(0,M)
        m=tl.load(Blocks+slot)*64+(it%(64//M))*M+tl.arange(0,M)
        q=tl.load(Q+h*qh+m[:,None]*qt+d[None,:],m[:,None]<n,other=0.)
        dy=tl.load(DY+h*gh+m[:,None]*gt+d[None,:],m[:,None]<n,other=0.)
        l=tl.load(L+h*n+m,m<n,other=float("inf"))*1.4426950408889634
        z=tl.load(Dot+h*nr+m,m<n,other=0.)
        if WEIGHTED:
            w=tl.load(Weights+slot)
            dy=(dy.to(tl.float32)*w).to(tl.bfloat16)
            z=z*w
        p=tl.exp2(tl.dot(k,tl.trans(q))*SCALE-l[None,:])
        dp=tl.dot(v,tl.trans(dy))
        ds=tl.where(r[:,None]<n,p*(dp-z[None,:]),0.).to(tl.bfloat16)
        dv=tl.dot(p.to(tl.bfloat16),dy,dv)
        dk=tl.dot(ds,q,dk)
        tl.store(DS+(hh*width+u[None,:])*nr+r[:,None],ds)
    if STRIPED and hi<count:
        idx=r[:,None]*128+d[None,:]
        tl.store(State+idx,dk)
        tl.store(State+nr*128+idx,dv)
        return
    idx=r[:,None]*3072+h*128+d[None,:]
    tl.store(DK+idx,dk*0.0883883461356163,r[:,None]<n)
    tl.store(DV+idx,dv,r[:,None]<n)


@triton.jit(do_not_specialize=("start","lo"))
def _lazy_q(DS,K,Out,Blocks,Counts,n,nr,nt,start,lo,width,kh,kt,B:tl.constexpr,SPLITS:tl.constexpr):
    # fused._q2 for the kept rows only. The caller clears Out for all other rows.
    tl.static_assert(B==32 or B==64)
    hh=tl.program_id(1)
    h=start+hh
    first=tl.program_id(0)*B
    slot=lo+first//64
    if slot>=tl.load(Counts+h):
        return
    u=first+tl.arange(0,B)
    d=tl.arange(0,128)
    total=tl.full((B,128),0.,tl.float32)
    for s in tl.static_range(SPLITS):
        acc=tl.full((B,128),0.,tl.float32)
        for j in range(s*64,n,64*SPLITS):
            r=j+tl.arange(0,64)
            k=tl.load(K+h*kh+r[:,None]*kt+d[None,:],r[:,None]<n,other=0.)
            ds=tl.load(DS+(hh*width+u[:,None])*nr+r[None,:])
            tmp=tl.dot(ds,k)
            acc=tl.inline_asm_elementwise('add.rn.ftz.f32 $0, $1, $2;',constraints='=f,f,f',
                                        args=[acc,tmp],dtype=tl.float32,is_pure=True,pack=1)
        total=tl.inline_asm_elementwise('add.rn.ftz.f32 $0, $1, $2;',constraints='=f,f,f',
                                      args=[total,acc],dtype=tl.float32,is_pure=True,pack=1)
    m=tl.load(Blocks+h*nt+slot)*64+first%64+tl.arange(0,B)
    tl.store(Out+m[:,None]*3072+h*128+d[None,:],total*0.0883883461356163,m[:,None]<n)


def energy(dy,dot,n,nr):
    nt=triton.cdiv(n,BLOCK)
    out=torch.empty((24,nt),device=dy.device,dtype=torch.float32)
    _energy[(nt,24)](dy,dot,out,n,nr,nt,*dy.stride()[1:3],BLOCK,num_warps=4)
    return out


def group_size(width,nr):
    """Independent heads in flight for short sequences, within 160 MiB of dS."""
    return next((g for g in (8,4,2) if g*width*nr*2<=160*2**20),1)


def variant(plan,limit):
    """The _lazy_kv specialization this plan runs: striped, weighted."""
    return max(1,int(plan.counts.max()))*BLOCK>limit//BLOCK*BLOCK,bool((plan.weights>1).any())


def backward(q,k,v,dy,l,dot,out,n,nr,plan,splits,limit):
    """Write dQ, dK, dV for the listed blocks. limit bounds the dS rows per pass."""
    nt=triton.cdiv(n,BLOCK)
    most=int(plan.counts.max())
    step=max(1,min(most,limit//BLOCK))
    width=step*BLOCK
    group=group_size(width,nr) if step>=most else 1
    if limit<BLOCK or group*width*nr>=2**31:
        raise Unsupported("no space for a query block")
    out[0].zero_()
    ds=torch.empty((group,width,nr),device=q.device,dtype=q.dtype)
    state=torch.empty((2,nr,128),device=q.device,dtype=torch.float32) if step<most else None
    blocks,weights,counts=(torch.from_numpy(x).to(q.device) for x in (plan.blocks,plan.weights,plan.counts))
    _,weighted=variant(plan,limit)
    strides=[s for t in (q,k,v,dy) for s in t.stride()[1:3]]
    keys=triton.cdiv(nt*BLOCK,32)
    for start in range(0,24,group):
        own=int(plan.counts[start:start+group].max())
        # An empty head still needs one pass to write zero dK and dV.
        for lo in range(0,max(own,1),step):
            hi=min(own,lo+step)
            _lazy_kv[(keys,group)](q,k,v,dy,l,dot,*out[1:],ds,state,blocks,weights,counts,
                n,nr,nt,start,lo,hi,width,*strides,32,32,0.127517431974411,state is not None,weighted,
                enable_fp_fusion=False,num_warps=4,num_stages=2)
            if hi>lo:
                _lazy_q[(hi-lo,group)](ds,k,out[0],blocks,counts,n,nr,nt,start,lo,width,
                    *k.stride()[1:3],64,splits,enable_fp_fusion=False,num_warps=4,num_stages=3)
    return out


class Lazy:
    """Runner with the call signature of det.Waves. dense is the verified exact runner."""
    config=None
    inline=False
    stripe=0

    def __init__(self,kernel,dense,opt,hits):
        self.kernel,self.dense,self.opt,self.hits=kernel,dense,opt,hits
        self.verified=set()

    def limit(self,n):
        return shared_width(n,self.kernel.splits)

    def product(self,q,k,v,dy,o,lse):
        """FlashAttention's softmax dot product. Mode 4 reads dy, o and writes dot."""
        n=q.shape[2]
        dot=torch.empty((24,(n+127)//128*128),device=q.device,dtype=torch.float32)
        values=(q,k,v,dy,o,lse,None,None,None,None,dot)
        ptrs=(ct.c_void_p*len(values))(*(0 if t is None else t.data_ptr() for t in values))
        strides=(ct.c_longlong*18)(*(s for t in values[:6] for s in t.stride()[1:3]))
        check(self.kernel.mod.bwd(ptrs,strides,n,scale,4,torch.cuda.current_stream().cuda_stream))
        return dot

    def __call__(self,q,k,v,dy,o,lse,mode=3,*,plan=None):
        if mode!=3 or not self.kernel.compatible(q,k,v,dy,o,lse):
            raise ValueError([(t.shape,t.stride(),t.dtype) for t in (q,k,v,dy,o,lse)])
        n=q.shape[2]
        dot=self.product(q,k,v,dy,o,lse)
        nr=dot.shape[1]
        if plan is None:
            # One small synchronizing copy. The launch sizes depend on the selection.
            plan=select(energy(dy,dot,n,nr).cpu().numpy(),n,self.opt)
            if plan is None or variant(plan,self.limit(n)) not in self.verified:
                self.hits["lazy_nonfinite" if plan is None else "lazy_unverified"]+=1
                del dot
                return self.dense(q,k,v,dy,o,lse,mode)
            self.hits["lazy_bwd"]+=1
            self.hits["lazy_blocks"]+=plan.blocks.size
            self.hits["lazy_kept"]+=int(plan.counts.sum())
            self.hits["lazy_dropped_energy"]+=plan.dropped
        out=tuple(torch.empty((1,n,24,128),device=q.device,dtype=q.dtype).transpose(1,2) for _ in range(3))
        return backward(q,k,v,dy,lse,dot,out,n,nr,plan,self.kernel.splits,self.limit(n))


def weigh(dy,plan):
    """Reference semantics: the dy that a dense backward would need for the same result."""
    heads,count=plan.blocks.shape
    w=np.zeros((heads,count),np.float32)
    for h in range(heads):
        w[h,plan.blocks[h,:plan.counts[h]]]=plan.weights[h,:plan.counts[h]]
    rows=torch.from_numpy(w).repeat_interleave(BLOCK,1)[None,:,:dy.shape[2],None].to(dy)
    return (dy*rows).masked_fill_(rows==0,0)  # +0, also below a negative dy


def probe_plans(n,limit):
    """One fixed selection for every kernel variant this length can use, with uneven
    heads, one empty head and the short last block."""
    nt=triton.cdiv(n,BLOCK)
    step=limit//BLOCK
    rng=np.random.RandomState(n)
    plans=[]
    for most in [max(1,min(nt,step)//2)]+([(step+nt+1)//2] if nt>step else []):
        counts=np.array([0,most]+[1+rng.randint(most) for _ in range(22)],np.int32)
        blocks=np.empty((24,nt),np.int32)
        for h,c in enumerate(counts):
            some=rng.permutation(nt-1)
            kept=np.sort(np.append(some[:max(0,c-1)],nt-1))[::-1] if c else some[:0]
            blocks[h]=np.concatenate((kept,np.setdiff1d(np.arange(nt),kept)))
        mask=np.arange(nt)<counts[:,None]
        for weights in (np.ones((24,nt)),2.**(1+np.arange(24*nt).reshape(24,nt)%4)):
            plans.append(Plan(blocks,(mask*weights).astype(np.float32),counts,0.))
    return plans


def full_plan(n):
    nt=triton.cdiv(n,BLOCK)
    return Plan(np.tile(np.arange(nt-1,-1,-1,dtype=np.int32),(24,1)),np.ones((24,nt),np.float32),
                np.full(24,nt,np.int32),0.)


def check_scores(runner,inputs):
    """The device scores must match PyTorch, and a single NaN must stop the selection."""
    dy=inputs[3]
    n=dy.shape[2]
    dot=runner.product(*inputs)
    nr=dot.shape[1]
    score=energy(dy,dot,n,nr)
    pad=torch.zeros((triton.cdiv(n,BLOCK)*BLOCK-n,128),device=dy.device)
    for h in range(24):
        ref=(torch.cat((dy[0,h].float(),pad))*2.**40).view(-1,BLOCK*128).square().sum(1)
        if not torch.allclose(score[h],ref,rtol=1e-4,atol=0):
            raise Unsupported(f"wrong block scores at {n} tokens")
    for t,where in ((dy,(0,5,n-1,127)),(dot,(7,n//2))):
        saved=t[where].clone()
        t[where]=float("nan")
        found=select(energy(dy,dot,n,nr).cpu().numpy(),n,runner.opt)
        t[where]=saved
        if found is not None:
            raise Unsupported(f"missed a NaN at {n} tokens")


def measure(runner,inputs,n):
    """Whole calls with scoring, synchronization and selection, against the exact runner."""
    device=runner.kernel.device
    fractions=(.25,.75)
    calls=[runner.dense]
    for keep in fractions:
        trial=Lazy(runner.kernel,runner.dense,Options(keep=keep),Counter())
        trial.verified=runner.verified
        calls.append(trial)
    times=[[] for _ in calls]
    for i in range(4):
        for fn,samples in zip(calls,times):
            torch.cuda.synchronize(device)
            tic=perf_counter()
            fn(*inputs)
            torch.cuda.synchronize(device)
            if i:
                samples.append(1000*(perf_counter()-tic))
    exact,low,high=(sorted(t)[1] for t in times)
    slope=(high-low)/(fractions[1]-fractions[0])
    # Kept fraction above which the exact backward is faster.
    even=min(1.,max(0.,fractions[0]+(exact-low)/slope)) if slope>0 else float(low<exact)
    return exact,low,high,even


def attach(kernel,dense,n,opt,hits):
    """Bitwise and score checks on this device. Returns the exact runner if any of them fails."""
    from triton.errors import TritonError
    from .preflight import check_gradients, probe
    runner=Lazy(kernel,dense,opt,hits)
    limit=runner.limit(n)

    def compare(inputs,ref):
        everything=full_plan(n)
        check_gradients(runner(*inputs,plan=everything),ref,n)
        runner.verified.add(variant(everything,limit))
        check_scores(runner,inputs)
        q,k,v,dy,o,lse=inputs
        for plan in probe_plans(n,limit):
            # Compare in host memory. 4K training leaves little room for a third set of gradients.
            expected=[x.cpu() for x in dense(q,k,v,weigh(dy,plan),o,lse)]
            for _ in range(2):
                check_gradients([x.cpu() for x in runner(*inputs,plan=plan)],expected,n)
            runner.verified.add(variant(plan,limit))
        exact,low,high,even=measure(runner,inputs,n)
        hits.update({f"lazy_exact_ms_{n}":exact,f"lazy_ms_{n}_keep25":low,f"lazy_ms_{n}_keep75":high,
                     f"lazy_break_even_{n}":even})
        print(f"Lazy backward at {n} tokens: exact {exact:.1f} ms, 25% kept {low:.1f} ms, 75% kept {high:.1f} ms. "
              f"Slower than exact above {even:.0%} kept.",flush=True)
        # Only warn. Choosing by timing would make a lossy result irreproducible.
        if opt.keep<1 and opt.keep>=even:
            print(f"WARNING: MOSS_LAZY_KEEP={opt.keep} loses accuracy without saving time here",flush=True)

    try:
        probe(kernel,n,False,compare_variants=compare)
    except (Unsupported,TritonError,torch.cuda.OutOfMemoryError) as exc:
        # The exact runner has already qualified. Keep it, also when only this check ran out of memory.
        hits[f"lazy_rejected_{n}"]=str(exc)[:180]
        print(f"Lazy backward rejected at {n} tokens, using the exact one:",exc,flush=True)
        return dense
    return runner
