"""Reuse the rounded BF16 softmax derivative between the three gradients.
Slice the heads in groups to avoid materializing a full square per head.
"""
import triton
import triton.language as tl
import torch

@triton.jit
def _dkv_ds(Q,K,V,DY,L,Dot,DK,DV,DS,n,nr,start,qh,qt,kh,kt,vh,vt,gh,gt,
            B:tl.constexpr,M:tl.constexpr,SCALE:tl.constexpr,TRANS:tl.constexpr):
    hh=tl.program_id(1)
    h=start+hh
    r=tl.program_id(0)*B+tl.arange(0,B)
    d=tl.arange(0,128)
    k=tl.load(K+h*kh+r[:,None]*kt+d[None,:],r[:,None]<n,other=0.)
    v=tl.load(V+h*vh+r[:,None]*vt+d[None,:],r[:,None]<n,other=0.)
    dk=tl.full((B,128),0.,tl.float32)
    dv=tl.full((B,128),0.,tl.float32)
    nt=tl.cdiv(n,64)
    for it in range(0,nt*(64//M)):
        j=(nt-1-it//(64//M))*64+(it%(64//M))*M
        m=j+tl.arange(0,M)
        q=tl.load(Q+h*qh+m[:,None]*qt+d[None,:],m[:,None]<n,other=0.)
        dy=tl.load(DY+h*gh+m[:,None]*gt+d[None,:],m[:,None]<n,other=0.)
        l=tl.load(L+h*n+m,m<n,other=float("inf"))*1.4426950408889634
        z=tl.load(Dot+h*nr+m,m<n,other=0.)
        p=tl.exp2(tl.dot(k,tl.trans(q))*SCALE-l[None,:])
        dp=tl.dot(v,tl.trans(dy))
        # Materialize every 64x64 cell consumed by dQ, including the
        # second 32-key stripe when the last tile is only half occupied.
        # Padded queries see l=+inf. Padded keys must have zero derivative.
        ds=tl.where(r[:,None]<n,p*(dp-z[None,:]),0.).to(tl.bfloat16)
        dv=tl.dot(p.to(tl.bfloat16),dy,dv)
        dk=tl.dot(ds,q,dk)
        if TRANS:
            tl.store(DS+(hh*nr+m[None,:])*nr+r[:,None],ds)
        else:
            tl.store(DS+(hh*nr+r[:,None])*nr+m[None,:],ds)
    idx=r[:,None]*3072+h*128+d[None,:]
    tl.store(DK+idx,dk*0.0883883461356163,r[:,None]<n)
    tl.store(DV+idx,dv,r[:,None]<n)

@triton.jit
def _shared_q(DS,K,Acc,n,nr,start,kh,kt,B:tl.constexpr,SPLITS:tl.constexpr,TRANS:tl.constexpr):
    hh=tl.program_id(1)
    h=start+hh
    s=tl.program_id(2)
    m=tl.program_id(0)*B+tl.arange(0,B)
    d=tl.arange(0,128)
    acc=tl.full((B,128),0.,tl.float32)
    for j in range(s*64,n,64*SPLITS):
        r=j+tl.arange(0,64)
        k=tl.load(K+h*kh+r[:,None]*kt+d[None,:],r[:,None]<n,other=0.)
        # dKV writes groups of 32 keys; the last 64-key tile may be half unwritten.
        # Mask both axes. A zero K alone cannot neutralize NaN in a stale DS cell.
        if TRANS:
            addr=DS+(hh*nr+m[:,None])*nr+r[None,:]
        else:
            addr=DS+(hh*nr+r[None,:])*nr+m[:,None]
        ds=tl.load(addr,(r[None,:]<n)&(m[:,None]<n),other=0.)
        tmp=tl.dot(ds,k)
        acc=tl.inline_asm_elementwise('add.rn.ftz.f32 $0, $1, $2;',constraints='=f,f,f',args=[acc,tmp],dtype=tl.float32,is_pure=True,pack=1)
    offs=(s*24+h)*nr*128+m[:,None]*128+d[None,:]
    tl.store(Acc+offs,acc,m[:,None]<n)

def both(q,k,v,dy,l,dot,acc,out,n,nr,config,inline_splits=0):
    from .query import _sum
    group,b,m,w,st,B,W,S,tr=config
    assert 24%group==0 and b<=128 and B<=128 and b>=32 and m in (32,64)
    splits=inline_splits or acc.shape[0]
    ds=torch.empty((group,nr,nr),device=q.device,dtype=q.dtype)
    strides=[s for t in (q,k,v,dy) for s in t.stride()[1:3]]
    assert b in (32,64,128)
    nkeys=triton.cdiv(n,64)*64
    for head in range(0,24,group):
        _dkv_ds[(triton.cdiv(nkeys,b),group)](q,k,v,dy,l,dot,*out[1:],ds,n,nr,head,*strides,
            b,m,0.127517431974411,tr,enable_fp_fusion=False,num_warps=w,num_stages=st)
        if inline_splits:
            from .fused import _q2
            _q2[(triton.cdiv(n,B),group)](ds,k,out[0],n,nr,head,*k.stride()[1:3],B,splits,tr,
                enable_fp_fusion=False,num_warps=W,num_stages=S)
            continue
        _shared_q[(triton.cdiv(n,B),group,splits)](ds,k,acc,n,nr,head,*k.stride()[1:3],B,splits,tr,
            enable_fp_fusion=False,num_warps=W,num_stages=S)
    if inline_splits:
        return
    _sum[(triton.cdiv(n,16),24)](acc,out[0],n,nr,16,splits,num_warps=2,enable_fp_fusion=False)
