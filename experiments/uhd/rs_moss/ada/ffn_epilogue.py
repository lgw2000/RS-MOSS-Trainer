"""Experimental FFN up/gate GEMM + LoRA + SiTU, with one saved BF16 pair.
Deterministic rank-32 mixed-1K training. No split-K or TF32.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _paired(
    X,
    W,
    H,
    U,
    PAIR,
    Y,
    T,
    M,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GM: tl.constexpr,
    PANEL: tl.constexpr,
):
    pid = tl.program_id(0)
    # A tile contains equally many value and gate columns. Combine both
    # panels into one tensor-core dot so X only needs to be loaded once.
    pm = (pid // (16384 // BN * GM)) * GM + pid % GM
    pn = (pid // GM) % (16384 // BN)
    if pm * BM >= M:
        return
    i = pm * BM + tl.arange(0, BM)
    j = tl.arange(0, BN)
    cols = pn * (BN // 2) + j // (PANEL * 2) * PANEL + j % PANEL + j // PANEL % 2 * 8192
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for t in range(0, 3072 // BK):
        x = tl.load(X + i[:, None] * 3072 + t * BK + k[None, :], i[:, None] < M, 0.0)
        w = tl.load(W + cols[:, None] * 3072 + t * BK + k[None, :])
        acc = tl.dot(x, tl.trans(w), acc)
    base = acc.to(tl.bfloat16)
    r = tl.arange(0, 32)
    h = tl.load(H + i[:, None] * 32 + r[None, :], i[:, None] < M, 0.0)
    u = tl.load(U + cols[:, None] * 32 + r[None, :])
    low = tl.dot(h, tl.trans(u)).to(tl.bfloat16)
    pair = (base.to(tl.float32) + low.to(tl.float32)).to(tl.bfloat16)
    tl.store(PAIR + i[:, None] * 16384 + cols[None, :], pair, i[:, None] < M)
    paired_values = tl.reshape(pair, (BM, BN // (2 * PANEL), 2, PANEL))
    v, g = tl.split(tl.reshape(tl.permute(paired_values, (0, 1, 3, 2)), (BM, BN // 2, 2)))
    vv = tl.load(T + v.to(tl.uint16, bitcast=True).to(tl.int32))
    gg = tl.load(T + g.to(tl.uint16, bitcast=True).to(tl.int32) + 65536)
    jj = pn * (BN // 2) + tl.arange(0, BN // 2)
    tl.store(Y + i[:, None] * 8192 + jj[None, :], vv.to(tl.float32) * gg.to(tl.float32), i[:, None] < M)


def paired(x, w, h, u, table, cfg):
    m = x.size(0)
    if not (
        x.shape == (m, 3072)
        and w.shape == (3072, 16384)
        and h.shape == (m, 32)
        and u.shape == (16384, 32)
        and table.shape == (2, 65536)
        and all(
            z.dtype == torch.bfloat16 and z.is_contiguous() and z.device == x.device and not z.is_neg()
            for z in (x, w.T, h, u, table)
        )
    ):
        raise ValueError("expected contiguous BF16 MOSS-1K tensors")
    pair = x.new_empty((m, 16384))
    y = x.new_empty((m, 8192))
    bm, bn, bk, warps, stages, gm = cfg
    panel = bn // 2
    if panel < 1 or bn % (2 * panel):
        raise ValueError("SiTU pairs must fill the projection tile")
    grid = (triton.cdiv(m, bm * gm) * gm * (16384 // bn),)
    _paired[grid](
        x,
        w,
        h,
        u,
        pair,
        y,
        table,
        m,
        bm,
        bn,
        bk,
        gm,
        panel,
        num_warps=warps,
        num_stages=stages,
        enable_fp_fusion=False,
    )
    return pair, y
