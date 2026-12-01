"""Multi-token decode attention (InkAttention nt = 2 / 4) against nt = 1 per token, on random caches; and its time.

    python tools/inkling_attn_multirow_check.py
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    import ttnn

    from leansonic_tt.inkling.attn_kernel import InkAttention
    dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=64 << 20)
    torch.manual_seed(0)
    NH, NKV, HD, W, PT, MAXS = 24, 8, 128, 1024, 512, 8192
    R = W + PT
    RA = (R + 2 + 127) // 128 * 128
    SA = MAXS + W
    L1 = ttnn.L1_MEMORY_CONFIG
    tt = lambda x, dt=ttnn.bfloat16, mem=L1: ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev,
                                                             memory_config=mem)
    i32 = lambda v: ttnn.from_torch(torch.tensor([v] * 8, dtype=torch.int32), dtype=ttnn.int32, device=dev)
    try:
        for ring, P0 in ((True, 2000), (True, 700), (False, 3000)):
            S_ = RA if ring else SA
            wr = R if ring else W
            att = InkAttention(dev, ring=ring, bsl=S_, r=R, w=W, sink=R if ring else MAXS, wr=wr, chunk_tiles=4,
                               splits=RA // 128 if ring else 13)
            kc = tt(torch.randn(1, NKV, S_, HD), ttnn.bfloat8_b, ttnn.DRAM_MEMORY_CONFIG)
            vc = tt(torch.randn(1, NKV, S_, HD), ttnn.bfloat8_b, ttnn.DRAM_MEMORY_CONFIG)
            for nt in (2, 4):
                q = torch.zeros(1, 1, nt * 32, HD)
                rel = torch.zeros(1, 1, nt * 32, wr)
                sk = torch.zeros(1, 1, 32, 32)
                for t in range(nt):
                    q[0, 0, t * 32:t * 32 + NH] = torch.randn(NH, HD)
                    rel[0, 0, t * 32:t * 32 + NH] = torch.randn(NH, wr) * 2
                    sk[0, 0, t, :NH] = torch.randn(NH) * 2
                want = []
                for t in range(nt):  # one token at a time
                    qt = torch.zeros(1, 1, 32, HD)
                    qt[0, 0] = q[0, 0, t * 32:(t + 1) * 32]
                    rt = torch.zeros(1, 1, 32, wr)
                    rt[0, 0] = rel[0, 0, t * 32:(t + 1) * 32]
                    st = torch.zeros(1, 1, 32, 32)
                    st[0, 0, 0] = sk[0, 0, t]
                    o = att(tt(qt), kc, vc, tt(rt), tt(st), i32(P0 + t), i32(att.chunks(P0 + t) * att.C - 1))
                    want.append(ttnn.to_torch(o).float()[0, 0, 0])
                args = (tt(q), kc, vc, tt(rel), tt(sk), i32(P0), i32(att.chunks(P0 + nt - 1) * att.C - 1))
                got = ttnn.to_torch(att(*args, nt=nt)).float()[0, 0, :nt]
                for t in range(nt):
                    x, y = got[t], want[t]
                    pcc = torch.corrcoef(torch.stack([x, y]))[0, 1].item()
                    print(f"{'ring' if ring else 'full'} P0={P0} nt={nt} token {t}: pcc {pcc:.6f} "
                          f"max |d| {(x - y).abs().max():.4f} equal {torch.equal(x, y)}", flush=True)
                for n_ in (1, nt):  # traced time of one call
                    a1 = args if n_ == nt else (tt(q[:, :, :32].contiguous()), kc, vc,
                                                tt(rel[:, :, :32].contiguous()), tt(sk), i32(P0),
                                                i32(att.chunks(P0) * att.C - 1))
                    att(*a1, nt=n_)
                    ttnn.synchronize_device(dev)
                    tid = ttnn.begin_trace_capture(dev, cq_id=0)
                    for _ in range(20):
                        att(*a1, nt=n_)
                    ttnn.end_trace_capture(dev, tid, cq_id=0)
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                    t0 = time.perf_counter()
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                    print(f"  time nt={n_}: {(time.perf_counter() - t0) / 20 * 1e6:.1f} us/call", flush=True)
                    ttnn.release_trace(dev, tid)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
