"""Multi-token short conv + residual (InkConv ntok = 2..4) against ntok = 1 token by token (history updated in
between), on the post-attention conv of a layer; and the traced time.

    python tools/inkling_conv_multirow_check.py
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    import ttnn

    from leansonic_tt.inkling.engine import L1, Engine
    from leansonic_tt.paths import CACHE, MODEL_DIR
    dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=64 << 20)
    torch.manual_seed(0)
    try:
        eng = Engine(dev, MODEL_DIR, CACHE, max_seq=8192, log=lambda *_: None, prefill=False)
        H = eng.cfg.hidden
        d, st = eng.layers[7], eng.state[7]
        tt = lambda x, mem=L1: ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                                               memory_config=mem)
        g = lambda x: ttnn.to_torch(x).float()
        out = tt(torch.zeros(1, 1, 32, H))
        hist0 = torch.zeros(1, 1, 32, H)
        hist0[0, 0, 1:4] = torch.randn(3, H)
        DR = ttnn.DRAM_MEMORY_CONFIG
        hs = tt(torch.zeros(1, 1, 32, H), DR)  # verify: slot 0 (read)
        bank = tt(torch.zeros(1, 1, 32 * 8, H), DR)  # slots 1..8 (token t's new history in slot 1 + t)
        acc = ttnn.from_torch(torch.tensor([0, 1, 0, 0, 0, 0, 0, 0], dtype=torch.int32), dtype=ttnn.int32, device=dev)
        put = lambda: ttnn.copy(tt(hist0, st["ha"].memory_config()), st["ha"])
        puts = lambda: ttnn.copy(tt(hist0, DR), hs)
        for T in (2, 3, 4):
            xs, bs = torch.randn(T, H), torch.randn(T, H)
            put()
            want = []
            for t in range(T):
                x1, b1 = torch.zeros(1, 1, 32, H), torch.zeros(1, 1, 32, H)
                x1[0, 0, 0], b1[0, 0, 0] = xs[t], bs[t]
                want.append(g(eng.cvk(tt(x1), st["ha"], d["ta"], tt(b1), out))[0, 0, 0])
            hw = g(st["ha"])
            puts()
            xm, bm = torch.randn(1, 1, 32, H), torch.randn(1, 1, 32, H)  # rows >= T: stale values
            xm[0, 0, :T], bm[0, 0, :T] = xs, bs
            xm, bm = tt(xm), tt(bm)
            got = g(eng.cvk(xm, hs, d["ta"], bm, out, ntok=T, acc=acc, bank=bank))[0, 0, :T]
            ok = all(torch.equal(got[t], want[t]) for t in range(T))
            hl = g(bank)[0, 0, 32 * (T - 1):32 * (T - 1) + 4]  # slot T: the history after the last token
            print(f"T={T}: outputs {'equal' if ok else 'DIFFER'}, last token's history "
                  f"{'equal' if torch.equal(hl, hw[0, 0, :4]) else 'DIFFERS'}", flush=True)
            for n_ in (1, T):
                h_, a_, b_ = (st["ha"], None, None) if n_ == 1 else (hs, acc, bank)
                eng.cvk(xm, h_, d["ta"], bm, out, ntok=n_, acc=a_, bank=b_)
                ttnn.synchronize_device(dev)
                tid = ttnn.begin_trace_capture(dev, cq_id=0)
                for _ in range(20):
                    eng.cvk(xm, h_, d["ta"], bm, out, ntok=n_, acc=a_, bank=b_)
                ttnn.end_trace_capture(dev, tid, cq_id=0)
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                t0 = time.perf_counter()
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                print(f"  time ntok={n_}: {(time.perf_counter() - t0) / 20 * 1e6:.1f} us/call", flush=True)
                ttnn.release_trace(dev, tid)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
