"""Multi-token router + MoE (ntok = 2..4, every distinct expert read once) against one token at a time, on a
layer of the engine with random inputs; and the traced time.

    python tools/inkling_moe_multirow_check.py [--layer 7]
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=7)
    a = ap.parse_args()
    import ttnn

    from leansonic_tt.inkling.engine import L1, Engine
    from leansonic_tt.paths import CACHE, MODEL_DIR
    dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=64 << 20)
    torch.manual_seed(0)
    try:
        eng = Engine(dev, MODEL_DIR, CACHE, max_seq=8192, log=lambda *_: None, prefill=False)
        H = eng.cfg.hidden
        d = eng.layers[a.layer]
        moe = d["moek"]
        bias = ttnn.to_torch(d["gbias"]).float().reshape(-1, d["gbias"].shape[-1])[:1]
        bias32 = ttnn.from_torch(bias.expand(32, -1).contiguous().view(1, 1, 32, -1), dtype=ttnn.float32,
                                 layout=ttnn.TILE_LAYOUT, device=dev)
        tt = lambda x: ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1)
        g = lambda x: ttnn.to_torch(x).float()
        for T in (2, 3, 4):
            xs = torch.randn(T, H)
            xs = xs * torch.rsqrt(xs.square().mean(-1, keepdim=True))  # rms-normed rows, as the MoE input
            want, experts = [], set()
            for t in range(T):
                x1 = torch.zeros(1, 1, 32, H)
                x1[0, 0, 0] = xs[t]
                x1 = tt(x1)
                ids, wcol = eng.router(x1, d["Wg"], d["gbias"])
                experts |= set(g(ids).long().flatten()[:8].tolist())
                want.append(g(moe(x1, ids, wcol, d["Mgu"], d["Mdn"]))[0, 0, 0])
            xm = torch.zeros(1, 1, 32, H)
            xm[0, 0, :T] = xs
            xm = tt(xm)
            ids, wcol = eng.router(xm, d["Wg"], bias32, ntok=T)
            got = g(moe(xm, ids, wcol, d["Mgu"], d["Mdn"], ntok=T))[0, 0, :T]
            for t in range(T):
                x, y = got[t], want[t]
                print(f"T={T} token {t}: equal {torch.equal(x, y)}, max |d| {(x - y).abs().max():.5f}", flush=True)
            for n_ in (1, T):
                xx = xm if n_ == T else tt(torch.cat([xs[:1], torch.zeros(31, H)]).view(1, 1, 32, H))
                bb = bias32 if n_ == T else d["gbias"]

                def run():
                    i_, w_ = eng.router(xx, d["Wg"], bb, ntok=n_)
                    moe(xx, i_, w_, d["Mgu"], d["Mdn"], ntok=n_)
                run()
                ttnn.synchronize_device(dev)
                tid = ttnn.begin_trace_capture(dev, cq_id=0)
                for _ in range(20):
                    run()
                ttnn.end_trace_capture(dev, tid, cq_id=0)
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                t0 = time.perf_counter()
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                print(f"  router + moe ntok={n_}: {(time.perf_counter() - t0) / 20 * 1e6:.1f} us"
                      + (f" ({len(experts)} distinct experts)" if n_ == T else ""), flush=True)
                ttnn.release_trace(dev, tid)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
