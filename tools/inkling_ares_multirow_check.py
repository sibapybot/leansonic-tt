"""Multi-token attention residual + norm (InkAres ntok = 2..4) against one token at a time, in the engine's three
forms (1 query + norm + block matrix, 3 queries + norms, 4 message queries); and the traced time.

    python tools/inkling_ares_multirow_check.py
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
        ar = eng.ares
        tt = lambda x, mem=L1: ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                                               memory_config=mem)
        g = lambda x: ttnn.to_torch(x).float()
        DR = ttnn.DRAM_MEMORY_CONFIG
        bufs = [tt(torch.zeros(1, 1, 32, H)) for _ in range(4)]
        dsl, dfu = eng.layers[7], eng.layers[11]
        forms = [("1q+ln+tout", dsl["arQ"], 1, dsl["arLN"], True),
                 ("3q+ln", dfu["arQ"], dfu["nqa"], dfu["arLN"], False),
                 ("4 msg", eng.layers[eng.cfg.loop_start]["arQmsg"], 4, None, False)]
        nb = 2
        for T in (2, 4):
            xs = torch.randn(T, H) * 3
            nbs = torch.randn(T, nb, H)
            nbs = nbs * torch.rsqrt(nbs.square().mean(-1, keepdim=True))
            for name, QT, nq, lns, use_tout in forms:
                want, tw = [], []
                for t in range(T):
                    x1, n1 = torch.zeros(1, 1, 32, H), torch.zeros(1, 1, 32, H)
                    x1[0, 0, 0], n1[0, 0, :nb] = xs[t], nbs[t]
                    to = tt(torch.zeros(1, 1, 32, H), DR) if use_tout else None
                    ar(tt(x1), tt(n1), nb, QT, nq, lns, to, outs=bufs)
                    want.append([g(b)[0, 0, 0] for b in bufs[:nq]])
                    if use_tout:
                        tw.append(g(to)[0, 0])
                xm, nm = torch.zeros(1, 1, 32, H), torch.zeros(1, 1, T * 32, H)
                xm[0, 0, :T] = xs
                for t in range(T):
                    nm[0, 0, t * 32:t * 32 + nb] = nbs[t]
                xm, nm = tt(xm), tt(nm)
                tom = tt(torch.zeros(1, 1, T * 32, H), DR) if use_tout else None

                def run(n_=T):
                    ar(xm, nm, nb, QT, nq, lns, tom, outs=bufs, ntok=n_)
                run()
                ok = all(torch.equal(g(bufs[k])[0, 0, t], want[t][k]) for t in range(T) for k in range(nq))
                okt = (not use_tout) or all(torch.equal(g(tom)[0, 0, t * 32:(t + 1) * 32], tw[t]) for t in range(T))
                worst = max((g(bufs[k])[0, 0, t] - want[t][k]).abs().max().item() for t in range(T) for k in range(nq))
                print(f"T={T} {name}: outputs {'equal' if ok else 'DIFFER'} (max |d| {worst:.5f}), block matrix "
                      f"{'equal' if okt else 'DIFFERS'}", flush=True)
                for n_ in (1, T):
                    if n_ == 1:
                        x1 = tt(torch.cat([xs[:1], torch.zeros(31, H)]).view(1, 1, 32, H))
                        n1 = tt(torch.cat([nbs[0], torch.zeros(32 - nb, H)]).view(1, 1, 32, H))
                        to1 = tt(torch.zeros(1, 1, 32, H), DR) if use_tout else None
                        fn = lambda: ar(x1, n1, nb, QT, nq, lns, to1, outs=bufs)
                    else:
                        fn = run
                    fn()
                    ttnn.synchronize_device(dev)
                    tid = ttnn.begin_trace_capture(dev, cq_id=0)
                    for _ in range(20):
                        fn()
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
