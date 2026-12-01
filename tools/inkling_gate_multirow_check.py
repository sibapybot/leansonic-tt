"""Multi-token message gates (InkGate1.multi ntok = 2..4) against one token at a time: the three gates of a sliding
layer into the packed rows t * 3 + r, and a single gate into rows t; and the traced time.

    python tools/inkling_gate_multirow_check.py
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
        gate = eng.gate
        d = eng.layers[eng.cfg.loop_start + 1]
        kds = ("attn", "k", "v")
        Ds, FGs = [d[f"g_{k}_d"] for k in kds], [d[f"g_{k}_fg"] for k in kds]
        tt = lambda x: ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1)
        g = lambda x: ttnn.to_torch(x).float()
        out = tt(torch.zeros(1, 1, 32, H))
        for T in (2, 4):
            hs, ms = torch.randn(T, H) * 2, torch.randn(3, T, H) * 2
            row1 = lambda v: tt(torch.cat([v[None], torch.zeros(31, H)]).view(1, 1, 32, H))
            want3, want1 = [], []
            for t in range(T):
                gate.multi(row1(hs[t]), [row1(ms[r, t]) for r in range(3)], Ds, FGs, [out] * 3, [0, 1, 2])
                want3.append(g(out)[0, 0, :3])
                gate.multi(row1(hs[t]), [row1(ms[0, t])], Ds[:1], FGs[:1], [out], [0])
                want1.append(g(out)[0, 0, 0])
            rows = lambda v: tt(torch.cat([v, torch.zeros(32 - T, H)]).view(1, 1, 32, H))
            hm, mm = rows(hs), [rows(ms[r]) for r in range(3)]
            gate.multi(hm, mm, Ds, FGs, [out] * 3, [0, 1, 2], ntok=T, rstep=3)
            got3 = g(out)[0, 0]
            ok3 = all(torch.equal(got3[t * 3 + r], want3[t][r]) for t in range(T) for r in range(3))
            if not ok3:
                print("  3 gates max |d| (token, gate):", [[round((got3[t * 3 + r] - want3[t][r]).abs().max().item(), 3)
                                                          for r in range(3)] for t in range(T)])
            gate.multi(hm, mm[:1], Ds[:1], FGs[:1], [out], [0], ntok=T)
            got1 = g(out)[0, 0]
            ok1 = all(torch.equal(got1[t], want1[t]) for t in range(T))
            print(f"T={T}: 3 gates packed {'equal' if ok3 else 'DIFFER'}, 1 gate {'equal' if ok1 else 'DIFFERS'}",
                  flush=True)
            for n_ in (1, T):
                fn = lambda: gate.multi(hm, mm, Ds, FGs, [out] * 3, [0, 1, 2], ntok=n_, rstep=3)
                fn()
                ttnn.synchronize_device(dev)
                tid = ttnn.begin_trace_capture(dev, cq_id=0)
                for _ in range(20):
                    fn()
                ttnn.end_trace_capture(dev, tid, cq_id=0)
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                t0 = time.perf_counter()
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                print(f"  3 gates ntok={n_}: {(time.perf_counter() - t0) / 20 * 1e6:.1f} us/call", flush=True)
                ttnn.release_trace(dev, tid)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
