"""Multi-token q / r / k / v preparation (InkPrep ntok = 2..4) against ntok = 1 token by token (history updated
in between), on a sliding and a full layer of the engine with random linear outputs; and its time.

    python tools/inkling_prep_multirow_check.py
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
        c = eng.cfg
        NH, HD = c.n_heads, c.head_dim
        o0 = 2 * NH * HD
        C = c.n_kv * HD
        tt = lambda x: ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1)
        g = lambda x: ttnn.to_torch(x).float()
        for i in (7, 11):
            d, st = eng.layers[i], eng.state[i]
            sliding = d["sliding"]
            nq, nkv = d["nq"], d["nkv"]
            names = ("hkv",) if sliding else ("hk", "hv")
            hist0 = {k: torch.randn(tuple(st[k].shape)) * 0.5 for k in names}
            for k in names:  # rows 1..3 of the history
                hist0[k][..., 0, :] = 0
                hist0[k][..., 4:, :] = 0
            for T in (2, 4):
                if sliding:
                    y = tt(torch.randn(1, 1, 32, nq + 2 * nkv))
                    yq = ks = vs = y
                    ko, vo = nq // 32, (nq + nkv) // 32
                    hist = dict(hist_k=st["hkv"], hk_off=0, hist_v=st["hkv"], hv_off=C // 32)
                else:
                    yq = tt(torch.randn(1, 1, 32, nq))
                    ks, vs = tt(torch.randn(1, 1, 32, nkv)), tt(torch.randn(1, 1, 32, nkv))
                    ko = vo = 0
                    hist = dict(hist_k=st["hk"], hk_off=0, hist_v=st["hv"], hv_off=0, k_dyn=(ks, ko + C // 32),
                                v_dyn=(vs, vo + C // 32))
                kw = dict(taps=d["ptaps"], qscale=d["qscale"], rscale=d["rscale"],
                          tau=None if sliding else eng.TAU, **hist)
                call = lambda **k: eng.prep(yq, 0, o0 // 32, ks, ko, vs, vo, **kw, **k)
                put = lambda: [ttnn.copy(ttnn.from_torch(hist0[k], dtype=st[k].dtype, layout=ttnn.TILE_LAYOUT,
                                                         device=dev, memory_config=st[k].memory_config()), st[k])
                               for k in names]
                put()
                want = []
                for t in range(T):
                    want.append([g(o)[0, 0, :32] for o in call(rows=(t, t, t))])
                hw = {k: g(st[k]) for k in names}
                put()
                got = call(ntok=T)
                hg = {k: g(st[k]) for k in names}
                for t in range(T):
                    for name, o, w in zip("qrkv", got, want[t]):
                        x = g(o)[0, 0, t * 32:t * 32 + w.shape[0]]  # the 1-token outputs have nrow rows
                        if not torch.equal(x, w):
                            print(f"layer {i} T={T} token {t} {name}: max |d| {(x - w).abs().max():.4f}")
                same = all(torch.equal(hg[k], hw[k]) for k in names)
                print(f"layer {i} ({'sliding' if sliding else 'full'}) T={T}: outputs "
                      f"{'equal' if all(torch.equal(g(o)[0, 0, t * 32:t * 32 + want[t][j].shape[0]], want[t][j]) for t in range(T) for j, o in enumerate(got)) else 'DIFFER'}"
                      f", history {'equal' if same else 'DIFFERS'}", flush=True)
                for n_ in (1, T):
                    call(ntok=n_)
                    ttnn.synchronize_device(dev)
                    tid = ttnn.begin_trace_capture(dev, cq_id=0)
                    for _ in range(20):
                        call(ntok=n_)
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
