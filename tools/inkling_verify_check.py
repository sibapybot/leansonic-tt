"""Speculative verify step (Engine.verify, T = 2..4 tokens in one step) against one decode step per token, from
the same state; and the traced times.

    python tools/inkling_verify_check.py
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    import ttnn

    from leansonic_tt.inkling.engine import Engine
    from leansonic_tt.paths import CACHE, MODEL_DIR
    dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=1024 << 20)
    try:
        eng = Engine(dev, MODEL_DIR, CACHE, max_seq=8192, log=lambda *_: None, prefill=False)
        eng.init_verify((2, 3, 4))
        eng.capture()
        g = torch.Generator().manual_seed(0)
        for plen, T in ((40, 2), (40, 3), (40, 4), (126, 4), (127, 2)):  # 126 / 127: across a 128-key chunk
            prompt = torch.randint(1000, 150000, (plen,), generator=g).tolist()
            eng.reset()
            v = i = None
            for t in prompt:
                v, i = eng.step(t)
            eng.snapshot_save()
            p0 = eng.pos
            toks = [int(i[0])] + torch.randint(1000, 150000, (T - 1,), generator=g).tolist()
            eng.snapshot_load()
            want = [eng.step(t) for t in toks]
            eng.snapshot_load()
            eng.set_slots(0, 1)  # read the decode history (slot 0), write the token histories to slots 1..
            got = eng.verify(toks)
            eng.pos = p0 + T
            for t in range(T):
                (wv, wi), (gv, gi) = want[t], got[t]
                same = torch.equal(wv, gv) and torch.equal(wi, gi)
                print(f"P0={p0} T={T} token {t}: top-64 {'equal' if same else 'DIFFER'}; top-1 {int(wi[0])} / {int(gi[0])}; "
                      f"max |d| {(wv - gv).abs().max():.4f}", flush=True)
        # traced times: decode step vs verify steps
        eng.snapshot_load()
        tid, _ = eng.traces[True]
        res = {}
        for name, tid in [("decode", tid)] + [(f"verify T={T}", eng.vtraces[T][0]) for T in (2, 3, 4)]:
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            r = []
            for _ in range(3):
                t0 = time.perf_counter()
                for _ in range(10):
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(dev)
                r.append((time.perf_counter() - t0) / 10 * 1e3)
            res[name] = sorted(r)[1]
            print(f"{name}: {res[name]:.2f} ms", flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
