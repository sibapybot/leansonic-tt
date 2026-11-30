"""Decode / prefill speed of the engine in this checkout (one process, one engine load). Used by Gate 4.

    python tools/bench.py [--json out.json] [--decode-steps 128] [--prefill-tokens 4096]

decode_ms: mean traced decode step (lm_head on, greedy, after a 512-token prefill);
prefill_tps: prompt tokens per second of a fresh prefill of --prefill-tokens tokens (the prefill traces);
short_prefill_s: wall time of a 32-token prompt (time to first token).
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    ap.add_argument("--decode-steps", type=int, default=128)
    ap.add_argument("--prefill-tokens", type=int, default=4096)
    ap.add_argument("--max-seq", type=int, default=32768)
    a = ap.parse_args()
    import ttnn

    from leansonic_tt.inkling.engine import Engine
    from leansonic_tt.paths import CACHE, MODEL_DIR

    g = __import__("torch").Generator().manual_seed(0)
    ids = __import__("torch").randint(1000, 150000, (a.prefill_tokens,), generator=g).tolist()
    dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=1024 << 20)
    res = {}
    try:
        t = time.perf_counter()
        eng = Engine(dev, MODEL_DIR, CACHE, max_seq=a.max_seq, log=lambda *_: None)
        eng.capture()
        res["load_s"] = time.perf_counter() - t
        for _ in range(2):  # warm-up, then measured
            eng.reset()
            t = time.perf_counter()
            eng.prefill(ids, logits=True)
            ttnn.synchronize_device(dev)
            res["prefill_tps"] = a.prefill_tokens / (time.perf_counter() - t)
        eng.reset()
        t = time.perf_counter()
        v, i = eng.prefill(ids[:32], logits=True)
        res["short_prefill_s"] = time.perf_counter() - t
        eng.reset()
        v, i = eng.prefill(ids[:512], logits=True)
        for _ in range(8):
            v, i = eng.step(int(i[0]), logits=True)
        t = time.perf_counter()
        for _ in range(a.decode_steps):
            v, i = eng.step(int(i[0]), logits=True)
        res["decode_ms"] = (time.perf_counter() - t) / a.decode_steps * 1e3
    finally:
        ttnn.close_device(dev)
    print(json.dumps(res))
    if a.json:
        json.dump(res, open(a.json, "w"))


if __name__ == "__main__":
    main()
