"""The server path with speculative decoding (InklingGenerator + SpecDecoder, prefill on): greedy replies equal to
the same engine without it, multi-turn reuse included; and tokens per second.

    python tools/inkling_spec_serve_check.py [--new 160]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.inkling_spec_accept import PROMPTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=int, default=160)
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    a = ap.parse_args()
    import ttnn
    from transformers import AutoTokenizer

    from leansonic_tt.inkling.chat import encode
    from leansonic_tt.inkling.engine import Engine
    from leansonic_tt.inkling.generator import InklingGenerator
    from leansonic_tt.inkling.spec import SpecDecoder
    from leansonic_tt.paths import CACHE, MODEL_DIR
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    res = {}
    for mode in ("plain", "spec"):
        dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=1024 << 20)
        try:
            eng = Engine(dev, MODEL_DIR, CACHE, max_seq=8192, log=lambda *_: None)
            if mode == "spec":
                SpecDecoder(eng)
            eng.capture()
            gen = InklingGenerator(eng, eos=(eng.cfg.eos,))
            outs, n, t_dec = [], 0, 0.0
            for text, effort in PROMPTS[:a.prompts]:
                msgs = [{"role": "user", "content": text}]
                for turn in range(2):  # a second turn reuses the first's state (snapshot / continuation)
                    ids = encode(tok, msgs, effort)
                    stats = {}
                    t0 = time.perf_counter()
                    reply = []
                    for t in gen.generate(ids, a.new, stats=stats):
                        reply.append(t)
                    t_dec += time.perf_counter() - t0 - stats["t_prefill"]
                    n += len(reply)
                    outs.append(reply)
                    msgs = msgs + [{"role": "assistant", "content": tok.decode(reply, skip_special_tokens=True)},
                                   {"role": "user", "content": "Continue, briefly."}]
            res[mode] = (outs, n / t_dec)
            print(f"{mode}: {n} tokens, {n / t_dec:.1f} tok/s (decode)", flush=True)
        finally:
            ttnn.close_device(dev)
    for k, (x, y) in enumerate(zip(res["plain"][0], res["spec"][0])):
        if x != y:
            d = next(i for i in range(min(len(x), len(y)) + 1) if i >= min(len(x), len(y)) or x[i] != y[i])
            print(f"reply {k} (prompt {k // 2}, turn {k % 2}): first difference at token {d} of {len(x)} / {len(y)}: "
                  f"{tok.decode(x[max(0, d - 8):d + 4])!r} vs {tok.decode(y[max(0, d - 8):d + 4])!r}")
    same = sum(x == y for x, y in zip(res["plain"][0], res["spec"][0]))
    print(f"replies equal {same}/{len(res['plain'][0])}; speculative {res['spec'][1] / res['plain'][1]:.2f}x")


if __name__ == "__main__":
    main()
