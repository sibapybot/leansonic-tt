"""Acceptance of the device draft (draft.py) on the device's own greedy replies, and its traced cost.

    python tools/inkling_spec_device.py [--new 160] [--k 3]

The target decodes greedily one token per step (its trace also writes the draft features); after each step the
position is committed to the draft's context, and the draft proposes k tokens from the next anchor. Afterwards
speculative decoding is simulated exactly: from position p, the drafts made at p are accepted while they equal
the greedy tokens; tokens per verify step = accepted + 1.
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
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    import ttnn
    from transformers import AutoTokenizer

    from leansonic_tt.inkling.chat import encode
    from leansonic_tt.inkling.draft import Draft
    from leansonic_tt.inkling.engine import Engine
    from leansonic_tt.paths import CACHE, MODEL_DIR
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=1024 << 20)
    K = a.k
    steps = {k: [] for k in range(1, K + 1)}
    t_draft = t_commit = n_draft = 0.0
    try:
        eng = Engine(dev, MODEL_DIR, CACHE, max_seq=8192, log=lambda *_: None, prefill=False)
        dr = Draft(eng)
        eng.set_feature_apps(dr.visits)
        # compile the draft programs before any trace exists, then the engine's traces, then the draft's
        dr.write_commit_inputs(0, 1)
        dr.commit(eng.FEATS)
        dr.write_inputs(0, 1)
        dr.forward(K)
        ttnn.synchronize_device(dev)
        eng.capture()
        traces = {}
        for name, fn in (("commit", lambda: dr.commit(eng.FEATS)), ("draft", lambda: dr.forward(K))):
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            out = fn()
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            traces[name] = (tid, out)
        ttnn.synchronize_device(dev)
        for text, effort in PROMPTS:
            ids = encode(tok, [{"role": "user", "content": text}], effort)
            eng.reset()
            seq, drafts = list(ids), {}
            v = i = None
            for p, t in enumerate(ids):  # the prompt, one decode step per token
                v, i = eng.step(t)
                dr.write_commit_inputs(p, 1)
                ttnn.execute_trace(dev, traces["commit"][0], cq_id=0, blocking=False)
            while len(seq) < len(ids) + a.new:
                nxt = int(i[0])  # greedy (top of the device top-k)
                p0 = len(seq)
                t0 = time.perf_counter()
                dr.write_inputs(nxt, p0)
                ttnn.execute_trace(dev, traces["draft"][0], cq_id=0, blocking=False)
                drafts[p0] = [int(ttnn.to_torch(x).flatten()[0]) for x in traces["draft"][1]]
                t_draft += time.perf_counter() - t0
                n_draft += 1
                seq.append(nxt)
                v, i = eng.step(nxt)
                t0 = time.perf_counter()
                dr.write_commit_inputs(p0, 1)
                ttnn.execute_trace(dev, traces["commit"][0], cq_id=0, blocking=False)
                ttnn.synchronize_device(dev)
                t_commit += time.perf_counter() - t0
            for k in range(1, K + 1):
                p, st = len(ids), []
                while p + k + 1 <= len(seq):
                    d = drafts[p][:k]
                    acc = 0
                    while acc < k and d[acc] == seq[p + 1 + acc]:
                        acc += 1
                    st.append(acc + 1)
                    p += acc + 1
                steps[k] += st
            print(f"{len(seq) - len(ids)} tokens: {tok.decode(seq[len(ids):])[:80]!r}", flush=True)
    finally:
        ttnn.close_device(dev)
    for k, st in steps.items():
        print(f"k={k}: {sum(st) / len(st):.2f} tokens/step over {len(st)} verify steps")
    print(f"draft (k={K}, host incl.) {t_draft / n_draft * 1e3:.2f} ms, commit {t_commit / n_draft * 1e3:.2f} ms")


if __name__ == "__main__":
    main()
