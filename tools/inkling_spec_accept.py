"""Acceptance of the Inkling 2 DSpark draft (mtp.safetensors) for speculative decoding, greedy and sampled.

    python tools/inkling_spec_accept.py [--new 160] [--temps 1.0,0.7] [--no-device] [--save FILE]

1. replies to a few chat prompts on the device with this checkout's engine: greedy, and sampled at each
   temperature (device top-64, fixed seeds); cached in --save (--no-device reuses them),
2. the CPU fp32 reference (ref.py) gives every position's logits, router choices and the draft's target features,
3. greedy: exact simulation (k drafts, accepted = the leading drafts equal to the device's greedy tokens),
   tokens per verify step and distinct experts per layer visit over the verified positions;
   sampled: at every anchor, the draft distributions with all earlier drafts accepted (draft_ref.logits) and the
   per-depth acceptance probability of speculative sampling a_j = sum_x min(p_j(x), q_j(x)) at temperature T
   (p: reference, q: draft); expected tokens per verify step = 1 + sum_{j<=k} prod_{i<=j} a_i.
"""
import argparse
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from leansonic_tt.paths import CACHE, MODEL_DIR as MODEL  # noqa: E402

PROMPTS = [
    ("日本の四季について、それぞれの特徴を短く説明してください。", "none"),
    ("Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.", "none"),
    ("Tell me a short story about a robot who learns to paint.", "none"),
    ("次の文章を丁寧語に直してください: 明日は雨が降るから、会議はオンラインにする。資料は前の日に送っておく。", "low"),
    ("Explain the difference between TCP and UDP in a few bullet points.", "low"),
    ("東京から大阪まで新幹線で行く場合の所要時間と、移動中にできることを教えてください。", "none"),
]
KS = (1, 2, 3, 4)


def generate(new, temps):
    import ttnn
    from transformers import AutoTokenizer

    from leansonic_tt.inkling.chat import encode
    from leansonic_tt.inkling.engine import Engine
    from leansonic_tt.inkling.generator import InklingGenerator
    from leansonic_tt.sampling import Sampler
    tok = AutoTokenizer.from_pretrained(MODEL)
    dev = ttnn.open_device(device_id=0, trace_region_size=1024 << 20, l1_small_size=24576)
    out = []
    try:
        eng = Engine(dev, MODEL, CACHE, max_seq=8192, log=lambda *a: None)
        eng.capture()
        gen = InklingGenerator(eng)
        for mode in ["greedy"] + [f"T={t}" for t in temps]:
            for j, (text, effort) in enumerate(PROMPTS):
                ids = encode(tok, [{"role": "user", "content": text}], effort)
                s = None if mode == "greedy" else Sampler(temperature=float(mode[2:]), seed=1000 + j)
                reply = list(gen.generate(ids, new, sampler=s))
                out.append(dict(mode=mode, ids=ids, reply=reply))
                print(f"{mode} {len(reply)}: {tok.decode(reply)[:100]!r}", flush=True)
    finally:
        ttnn.close_device(dev)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=int, default=160)
    ap.add_argument("--temps", default="1.0,0.7")
    ap.add_argument("--no-device", action="store_true")
    ap.add_argument("--save", default=os.path.join(ROOT, "cache", "spec_accept_seqs.pt"))
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    temps = [float(t) for t in a.temps.split(",") if t]
    if a.no_device:
        seqs = torch.load(a.save)
    else:
        seqs = generate(a.new, temps)
        os.makedirs(os.path.dirname(a.save), exist_ok=True)
        torch.save(seqs, a.save)
    torch.set_num_threads(a.threads)
    from leansonic_tt.inkling.draft_ref import DraftRef
    from leansonic_tt.inkling.ref import Reference
    ref = Reference(MODEL)
    dr = DraftRef(MODEL, ref.ck)
    visits = dr.mc["target_layer_ids"][:-1]
    nd = dr.block - 1
    greedy = {k: [] for k in KS}      # tokens per verify step
    distinct = {k: [] for k in KS}    # mean distinct experts per layer visit over the verified positions
    alphas = {}                       # mode -> list of per-anchor [a_1..a_nd]
    for s in seqs:
        ids, reply, mode = s["ids"], s["reply"], s["mode"]
        seq = ids + list(reply)
        t0 = time.perf_counter()
        tr = {}
        lg = ref.forward(seq, trace=tr)  # [T, V] soft-capped; row t predicts token t + 1
        feats = torch.cat([tr["apps"][v]["h_in"] for v in visits] + [tr["final"]], dim=-1)
        route = torch.stack([app["router_idx"] for app in tr["apps"]])  # [apps, T, 8]
        dr.set_context(feats)
        P0 = len(ids)
        if mode == "greedy":
            agree = sum(int(lg[P0 - 1 + k].argmax()) == reply[k] for k in range(len(reply))) / len(reply)
            drafts = {}
            for k in KS:
                p = P0
                while p + k + 1 <= len(seq):
                    if p not in drafts:  # the draft's own greedy chain
                        drafts[p] = dr.logits(feats, seq[p], p).argmax(-1).tolist()
                    d = drafts[p][:k]
                    acc = 0
                    while acc < k and d[acc] == seq[p + 1 + acc]:
                        acc += 1
                    greedy[k].append(acc + 1)
                    win = route[:, p:p + k + 1]
                    distinct[k].append(sum(len(set(w.flatten().tolist())) for w in win) / win.shape[0])
                    p += acc + 1
            note = f"reference/device greedy agreement {agree:.3f}"
        else:
            T = float(mode[2:])
            al = alphas.setdefault(mode, [])
            for p in range(P0, len(seq) - nd):
                q = torch.softmax(dr.logits(feats, seq[p], p, seq[p:p + nd]) / T, -1)  # depth j: token p + 1 + j
                pt = torch.softmax(lg[p:p + nd] / T, -1)  # row p + j predicts token p + 1 + j
                al.append(torch.minimum(pt, q).sum(-1).tolist())
            note = f"{len(seq) - nd - P0} anchors"
        print(f"{mode} sequence {len(seq)} tokens: {time.perf_counter() - t0:.0f}s, {note}", flush=True)
    print("\ngreedy (exact simulation):")
    for k in KS:
        st, dd = greedy[k], distinct[k]
        print(f"  k={k}: {sum(st) / len(st):.2f} tokens/step over {len(st)} steps, "
              f"{sum(dd) / len(dd):.1f} distinct experts per layer visit")
    for mode, al in alphas.items():
        A = torch.tensor(al)  # [anchors, nd]
        print(f"{mode} (expected, speculative sampling): mean a_j = "
              + " ".join(f"{v:.2f}" for v in A.mean(0).tolist()))
        cp = torch.cumprod(A, 1)
        for k in KS:
            print(f"  k={k}: {1 + cp[:, :k].sum(1).mean().item():.2f} tokens/step")


if __name__ == "__main__":
    main()
