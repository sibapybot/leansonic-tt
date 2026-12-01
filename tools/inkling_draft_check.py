"""Device draft (draft.py) against the CPU reference (draft_ref.py) on random target features.

    python tools/inkling_draft_check.py [--ctx 40]
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=40)
    ap.add_argument("--anchor", type=int, default=1000)
    ap.add_argument("--time", action="store_true", help="also time the traced draft (k = 1..3) and a commit")
    a = ap.parse_args()
    import ttnn

    from leansonic_tt.inkling.draft import Draft
    from leansonic_tt.inkling.draft_ref import DraftRef
    from leansonic_tt.inkling.engine import Engine
    from leansonic_tt.paths import CACHE, MODEL_DIR
    torch.manual_seed(0)
    P, H = a.ctx, 2304
    feats = torch.randn(P, 4 * H)
    dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=256 << 20)
    try:
        eng = Engine(dev, MODEL_DIR, CACHE, max_seq=8192, log=lambda *_: None, prefill=False)
        dr = Draft(eng)
        for p in range(0, P, 32):
            n = min(32, P - p)
            f = torch.zeros(1, 1, 32, 4 * H)
            f[0, 0, :n] = feats[p:p + n]
            dr.write_commit_inputs(p, n)
            dr.commit(ttnn.from_torch(f, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev))
        dr.write_inputs(a.anchor, P)
        hid = ttnn.to_torch(dr.hidden()).float()[0, 0, :dr.B]
        dr.dbg = []
        toks = [int(ttnn.to_torch(t).flatten()[0]) for t in dr.forward(3)]
        g = lambda t: None if t is None else ttnn.to_torch(t).float().reshape(-1, t.shape[-1])[0]
        dbg = [{k: g(v) for k, v in d.items()} for d in dr.dbg]
        dr.dbg = None
        if a.time:
            import time
            fz = ttnn.from_torch(torch.zeros(1, 1, 32, 4 * H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            runs = {f"draft k={k}": (lambda k=k: dr.forward(k)) for k in (1, 2, 3)}
            runs["commit (4 rows)"] = lambda: dr.commit(fz)
            dr.write_commit_inputs(P, 4)
            for name, fn in runs.items():  # compile all first, then capture
                fn()
            ttnn.synchronize_device(dev)
            for name, fn in runs.items():
                tid = ttnn.begin_trace_capture(dev, cq_id=0)
                fn()
                ttnn.end_trace_capture(dev, tid, cq_id=0)
                ttnn.synchronize_device(dev)
                t = time.perf_counter()
                for _ in range(20):
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(dev)
                print(f"time {name}: {(time.perf_counter() - t) / 20 * 1e3:.2f} ms", flush=True)
                ttnn.release_trace(dev, tid)
    finally:
        ttnn.close_device(dev)
    from leansonic_tt.inkling.weights import Checkpoint
    ref = DraftRef(MODEL_DIR, Checkpoint(MODEL_DIR))
    ref.set_context(feats)
    want = ref.hidden(a.anchor, P)
    for r in range(dr.B):
        x, y = hid[r], want[r]
        pcc = torch.corrcoef(torch.stack([x, y]))[0, 1].item()
        print(f"row {r}: pcc {pcc:.5f}, max |d| {(x - y).abs().max():.3f}, |ref| {y.abs().max():.2f}")
    # reference recurrence with the device's picks
    mh = "markov_head."
    W, b, r = ref.w[mh + "rnn_proj.weight"], ref.w[mh + "rnn_proj.bias"], ref.rank
    hidr = ref.hidden(a.anchor, P)[1:]
    f_rnn = ref.mix(feats[P - 1:P], ref.L, ref.w[mh + "dflare_norm.weight"])
    ctx = torch.cat([hidr, f_rnn.expand_as(hidr)], dim=-1) @ W[:, 2 * r:].T + b
    state = torch.zeros(r)
    prev = a.anchor
    for i, d in enumerate(dbg):
        w1 = ref.w[mh + "markov_w1.weight"][prev]
        raw = ctx[i] + torch.cat([state, w1]) @ W[:, :2 * r].T
        cmp = lambda x, y: f"pcc {torch.corrcoef(torch.stack([x, y]))[0, 1].item():.5f} max|d| {(x - y).abs().max():.3f}"
        print(f"depth {i}: w1 {cmp(d['w1'], w1)}; raw {cmp(d['raw'], raw)}"
              + ("" if d["state_in"] is None else f"; state {cmp(d['state_in'], state)}"))
        V = ref.V
        lgr = hidr[i] @ ref.lm.T + ref.fold_b + ref.fold_w @ torch.tanh(raw[2 * r:])
        fr = ref.fold_w @ torch.tanh(raw[2 * r:])
        print(f"   logits {cmp(d['lg'][:V], lgr)}, fold {cmp(d['fold'][:V], fr)}, argmax dev {int(d['lg'][:V].argmax())} "
              f"ref {int(lgr.argmax())}")
        gg = torch.sigmoid(raw[:r])
        state = gg * state + (1 - gg) * torch.tanh(raw[r:2 * r])
        prev = toks[i]
    lg = ref.logits(feats, a.anchor, P)  # its own greedy chain
    want = lg.argmax(-1).tolist()
    top2 = lg.topk(2, -1).values
    print("device drafts   ", toks)
    print("reference drafts", want)
    print("reference top-2 margins", [round(float(m), 3) for m in (top2[:, 0] - top2[:, 1])])


if __name__ == "__main__":
    main()
