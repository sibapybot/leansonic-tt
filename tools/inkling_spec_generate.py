"""Greedy speculative decoding with the device draft (draft.py) and the verify step (Engine.verify): tokens per
second against plain greedy decoding, and the check that both produce the same tokens.

    python tools/inkling_spec_generate.py [--k 2] [--new 160]

Per prompt: the prompt one decode step per token (each committed to the draft's context); plain greedy decoding
of --new tokens (timed); then from the same prompt state, speculative cycles (timed): the draft proposes k tokens
after the anchor, one verify step of k + 1 tokens, the kept prefix + the target's next token, the kept rows
committed to the draft, the conv-history slot of the kept count read by the next step.
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.inkling_spec_accept import PROMPTS  # noqa: E402


def greedy(v, i):
    """argmax of a (values, ids) top-k; among equal maxima the lowest id (as InklingGenerator)."""
    return int(i[v == v[0]].min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--new", type=int, default=160)
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--profile", action="store_true", help="host wall time per phase of a cycle (synchronizing)")
    ap.add_argument("--fast", action="store_true",
                    help="pipelined cycles: the draft writes the verify tokens on the device, one read per cycle, the "
                         "next cycle's inputs prepared for every kept count while the device runs")
    ap.add_argument("--policy", action="store_true",
                    help="per cycle the best of the suffix (n-gram) drafter and DSpark at depth 1..3 (implies --fast)")
    a = ap.parse_args()
    if a.policy:
        a.fast, a.k = True, 3
    import ttnn
    from transformers import AutoTokenizer

    from leansonic_tt.inkling.chat import encode
    from leansonic_tt.inkling.draft import Draft
    from leansonic_tt.inkling.engine import Engine
    from leansonic_tt.inkling.spec_policy import DraftPolicy, SuffixDrafter
    from leansonic_tt.paths import CACHE, MODEL_DIR
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    K, T = a.k, a.k + 1
    dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=1024 << 20)
    tot = dict(plain_t=0.0, plain_n=0, spec_t=0.0, spec_n=0, cycles=0, same=0)
    try:
        eng = Engine(dev, MODEL_DIR, CACHE, max_seq=8192, log=lambda *_: None, prefill=False)
        dr = Draft(eng)
        eng.set_feature_apps(dr.visits)
        eng.init_verify(tuple(range(2, K + 2)) if a.policy else (T,))
        dr.write_commit_inputs(0, 1)  # compile the draft before any trace exists
        dr.commit(eng.FEATS)
        dr.write_inputs(0, 1)
        depths = list(range(1, K + 1)) if a.policy else [K]
        for k_ in depths:
            dr.forward(k_, out_tok=eng.TOK if a.fast else None)
        ttnn.synchronize_device(dev)
        eng.capture()
        tr = {}
        progs = [("commit", lambda: dr.commit(eng.FEATS))] + [
            ("draft" if k_ == K else f"draft{k_}", lambda k_=k_: dr.forward(k_, out_tok=eng.TOK if a.fast else None))
            for k_ in depths]
        for name, fn in progs:
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            out = fn()
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            tr[name] = (tid, out)
        ttnn.synchronize_device(dev)
        run = lambda name: ttnn.execute_trace(dev, tr[name][0], cq_id=0, blocking=False)
        for text, effort in PROMPTS[:a.prompts]:
            ids = encode(tok, [{"role": "user", "content": text}], effort)
            eng.reset()
            v = i = None
            for p, t in enumerate(ids):  # the prompt, committed to the draft position by position
                v, i = eng.step(t)
                dr.write_commit_inputs(p, 1)
                run("commit")
            eng.snapshot_save()
            first = greedy(v, i)
            # plain greedy
            out, nxt = [], first
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            while len(out) < a.new:
                out.append(nxt)
                v, i = eng.step(nxt)
                nxt = greedy(v, i)
            tot["plain_t"] += time.perf_counter() - t0
            tot["plain_n"] += len(out)
            # speculative (the draft context of the prompt is unchanged: plain decoding committed nothing)
            eng.snapshot_load()
            spec, anchor, p = [], first, len(ids)
            rslot, bank = 0, 0
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            prof = {}
            mark = [time.perf_counter()]

            def lap(name):
                if a.profile:
                    ttnn.synchronize_device(dev)
                    t = time.perf_counter()
                    prof[name] = prof.get(name, 0.0) + t - mark[0]
                    mark[0] = t
            if a.policy:
                sd, pol = SuffixDrafter(), DraftPolicy(K=K)
                sd.extend(ids)
                nxt_in = dict(commit=[], dpos=dr.pos_host(p), vpos={T_: eng.verify_pos_host(p, T_) for T_ in range(2, K + 2)})
                commit = False
            while a.policy and len(spec) < a.new:
                prop, n_ = sd.propose(anchor, K)
                src, k_ = pol.choose(len(prop), n_)
                T_ = k_ + 1
                wbase = 1 + 4 * bank
                ins = nxt_in["commit"] + nxt_in["vpos"][T_] + eng.slots_host(rslot, wbase)
                if src.startswith("suffix"):
                    drafts = prop[:k_]
                    ids_ = torch.full((1, 32), eng.cfg.vocab_unpadded, dtype=torch.int32)
                    ids_[0, :T_] = torch.tensor([anchor] + drafts, dtype=torch.int32)
                    ins += [(eng.TOK, ttnn.from_torch(ids_, dtype=ttnn.uint32))]
                else:
                    ins += nxt_in["dpos"] + dr.tok_host(anchor)
                dr.put(ins)
                if commit:
                    run("commit")
                if src == "dspark":
                    run("draft" if k_ == K else f"draft{k_}")
                ttnn.execute_trace(dev, eng.vtraces[T_][0], cq_id=0, blocking=False)
                cand = [dict(commit=dr.commit_host(p, kp + 1), dpos=dr.pos_host(p + kp + 1),
                             vpos={t2: eng.verify_pos_host(p + kp + 1, t2) for t2 in range(2, K + 2)})
                        for kp in range(T_)]
                if src == "dspark":
                    drafts = ttnn.to_torch(eng.TOK).flatten()[1:T_].tolist()
                rows = eng.read_topk(eng.vtraces[T_][1], T_)
                kept = 0
                while kept < k_ and greedy(*rows[kept]) == drafts[kept]:
                    kept += 1
                pol.update(src, k_, kept)
                key = f"{src}{k_}"
                tot.setdefault("choice", {}).setdefault(key, [0, 0])
                tot["choice"][key][0] += 1
                tot["choice"][key][1] += kept + 1
                if prop:
                    tot["suffix_avail"] = tot.get("suffix_avail", 0) + 1
                sd.extend([anchor] + drafts[:kept])
                spec += [anchor] + drafts[:kept]
                anchor = greedy(*rows[kept])
                p += kept + 1
                rslot, bank = wbase + kept, 1 - bank
                nxt_in, commit = cand[kept], True
                tot["cycles"] += 1
                tot[src] = tot.get(src, 0) + 1
            if a.fast and not a.policy:
                pending = dr.pos_host(p) + eng.verify_pos_host(p, T)  # the first cycle: nothing to commit
                commit = False
            while a.fast and not a.policy and len(spec) < a.new:
                wbase = 1 + 4 * bank
                dr.put(pending + dr.tok_host(anchor) + eng.slots_host(rslot, wbase))
                if commit:
                    run("commit")
                run("draft")  # writes [anchor, drafts] into the verify input
                ttnn.execute_trace(dev, eng.vtraces[T][0], cq_id=0, blocking=False)
                # while the device runs: the next cycle's inputs for every kept count
                cand = [dr.commit_host(p, kp + 1) + dr.pos_host(p + kp + 1) + eng.verify_pos_host(p + kp + 1, T)
                        for kp in range(K + 1)]
                drafts = ttnn.to_torch(eng.TOK).flatten()[1:K + 1].tolist()
                rows = eng.read_topk(eng.vtraces[T][1], T)
                kept = 0
                while kept < K and greedy(*rows[kept]) == drafts[kept]:
                    kept += 1
                spec += [anchor] + drafts[:kept]
                anchor = greedy(*rows[kept])
                p += kept + 1
                rslot, bank = wbase + kept, 1 - bank
                pending, commit = cand[kept], True
                tot["cycles"] += 1
            while not a.fast and len(spec) < a.new:
                dr.write_inputs(anchor, p)
                lap("draft inputs")
                run("draft")
                lap("draft (device)")
                drafts = [int(ttnn.to_torch(x).flatten()[0]) for x in tr["draft"][1]]
                lap("draft read")
                eng.pos = p
                wbase = 1 + 4 * bank
                eng.set_slots(rslot, wbase)
                eng.write_verify_inputs([anchor] + drafts, p)
                lap("verify inputs")
                ttnn.execute_trace(dev, eng.vtraces[T][0], cq_id=0, blocking=False)
                lap("verify (device)")
                rows = eng.read_topk(eng.vtraces[T][1], T)
                lap("verify read")
                kept = 0
                while kept < K and greedy(*rows[kept]) == drafts[kept]:
                    kept += 1
                spec += [anchor] + drafts[:kept]
                dr.write_commit_inputs(p, kept + 1)
                lap("commit inputs")
                run("commit")
                lap("commit (device)")
                anchor = greedy(*rows[kept])
                p += kept + 1
                rslot, bank = wbase + kept, 1 - bank
                tot["cycles"] += 1
            ttnn.synchronize_device(dev)
            tot["spec_t"] += time.perf_counter() - t0
            eng.sync_hist(rslot)  # the kept slot back to the decode / prefill histories
            if a.profile:
                cyc = tot["cycles"]
                print("  per cycle: " + ", ".join(f"{k} {v / cyc * 1e3:.2f} ms" for k, v in prof.items()), flush=True)
            spec = spec[:a.new]
            tot["spec_n"] += len(spec)
            same = spec == out
            tot["same"] += int(same)
            print(f"{len(out)} tokens: same as plain {same}; {tok.decode(spec[:60])[:90]!r}", flush=True)
    finally:
        ttnn.close_device(dev)
    pt, st_ = tot["plain_n"] / tot["plain_t"], tot["spec_n"] / tot["spec_t"]
    if a.policy:
        print(f"policy cycles: dspark {tot.get('dspark', 0)}, suffix {tot.get('suffix', 0)}, suffix proposals "
              f"{tot.get('suffix_avail', 0)}; tokens per cycle by choice: "
              + ", ".join(f"{k} {v[0]}x {v[1] / v[0]:.2f}" for k, v in sorted(tot["choice"].items())))
    print(f"plain greedy: {pt:.1f} tok/s; speculative {'policy' if a.policy else f'k={K}'}: {st_:.1f} tok/s ({st_ / pt:.2f}x), "
          f"{tot['spec_n'] / tot['cycles']:.2f} tokens per cycle, outputs equal {tot['same']}/{a.prompts}")


if __name__ == "__main__":
    main()
