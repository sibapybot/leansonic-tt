"""Gate 3: device parity on the P150A (frozen trust core; autonomous PRs cannot change this file).

    python ci/gate3_parity.py [--out gate3.json]

Loads the engine with the resource audit on (LSTT_AUDIT), then checks, against ci/goldens/reference.pt and the
limits in ci/thresholds.json:

  accuracy     every golden sequence is prefilled (traced, T rows per step) and then fed teacher-forced one token
               per decode step; at each position the device top-64 is compared with the fp32 CPU reference:
               top-1 agreement where the reference is decisive (top-2 gap >= decisive_gap), and the pcc of the
               device logits with the reference logits of the same ids
  determinism  the first sequence run a second time gives bit-identical top-k values and ids at every position
  serving      the server path (InklingGenerator: snapshot / reuse logic) and the direct engine calls give the same
               greedy tokens and bit-identical top-k rows
  resources    ci/check_kernel_table.py: every program that ran is in the Lean kernel table, and the measured L1
               state matches the Lean budget

Exit code 0 only when every check passes. The metrics go to --out (JSON).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def pcc(a, b):
    a, b = a.double(), b.double()
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def compare(vals, idx, ref_v, ref_i, gap_min):
    """(decisive, top-1 agree, pcc) of one position. Device ids missing from the reference top-256 are skipped."""
    rmap = {int(i): float(v) for v, i in zip(ref_v.tolist(), ref_i.tolist())}
    dv, rv = [], []
    for v, i in zip(vals.tolist(), idx.tolist()):
        if int(i) in rmap:
            dv.append(v)
            rv.append(rmap[int(i)])
    decisive = float(ref_v[0] - ref_v[1]) >= gap_min
    agree = int(idx[0]) == int(ref_i[0])
    return decisive, agree, pcc(torch.tensor(dv), torch.tensor(rv)) if len(dv) >= 8 else float("nan")


def run_seq(eng, s):
    """Teacher-forced pass: rows (vals, ids) at every continuation position."""
    eng.reset()
    rows = [eng.prefill(s["prompt"], logits=True)]
    for t in s["cont"][:-1]:
        rows.append(eng.step(t, logits=True))
    return [(v.clone(), i.clone()) for v, i in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="gate3.json")
    ap.add_argument("--max-seq", type=int, default=8192)
    a = ap.parse_args()
    th = json.load(open(os.path.join(ROOT, "ci", "thresholds.json")))["gate3"]
    gold = torch.load(os.path.join(ROOT, "ci", "goldens", "reference.pt"))
    audit_path = os.path.join(tempfile.mkdtemp(prefix="lstt-audit-"), "audit.json")
    os.environ["LSTT_AUDIT"] = audit_path

    import ttnn

    from leansonic_tt import audit
    from leansonic_tt.inkling.engine import Engine
    from leansonic_tt.inkling.generator import PREFILL_MIN, InklingGenerator
    from leansonic_tt.paths import CACHE, MODEL_DIR

    res = dict(sequences={}, failures=[])
    fail = res["failures"].append
    t0 = time.perf_counter()
    dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=1024 << 20)
    try:
        eng = Engine(dev, MODEL_DIR, CACHE, max_seq=a.max_seq)
        eng.capture()
        res["load_s"] = round(time.perf_counter() - t0, 1)
        first = None
        for s in gold["seqs"]:
            rows = run_seq(eng, s)
            first = first or rows
            dec = agree = 0
            pccs = []
            for k, (v, i) in enumerate(rows):
                d, g, p = compare(v, i, s["ref_vals"][k], s["ref_ids"][k], th["decisive_gap"])
                dec += d
                agree += d and g
                pccs.append(p)
            m = dict(positions=len(rows), decisive=dec, top1_decisive=agree / max(dec, 1),
                     pcc_mean=sum(pccs) / len(pccs), pcc_min=min(pccs))
            res["sequences"][s["name"]] = m
            if m["top1_decisive"] < th["top1_decisive_min"]:
                fail(f"{s['name']}: top-1 agreement {m['top1_decisive']:.3f} < {th['top1_decisive_min']}")
            if m["pcc_mean"] < th["pcc_mean_min"] or m["pcc_min"] < th["pcc_min_min"]:
                fail(f"{s['name']}: pcc mean {m['pcc_mean']:.4f} / min {m['pcc_min']:.4f}")
        # determinism: the first sequence again
        again = run_seq(eng, gold["seqs"][0])
        same = all(torch.equal(v1, v2) and torch.equal(i1, i2) for (v1, i1), (v2, i2) in zip(first, again))
        res["determinism"] = same
        if not same:
            fail("determinism: a second run of the first sequence differs")
        # serving: InklingGenerator (server path) vs direct engine calls that take the same route (prefill for
        # prompts of PREFILL_MIN tokens or more, else one decode step per token); then the same request again,
        # which restores the post-prompt snapshot, must repeat the reply bit for bit
        s = gold["seqs"][0]
        n = len(s["cont"])
        eng.reset()
        if len(s["prompt"]) >= PREFILL_MIN:
            v, i = eng.prefill(s["prompt"], logits=True)
        else:
            for k, t in enumerate(s["prompt"]):
                out = eng.step(t, logits=k == len(s["prompt"]) - 1)
            v, i = out
        direct, drows = [], []
        for _ in range(n):
            drows.append((v.clone(), i.clone()))
            t = int(i[0])
            direct.append(t)
            v, i = eng.step(t, logits=True)
        gen = InklingGenerator(eng, eos=())
        replies = []
        for _ in range(2):
            rows, st = [], {}
            toks = list(gen.generate(s["prompt"], n, stats=st,
                                     row_cb=lambda vv, ii, rows=rows: rows.append((vv.clone(), ii.clone()))))
            replies.append((toks, rows, st.get("reuse")))

        def same_rows(r1, r2):
            return len(r1) == len(r2) and all(torch.equal(a1, a2) and torch.equal(b1, b2)
                                              for (a1, b1), (a2, b2) in zip(r1, r2))
        res["serving_parity"] = replies[0][0] == direct and same_rows(replies[0][1], drows)
        res["snapshot_reuse"] = dict(reuse=replies[1][2], same=replies[1][0] == direct and
                                     same_rows(replies[1][1], drows))
        if not res["serving_parity"]:
            fail("serving: InklingGenerator differs from the direct engine calls")
        if replies[1][2] != "snapshot" or not res["snapshot_reuse"]["same"]:
            fail(f"serving: the repeated request (reuse {replies[1][2]}) differs from the first")
    finally:
        audit.dump()
        ttnn.close_device(dev)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "ci", "check_kernel_table.py"), audit_path],
                       capture_output=True, text=True)
    res["resources"] = r.stdout.strip().splitlines()[-1:] if r.stdout.strip() else []
    if r.returncode != 0:
        fail("resources: " + (r.stdout + r.stderr).strip()[-2000:])
    res["audit"] = audit_path
    res["seconds"] = round(time.perf_counter() - t0, 1)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))
    sys.exit(1 if res["failures"] else 0)


if __name__ == "__main__":
    main()
