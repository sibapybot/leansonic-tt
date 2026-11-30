"""Build the Gate 3 goldens (ci/goldens/reference.pt) from ci/goldens/prompts.json. Human-run only: the goldens are
part of the frozen trust core (ci/), autonomous changes cannot touch them.

    python tools/make_goldens.py

1. device: each prompt is prefilled and continued greedily for `continuation_tokens` tokens; this fixes the token
   sequence that Gate 3 feeds teacher-forced (any fixed sequence works, the device only chooses a natural one);
2. CPU: the fp32 reference (leansonic_tt/inkling/ref.py) runs each full sequence once and keeps, at every position
   from the last prompt token on, its top-256 logits (ids and values).
"""
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from leansonic_tt.paths import CACHE, MODEL_DIR  # noqa: E402


def prompt_ids(tok, p):
    if p["chat"]:
        from leansonic_tt.inkling.chat import encode
        return list(encode(tok, [{"role": "user", "content": p["text"]}], None, None))
    return tok.encode(p["text"], add_special_tokens=False)


def main():
    import ttnn
    from transformers import AutoTokenizer

    from leansonic_tt.inkling.engine import Engine
    from leansonic_tt.inkling.ref import Reference

    spec = json.load(open(os.path.join(ROOT, "ci", "goldens", "prompts.json")))
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    n = spec["continuation_tokens"]
    seqs = []
    dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=1024 << 20)
    try:
        eng = Engine(dev, MODEL_DIR, CACHE, max_seq=8192)
        eng.capture()
        for p in spec["prompts"]:
            ids = prompt_ids(tok, p)
            eng.reset()
            vals, idx = eng.prefill(ids, logits=True)
            cont = []
            for _ in range(n):
                t = int(idx[0])
                cont.append(t)
                vals, idx = eng.step(t, logits=True)
            seqs.append(dict(name=p["name"], prompt=ids, cont=cont))
            print(f"{p['name']}: {len(ids)} prompt tokens, continuation {tok.decode(cont)!r}", flush=True)
    finally:
        ttnn.close_device(dev)
    torch.set_num_threads(os.cpu_count() or 8)
    ref = Reference(MODEL_DIR)
    for s in seqs:
        full = s["prompt"] + s["cont"]
        lg = ref.forward(full)  # [len, vocab] fp32
        P = len(s["prompt"])
        rows = lg[P - 1:P - 1 + len(s["cont"])]
        v, i = rows.topk(256, dim=-1)
        s["ref_vals"], s["ref_ids"] = v.float().contiguous(), i.int().contiguous()
        print(f"{s['name']}: reference done", flush=True)
    torch.save(dict(model=os.path.basename(os.path.normpath(MODEL_DIR)), seqs=seqs),
               os.path.join(ROOT, "ci", "goldens", "reference.pt"))


if __name__ == "__main__":
    main()
