"""Detailed benchmark of the engine on this card, as a Markdown report (for README / docs).

    python tools/bench_report.py [--out docs/benchmarks/<date>.md] [--json out.json]

One engine load (max_seq 32768, the server default), then:
  prefill   fresh prefill of N random tokens (traced, 512-row steps), N = 32, 512, 2048, 8192, 16384, 30720
  decode    traced greedy decode steps (lm_head on) after a prefill of N tokens, N = 512, 4096, 16384, 30720
  ttft      wall time of a 32-token prompt
Each point is measured twice after a warm-up run; the report keeps the faster run. Card, tt-metal and expert
format are recorded with the numbers.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PREFILL_N = [32, 512, 2048, 8192, 16384, 30720]
DECODE_N = [512, 4096, 16384, 30720]
DECODE_STEPS = 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    import torch
    import ttnn

    from leansonic_tt.inkling.engine import Engine
    from leansonic_tt.paths import CACHE, MODEL_DIR

    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1000, 150000, (max(PREFILL_N + DECODE_N) + DECODE_STEPS + 16,), generator=g).tolist()
    res = dict(prefill={}, decode={})
    dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=1024 << 20)
    try:
        t = time.perf_counter()
        eng = Engine(dev, MODEL_DIR, CACHE, max_seq=32768, log=lambda *_: None)
        res["load_s"] = time.perf_counter() - t
        t = time.perf_counter()
        eng.capture()
        res["capture_s"] = time.perf_counter() - t
        res["experts"] = eng.experts
        v = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM)
        res["dram_used_gib"] = v.total_bytes_allocated_per_bank * v.num_banks / (1 << 30)

        def prefill(n):
            eng.reset()
            t = time.perf_counter()
            out = eng.prefill(ids[:n], logits=True)
            ttnn.synchronize_device(dev)
            return time.perf_counter() - t, out

        prefill(512)  # warm-up
        for n in PREFILL_N:
            best = min(prefill(n)[0] for _ in range(2))
            res["prefill"][n] = dict(seconds=best, tps=n / best)
            print(f"prefill {n}: {best:.3f} s ({n / best:.0f} tok/s)", flush=True)
        for n in DECODE_N:
            runs = []
            for _ in range(2):
                _, (vals, idx) = prefill(n)
                for _ in range(4):
                    vals, idx = eng.step(int(idx[0]), logits=True)
                t = time.perf_counter()
                for _ in range(DECODE_STEPS):
                    vals, idx = eng.step(int(idx[0]), logits=True)
                runs.append((time.perf_counter() - t) / DECODE_STEPS)
            ms = min(runs) * 1e3
            res["decode"][n] = dict(ms=ms, tps=1e3 / ms)
            print(f"decode @{n}: {ms:.2f} ms/step ({1e3 / ms:.1f} tok/s)", flush=True)
    finally:
        ttnn.close_device(dev)
    res["ttft_32_s"] = res["prefill"][32]["seconds"]
    tt = os.environ.get("TT_METAL_HOME", "")
    res["tt_metal"] = os.path.basename(os.path.normpath(tt)) if tt else "?"
    res["commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                   text=True).stdout.strip()
    res["date"] = datetime.date.today().isoformat()
    md = report(res)
    print(md)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        open(a.out, "w").write(md)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


def report(r):
    lines = [f"Measured {r['date']} at commit `{r['commit']}` on one Tenstorrent Blackhole P150A, {r['tt_metal']}, "
             f"experts {r['experts']}, other weights bfp8, max_seq 32768 (`tools/bench_report.py`).", "",
             "| Prompt tokens | Prefill time | Prefill tok/s |", "| ---: | ---: | ---: |"]
    for n, p in r["prefill"].items():
        lines.append(f"| {int(n):,} | {p['seconds']:.2f} s | {p['tps']:,.0f} |")
    lines += ["", "| Context (tokens) | Decode ms/token | Decode tok/s |", "| ---: | ---: | ---: |"]
    for n, d in r["decode"].items():
        lines.append(f"| {int(n):,} | {d['ms']:.1f} | {d['tps']:.1f} |")
    lines += ["", f"Engine load {r['load_s']:.0f} s (weights from the converted cache) + trace capture "
              f"{r['capture_s']:.0f} s; device DRAM in use {r['dram_used_gib']:.1f} GiB.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
