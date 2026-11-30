"""Gate 4: is the candidate faster, slower or the same as the base? (frozen trust core)

    python ci/abba_stat_gate.py BASE_DIR CAND_DIR [--claim decode_ms|prefill_tps|short_prefill_s] [--out gate4.json]

BASE_DIR / CAND_DIR are checkouts (git worktrees) of the base and the candidate. tools/bench.py of each runs in
its own process, in ABBA order per round (A B B A), `rounds` times (ci/thresholds.json), so drift of the card
(temperature, clocks) hits both sides equally. Per metric, the relative change cand/base - 1 is estimated from
the per-round paired ratios with a percentile bootstrap (95% interval).

Fails when any metric is significantly worse than its max_regression (the whole interval beyond it), and, with
--claim, when the claimed metric's interval does not show an improvement larger than its min_claim. The limits
are per metric because the noise is: an A/A run (identical code) moved short_prefill_s by ~5% and decode_ms by
~1% (see the note in ci/thresholds.json).
"""
import argparse
import json
import os
import random
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOWER_BETTER = {"decode_ms": True, "prefill_tps": False, "short_prefill_s": True}


def bench(d, py):
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as t:
        path = t.name
    subprocess.run([py, os.path.join(d, "tools", "bench.py"), "--json", path], cwd=d, check=True,
                   stdout=subprocess.DEVNULL)
    r = json.load(open(path))
    os.unlink(path)
    print(f"  {os.path.basename(os.path.normpath(d))}: {r}", flush=True)
    return r


def ci(xs, n, rng):
    """Percentile bootstrap 95% interval of the mean of xs."""
    means = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("cand")
    ap.add_argument("--claim", choices=sorted(LOWER_BETTER), default=None)
    ap.add_argument("--out", default="gate4.json")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()
    th = json.load(open(os.path.join(ROOT, "ci", "thresholds.json")))["gate4"]
    rng = random.Random(th["seed"])
    ratios = {m: [] for m in LOWER_BETTER}
    runs = []
    for r in range(th["rounds"]):
        print(f"round {r + 1}/{th['rounds']}", flush=True)
        a1, b1, b2, a2 = bench(a.base, a.python), bench(a.cand, a.python), bench(a.cand, a.python), \
            bench(a.base, a.python)
        runs.append(dict(A1=a1, B1=b1, B2=b2, A2=a2))
        for m in LOWER_BETTER:
            ratios[m] += [b1[m] / a1[m] - 1, b2[m] / a2[m] - 1]
    res = dict(metrics={}, failures=[], runs=runs)
    for m, lower in LOWER_BETTER.items():
        lo, hi = ci(ratios[m], th["bootstrap"], rng)
        # "worse" in the metric's own direction
        worse_lo = lo if lower else -hi
        better_lo = -hi if lower else lo
        res["metrics"][m] = dict(change_mean=sum(ratios[m]) / len(ratios[m]), ci95=[lo, hi])
        if worse_lo > th["max_regression"][m]:
            res["failures"].append(f"{m}: regression {lo:+.2%}..{hi:+.2%} (limit {th['max_regression'][m]:.0%})")
        if a.claim == m and better_lo <= th["min_claim"][m]:
            res["failures"].append(f"{m}: claimed improvement not shown ({lo:+.2%}..{hi:+.2%}, needs more than "
                                   f"{th['min_claim'][m]:.0%})")
    json.dump(res, open(a.out, "w"), indent=1)
    for m, v in res["metrics"].items():
        print(f"{m}: {v['change_mean']:+.2%} (95% {v['ci95'][0]:+.2%}..{v['ci95'][1]:+.2%})")
    for f in res["failures"]:
        print("FAIL", f)
    print(f"gate4: {'FAIL' if res['failures'] else 'ok'}")
    sys.exit(1 if res["failures"] else 0)


if __name__ == "__main__":
    main()
