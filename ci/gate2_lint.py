"""Gate 2: static checks of the engine and kernels (CPU only).

    python ci/gate2_lint.py

1. ruff (version pinned in ci/thresholds.json) with pyflakes errors and syntax errors as failures;
2. every Python file compiles;
3. kernels: no debug printing (DPRINT / dprint.h), no watcher / assert-hang debug includes, every kernel file
   referenced by the engine exists, and no kernel file is left unreferenced.
"""
import glob
import json
import os
import py_compile
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    th = json.load(open(os.path.join(ROOT, "ci", "thresholds.json")))["gate2"]
    fails = []
    py = [p for p in glob.glob(os.path.join(ROOT, "**", "*.py"), recursive=True) if "/.lake/" not in p]
    ruff = subprocess.run(["uvx", f"ruff@{th['ruff']}", "check", "--no-cache", "--select", "F,E9", "--line-length",
                           "120", *py], capture_output=True, text=True)
    if ruff.returncode != 0:
        fails.append("ruff:\n" + ruff.stdout[-4000:] + ruff.stderr[-1000:])
    for p in py:
        try:
            py_compile.compile(p, doraise=True)
        except py_compile.PyCompileError as e:
            fails.append(f"compile: {e}")
    kdir = os.path.join(ROOT, "kernels")
    kernels = {os.path.basename(p) for p in glob.glob(os.path.join(kdir, "*.cpp"))}
    for k in sorted(kernels):
        src = open(os.path.join(kdir, k)).read()
        for pat in (r"\bDPRINT\b", r"debug/dprint\.h", r"debug/assert\.h", r"\bWAYPOINT\b"):
            if re.search(pat, src):
                fails.append(f"kernels/{k}: debug code `{pat}`")
    used = set()
    for p in glob.glob(os.path.join(ROOT, "leansonic_tt", "**", "*.py"), recursive=True):
        used |= set(re.findall(r"([a-z_0-9]+\.cpp)", open(p).read()))
    for k in sorted(used - kernels):
        fails.append(f"engine refers to missing kernel {k}")
    for k in sorted(kernels - used):
        fails.append(f"kernels/{k} is not used by the engine")
    for f in fails:
        print("FAIL", f)
    print(f"gate2: {len(py)} Python files, {len(kernels)} kernels, {'FAIL' if fails else 'ok'}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
