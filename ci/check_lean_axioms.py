"""Gate 1: the Lean specification builds, proves everything without escape hatches, and the committed generated
files are exactly what it emits.

    python ci/check_lean_axioms.py          (from the repository root; needs `lake` on PATH)

1. no `sorry`, `admit`, `native_decide`, `axiom`, `unsafe`, `@[extern]`, `@[implemented_by]`, `opaque` or
   kernel-checking switches anywhere in spec/ (comments and strings excluded);
2. `lake build` succeeds;
3. `#print axioms` of every theorem uses only propext, Classical.choice and Quot.sound;
4. `lake exe leansonic-gen` reproduces leansonic_tt/generated_spec.py and kernels/include/leansonic_verified.h
   byte for byte.
"""
import glob
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEC = os.path.join(ROOT, "spec")
FORBIDDEN = [r"\bsorry\b", r"\badmit\b", r"\bnative_decide\b", r"^\s*(private\s+|protected\s+)?axiom\b",
             r"\bunsafe\b", r"@\[\s*extern", r"@\[\s*implemented_by", r"^\s*opaque\b", r"debug\.skipKernelTC",
             r"\bofReduceBool\b", r"\bTrustCore\b", r"set_option\s+maxRecDepth"]
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
GENERATED = ["leansonic_tt/generated_spec.py", "kernels/include/leansonic_verified.h"]


def strip(src):
    src = re.sub(r"/-.*?-/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.S)
    src = re.sub(r'"(\\.|[^"\\])*"', '""', src)
    return re.sub(r"--[^\n]*", "", src)


def run(cmd, **kw):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=SPEC, capture_output=True, text=True, **kw)


def main():
    fails = []
    files = sorted(glob.glob(os.path.join(SPEC, "LeanSonicTT", "**", "*.lean"), recursive=True))
    files.append(os.path.join(SPEC, "LeanSonicTT.lean"))
    theorems = []
    for f in files:
        src = strip(open(f).read())
        for pat in FORBIDDEN:
            for m in re.finditer(pat, src, flags=re.M):
                line = src[:m.start()].count("\n") + 1
                fails.append(f"{os.path.relpath(f, ROOT)}:{line}: forbidden `{m.group(0).strip()}`")
        ns = re.findall(r"^namespace\s+(\S+)", src, flags=re.M)
        for m in re.finditer(r"^theorem\s+(\S+)", src, flags=re.M):
            theorems.append((ns[-1] + "." if ns else "") + m.group(1))
    r = run(["lake", "build"])
    if r.returncode != 0:
        fails.append("lake build failed:\n" + (r.stdout + r.stderr)[-4000:])
    else:
        with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=SPEC, delete=False) as t:
            t.write("import LeanSonicTT\n" + "".join(f"#print axioms {n}\n" for n in theorems))
        try:
            r = run(["lake", "env", "lean", t.name])
        finally:
            os.unlink(t.name)
        out = r.stdout + r.stderr
        if r.returncode != 0:
            fails.append("#print axioms failed:\n" + out[-4000:])
        for m in re.finditer(r"'([^']+)' depends on axioms: \[([^\]]*)\]", out):
            used = {a.strip() for a in m.group(2).split(",") if a.strip()}
            if used - ALLOWED_AXIOMS:
                fails.append(f"{m.group(1)} depends on {sorted(used - ALLOWED_AXIOMS)}")
        reported = set(re.findall(r"'([^']+)' (?:depends on axioms|does not depend on any axioms)", out))
        for n in theorems:
            if n not in reported:
                fails.append(f"no axiom report for theorem {n}")
        print(f"checked axioms of {len(theorems)} theorems")
        before = {g: open(os.path.join(ROOT, g), "rb").read() if os.path.exists(os.path.join(ROOT, g)) else b""
                  for g in GENERATED}
        r = run(["lake", "exe", "leansonic-gen", ROOT])
        if r.returncode != 0:
            fails.append("leansonic-gen failed:\n" + (r.stdout + r.stderr)[-2000:])
        for g in GENERATED:
            now = open(os.path.join(ROOT, g), "rb").read()
            if now != before[g]:
                fails.append(f"{g} differs from what the Lean spec emits (run `lake exe leansonic-gen ..` in spec/ "
                             f"and commit it)")
    for f in fails:
        print("FAIL", f)
    print(f"gate1: {len(files)} Lean files, {len(theorems)} theorems, {'FAIL' if fails else 'ok'}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
