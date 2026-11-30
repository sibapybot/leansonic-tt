"""Gate 0: autonomous changes must not touch the frozen trust core.

    python ci/check_immutable_core.py BASE_REF [HEAD_REF]      (exit 1 when a protected path changed)

The trust core is what defines "correct" and "faster": the hardware laws and model facts in Lean, the emitter
that turns them into constants, the proofs, every gate script, the goldens and thresholds, the workflows. An
autonomous PR (any PR not authored by a CODEOWNERS owner; the workflow decides) may change anything else:
kernels, engine code, the kernel table, tools, docs.
"""
import fnmatch
import subprocess
import sys

PROTECTED = [
    "spec/LeanSonicTT/Axioms.lean",
    "spec/LeanSonicTT/Emit.lean",
    "spec/LeanSonicTT/Proofs/*",
    "spec/LeanSonicTT/Inkling/Model.lean",
    "spec/LeanSonicTT.lean",
    "spec/lakefile.toml",
    "spec/lake-manifest.json",
    "spec/lean-toolchain",
    "ci/*",
    ".github/*",
    "CODEOWNERS",
    "CLAUDE.md",
]


def protected(path):
    return any(fnmatch.fnmatch(path, p) or (p.endswith("/*") and path.startswith(p[:-1])) for p in PROTECTED)


def main():
    base = sys.argv[1]
    head = sys.argv[2] if len(sys.argv) > 2 else "HEAD"
    out = subprocess.run(["git", "diff", "--name-status", "-M", f"{base}...{head}"], check=True, capture_output=True,
                         text=True).stdout
    bad = []
    for line in out.splitlines():
        parts = line.split("\t")
        for p in parts[1:]:
            if protected(p):
                bad.append(f"{parts[0]} {p}")
    for b in bad:
        print("FAIL protected path changed:", b)
    print(f"gate0: {len(out.splitlines())} changed paths, {len(bad)} protected, {'FAIL' if bad else 'ok'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
