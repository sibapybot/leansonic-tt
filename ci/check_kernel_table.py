"""Gate 3 (resources): the programs that ran == the Lean kernel table, and the device matches the Lean laws.

    python ci/check_kernel_table.py AUDIT.json

AUDIT.json comes from a run with LSTT_AUDIT set (leansonic_tt/audit.py). Checks:
  1. every recorded program configuration is in KERNEL_TABLE (generated_spec.py, emitted from
     spec/LeanSonicTT/Inkling/KernelTable.lean, which Lean proves valid); table entries that did not run are listed
     (a warning: some variants only run with other settings);
  2. the device's L1 bank size, grid, DRAM banks and NoC coordinates are the ones Axioms.lean assumes;
  3. the engine's resident L1 (bank size - largest free block, worst bank) is within L1_RESIDENT_BUDGET_BYTES, so
     the proven per-program bound (cb_bytes <= CB_BUDGET_BYTES) really leaves the circular buffers clear.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from leansonic_tt import generated_spec as S  # noqa: E402


def canon(p):
    return json.dumps(dict(kernels=sorted(p["kernels"]), cores=p["cores"], max_x=p["max_x"], max_y=p["max_y"],
                           cb_bytes=p["cb_bytes"], cbs=sorted([list(c) for c in p["cbs"]]), fp32_acc=p["fp32_acc"]),
                      sort_keys=True)


def main():
    audit = json.load(open(sys.argv[1]))
    errors = []
    table = {canon(p) for p in S.KERNEL_TABLE}
    seen = set()
    for p in audit["programs"]:
        if "error" in p:
            errors.append(f"audit error: {p['error']}")
            continue
        c = canon(p)
        seen.add(c)
        if c not in table:
            errors.append(f"program not in the Lean kernel table: {c}")
    unused = table - seen
    d = audit.get("device", {})
    expect = dict(bank_bytes=S.L1_BANK_BYTES, grid=list(S.GRID), dram_banks=S.DRAM_BANKS, noc_x=S.NOC_X,
                  noc_y=[y + 2 for y in range(S.GRID[1])])
    for k, v in expect.items():
        if d.get(k) != v:
            errors.append(f"device {k} = {d.get(k)}, Axioms.lean assumes {v}")
    if "bank_bytes" in d:
        resident = d["bank_bytes"] - d["largest_free_per_bank"]
        if resident > S.L1_RESIDENT_BUDGET_BYTES:
            errors.append(f"resident L1 {resident} B > budget {S.L1_RESIDENT_BUDGET_BYTES} B")
    else:
        resident = None
    for e in errors:
        print("FAIL", e)
    if unused:
        print(f"note: {len(unused)} table entries did not run in this audit")
    print(f"resources: {len(seen)} programs checked against {len(table)} table entries, resident L1 {resident} B "
          f"(budget {S.L1_RESIDENT_BUDGET_BYTES}), {'FAIL' if errors else 'ok'}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
