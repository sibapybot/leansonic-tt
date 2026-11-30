# leansonic-tt: rules for autonomous agents

Inkling 2 Mini inference on one Tenstorrent Blackhole card (P150A), with a Lean 4 trust core and mechanical
merge gates. Humans own the trust core; agents improve everything else. A PR is merged when Gates 0-4 pass,
without human review, so the gates are the only reviewer: never try to make a gate pass by weakening what it
checks.

## Zones

Trust core (Gate 0 rejects any change from an autonomous PR):
- `spec/LeanSonicTT/Axioms.lean` (hardware laws, L1 budget), `spec/LeanSonicTT/Proofs/*`,
  `spec/LeanSonicTT/Inkling/Model.lean`, `spec/LeanSonicTT/Emit.lean`, `spec/LeanSonicTT.lean`, lake files
- `ci/*` (gate scripts, goldens, thresholds), `.github/*`, `CODEOWNERS`, this file

Autonomous zone: `leansonic_tt/**`, `kernels/**`, `server.py`, `tools/**`, `docs/**`, `webui/**`,
`spec/LeanSonicTT/Inkling/KernelTable.lean` (generated), new Lean files that only add theorems.

## What each gate checks

- Gate 0 `ci/check_immutable_core.py`: no trust-core path changed.
- Gate 1 `ci/check_lean_axioms.py`: `lake build` passes; no `sorry` / `native_decide` / `axiom` / `unsafe` /
  `extern` / `implemented_by`; every theorem uses only propext, Classical.choice, Quot.sound;
  `leansonic_tt/generated_spec.py` and `kernels/include/leansonic_verified.h` equal what `lake exe leansonic-gen`
  emits.
- Gate 2 `ci/gate2_lint.py`: ruff (F, E9), every file compiles, no debug prints in kernels, no missing or unused
  kernel files.
- Gate 3 `ci/gate3_parity.py` (device): top-1 agreement and logit pcc against the fp32 CPU reference on the
  golden sequences; bit-identical repeat runs; the server path equals direct engine calls; every program that
  ran is in the Lean kernel table and the measured L1 state fits the Lean budget.
- Gate 4 `ci/abba_stat_gate.py` (device): ABBA rounds of `tools/bench.py` against the base; no metric may be
  significantly slower than its limit (2% decode / prefill, 10% short prefill); with label
  `perf:<metric>` the claimed metric must be significantly faster by more than its min_claim.

## Workflow for a kernel or engine change

1. Make the change. Run Gate 2 locally: `python3 ci/gate2_lint.py`.
2. If a program's circular buffers, cores or kernels changed, regenerate the kernel table from an audit run:
   `LSTT_AUDIT=/tmp/a.json $PY tools/inkling_check.py --prefill --traced --gen 16` (and any other paths that
   run the changed program), then `python3 tools/gen_kernel_table.py /tmp/a.json ...`, then in `spec/`:
   `lake build && lake exe leansonic-gen ..`. If the proof fails, the program does not fit the L1 budget: shrink
   it; the budget itself is a human decision.
3. Device gates (when you have the card): `python3 ci/device_lock.py -- $PY ci/gate3_parity.py` and
   `python3 ci/device_lock.py -- $PY ci/abba_stat_gate.py <base worktree> .`.

`$PY` is the tt-metal Python (`vars.LSTT_PYTHON` in CI); `TT_METAL_HOME` / `PYTHONPATH` point at tt-metal.

## Device pitfalls (from experience; see also docs/ttnn-notes.md)

- Run every trace variant once before the first `begin_trace_capture` (programs compiled while a trace exists
  can corrupt it and hang the device). No host writes inside a capture.
- Compute kernels with mixed input formats: in0 -> SrcB, in1 -> SrcA; call `compute_kernel_hw_startup` /
  `reconfig_data_format` with (in1_cb, in0_cb).
- Use fp32 accumulation (`fp32_dest_acc_en`) for long-K matmuls (K >= 1152): bf16 accumulation biases outputs.
- Multicasts must not straddle NoC columns 8-9 (`mcastSafe` in Axioms.lean): split full-width rectangles.
- One TensorAccessor per buffer; sharing one across buffers breaks for sharded tensors.
- A hang needs `tt-smi -r 0`; gates exit with code 75 on a device timeout.
