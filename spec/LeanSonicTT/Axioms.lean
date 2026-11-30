/-
  LeanSonicTT — Layer 1 Immutable Trust Core (`Axioms.lean`)
  ============================================================================
  The resource laws of one Tenstorrent Blackhole card (P150A, tt-metal v0.81.1) that every program of the
  engine must obey, and the budget the engine is allowed to use. Everything here is a constructive definition
  (`def`, `structure`, `inductive`); `axiom`, `sorry` and `native_decide` are rejected anywhere in `spec/` by
  Gate 1 (`ci/check_lean_axioms.py`).

  Autonomous PRs cannot change this file (Gate 0, `ci/check_immutable_core.py`): an agent may change kernels and
  the kernel table (`Inkling/KernelTable.lean`), but the table must then still satisfy these laws, and Gate 3
  checks on the device that the table is what really runs.

  Where a number is a measurement and not a datasheet value, the comment says how it was measured; Gate 3
  re-measures it on every run and fails when the device disagrees.
-/

namespace LeanSonicTT

/-! ## 1. Tensix L1 (per core) -/

/-- L1 SRAM per Tensix core (`MEM_L1_SIZE` in `blackhole/dev_mem_map.h`). -/
def l1Bytes : Nat := 1536 * 1024

/-- `l1_small_size` the engine opens the device with (the L1_SMALL region, carved out of every bank). -/
def l1SmallBytes : Nat := 24576

/-- Bytes below the allocator's L1 bank on a worker core: firmware, mailboxes, kernel-config ring.
  Measured: `ttnn.get_memory_view(dev, L1).total_bytes_per_bank` = 1436544 with `l1_small_size` 24576,
  so 1572864 - 1436544 - 24576. Gate 3 fails if the device reports another bank size. -/
def l1ReservedBaseBytes : Nat := 111744

/-- The L1 bank of the allocator: circular buffers grow up from its bottom, L1 buffers (tensors) come down from
  its top. A program's circular buffers must not reach the lowest L1 buffer on any of its cores. -/
def l1BankBytes : Nat := l1Bytes - l1ReservedBaseBytes - l1SmallBytes

theorem l1BankBytes_eq : l1BankBytes = 1436544 := by decide

/-- L1 address alignment (`LOG_BASE_2_OF_L1_ALIGNMENT` = 4). -/
def l1Alignment : Nat := 16

/-- DRAM address alignment (`LOG_BASE_2_OF_DRAM_ALIGNMENT` = 6). -/
def dramAlignment : Nat := 64

/-- Circular buffers per core on Blackhole (`NUM_CIRCULAR_BUFFERS`). -/
def numCircularBuffers : Nat := 64

/-! ## 2. The card -/

/-- Worker grid of the P150A (`compute_with_storage_grid_size`). -/
def gridX : Nat := 11
def gridY : Nat := 10

def workerCores : Nat := gridX * gridY

theorem workerCores_eq : workerCores = 110 := by decide

/-- DRAM banks of the P150A (`dram_grid_size().x`). -/
def dramBanks : Nat := 8

/-- NoC 0 x coordinate of logical worker column `x`: worker columns 1..7 and 10..16 on the NoC; NoC columns 8
  and 9 hold the DRAM and ARC/PCIe tiles, which no multicast may cover. (`worker_core_from_logical_core`.) -/
def nocX (x : Nat) : Nat := if x < 7 then x + 1 else x + 3

/-- NoC 0 y coordinate of logical worker row `y`. -/
def nocY (y : Nat) : Nat := y + 2

/-- A multicast to the logical columns `x0..x1` is a NoC rectangle `nocX x0 .. nocX x1`; it is safe only when it
  does not straddle the non-worker columns 8 and 9. -/
def mcastSafe (x0 x1 : Nat) : Bool := x0 ≤ x1 && x1 < gridX && (x1 < 7 || 7 ≤ x0)

/-! ## 3. Tiles and data formats -/

/-- Data formats a circular buffer of the engine may hold. -/
inductive DataFormat where
  | bf16 | fp32 | bfp8 | bfp4 | uint32 | int32 | uint16 | uint8
  deriving Repr, DecidableEq

/-- Elements of one tile (32 x 32). -/
def tileElems : Nat := 32 * 32

/-- Block-float formats share one 8-bit exponent per 16 values (one row of a 16 x 16 face). -/
def DataFormat.isBlockFloat : DataFormat → Bool
  | .bfp8 => true
  | .bfp4 => true
  | _ => false

/-- Bytes of one 32 x 32 tile. Block floats: mantissas + one exponent byte per 16 values. -/
def DataFormat.tileBytes : DataFormat → Nat
  | .bf16 => tileElems * 2
  | .fp32 => tileElems * 4
  | .bfp8 => tileElems + tileElems / 16
  | .bfp4 => tileElems / 2 + tileElems / 16
  | .uint32 => tileElems * 4
  | .int32 => tileElems * 4
  | .uint16 => tileElems * 2
  | .uint8 => tileElems

theorem bf16_tile : DataFormat.bf16.tileBytes = 2048 := by decide
theorem fp32_tile : DataFormat.fp32.tileBytes = 4096 := by decide
theorem bfp8_tile : DataFormat.bfp8.tileBytes = 1088 := by decide
theorem bfp4_tile : DataFormat.bfp4.tileBytes = 576 := by decide

/-- Every tile size is a multiple of the L1 alignment, so tile-paged buffers keep every page aligned. -/
theorem tileBytes_aligned (f : DataFormat) : f.tileBytes % l1Alignment = 0 := by
  cases f <;> decide

/-- Destination-register tiles a compute kernel can hold at once (half-sync, the tt-metal default):
  8 tiles of 16-bit data, 4 with fp32 accumulation. -/
def dstTiles (fp32Acc : Bool) : Nat := if fp32Acc then 4 else 8

/-! ## 4. Programs -/

/-- One circular buffer of a program (one `CBDescriptor` format entry). -/
structure CbSpec where
  index : Nat
  format : DataFormat
  pageSize : Nat
  totalSize : Nat
  deriving Repr, DecidableEq

/-- A circular buffer is valid when its index exists, its pages are aligned and fill it exactly, and a
  block-float buffer is paged by whole tiles (block floats can only be stored as tiles). -/
def CbSpec.valid (c : CbSpec) : Bool :=
  c.index < numCircularBuffers &&
  0 < c.pageSize && c.pageSize % l1Alignment == 0 &&
  0 < c.totalSize && c.totalSize % c.pageSize == 0 &&
  (!c.format.isBlockFloat || c.pageSize == c.format.tileBytes)

/-- What the engine claims of one program (one `ttnn.generic_op` configuration), as recorded by
  `leansonic_tt/audit.py`. -/
structure ProgramSpec where
  kernels : List String
  cores : Nat
  maxX : Nat
  maxY : Nat
  /-- The largest per-core sum of circular-buffer sizes. -/
  cbBytesPerCore : Nat
  cbs : List CbSpec
  /-- `fp32_dest_acc_en` of the compute kernel; `none` without one. -/
  fp32Acc : Option Bool
  deriving Repr

/-! ## 5. The engine's L1 budget -/

/-- L1 the engine may keep in persistent L1 buffers on a core (worst case over the banks: bank size minus the
  largest contiguous free block, measured by Gate 3 after the trace capture). Changing it is a human decision.
  2026-11-30: measured 203520 B (198.75 KiB); the 512-row prefill MoE program (ink_moex) claims 1215648 B of
  circular buffers, so 215 KiB is the most the two can share: 1215648 + 220160 = 1435808 <= 1436544. -/
def l1ResidentBudgetBytes : Nat := 215 * 1024

/-- What is left for a program's circular buffers on every core. -/
def cbBudgetBytes : Nat := l1BankBytes - l1ResidentBudgetBytes

/-- A program is valid when it fits the grid, every circular buffer is valid, the per-core sum is consistent
  with the buffers, and its circular buffers fit below the engine's resident L1 buffers on every core. -/
def ProgramSpec.valid (p : ProgramSpec) : Bool :=
  0 < p.cores && p.cores ≤ workerCores && p.maxX < gridX && p.maxY < gridY &&
  p.cbs.all CbSpec.valid &&
  p.cbBytesPerCore ≤ (p.cbs.map CbSpec.totalSize).foldl (· + ·) 0 &&
  p.cbBytesPerCore ≤ cbBudgetBytes

/-- The engine-level L1 law: a valid program's circular buffers and the resident budget fit in the bank. -/
theorem valid_fits_bank (p : ProgramSpec) (h : p.valid = true) :
    p.cbBytesPerCore + l1ResidentBudgetBytes ≤ l1BankBytes := by
  simp only [ProgramSpec.valid, Bool.and_eq_true, decide_eq_true_eq] at h
  have hb : cbBudgetBytes = l1BankBytes - l1ResidentBudgetBytes := rfl
  have hr : l1ResidentBudgetBytes ≤ l1BankBytes := by decide
  omega

end LeanSonicTT
