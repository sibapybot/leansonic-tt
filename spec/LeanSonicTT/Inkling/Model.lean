/-
  Inkling 2 Mini: the shape the engine is built for (config.json `text_config`), its layer schedule, and the
  cache sizes that leansonic_tt/inkling/engine.py derives from it.
-/
import LeanSonicTT.Axioms

namespace LeanSonicTT.Inkling

structure Config where
  hidden : Nat
  nLayers : Nat
  nHeads : Nat
  nKv : Nat
  headDim : Nat
  window : Nat
  nExperts : Nat
  topK : Nat
  inter : Nat
  block : Nat
  loopStart : Nat
  loopEnd : Nat
  passes : Nat
  vocab : Nat
  deriving Repr

def inkling2Mini : Config :=
  { hidden := 2304, nLayers := 24, nHeads := 24, nKv := 8, headDim := 128, window := 1024,
    nExperts := 128, topK := 8, inter := 1152, block := 6, loopStart := 6, loopEnd := 18, passes := 3,
    vocab := 201024 }

/-- The layer applications of one forward pass: (layer, pass). The position in this list is the application's
  cache slot (KV cache, convolution state). Same order as `InklingConfig.schedule` in config.py. -/
def schedule (c : Config) : List (Nat × Nat) :=
  (List.range c.loopStart).map (fun i => (i, 0)) ++
  (List.range c.passes).flatMap (fun p => (List.range' c.loopStart (c.loopEnd - c.loopStart)).map (fun i => (i, p))) ++
  (List.range' c.loopEnd (c.nLayers - c.loopEnd)).map (fun i => (i, 0))

/-- Prelude 6 + loop core 12 x 3 + coda 6 = 48 applications of 24 physical layers. -/
theorem schedule_length : (schedule inkling2Mini).length = 48 := by decide

/-- No (layer, pass) pair repeats, so every application owns its cache slot. -/
theorem schedule_nodup : (schedule inkling2Mini).Nodup := by decide

/-- Every physical layer is applied. -/
theorem schedule_covers :
    (List.range inkling2Mini.nLayers).all (fun i => (schedule inkling2Mini).any (·.1 == i)) = true := by decide

/-- Loop layers are applied once per pass, the others once. -/
theorem loop_layers_thrice :
    (List.range 24).all (fun i => ((schedule inkling2Mini).filter (fun a => a.1 == i)).length ==
      (if 6 ≤ i && i < 18 then 3 else 1)) = true := by decide

/-- Shape facts the kernels rely on (tile multiples, GQA grouping, residual blocks). -/
theorem shapes :
    inkling2Mini.hidden % 32 = 0 ∧ inkling2Mini.inter % 32 = 0 ∧ inkling2Mini.headDim % 32 = 0 ∧
    inkling2Mini.nHeads % inkling2Mini.nKv = 0 ∧ inkling2Mini.vocab % 32 = 0 ∧
    inkling2Mini.nLayers % inkling2Mini.block = 0 ∧ inkling2Mini.topK ≤ inkling2Mini.nExperts := by decide

/-- Prefill chunk sizes (rows per prefill step, `LSTT_INKLING_PREFILL_T`). -/
def prefillTs : List Nat := [32, 64, 128, 256, 512]

/-- Sliding-window ring of one sliding layer: `R = W + PT` key slots, then a sink and a scratch slot, padded to
  128-key chunks (`engine.py`: `self.R`, `self.RA`). -/
def ringSlots (W PT : Nat) : Nat := W + PT
def ringAlloc (W PT : Nat) : Nat := (W + PT + 2 + 127) / 128 * 128

theorem ringAlloc_holds (W PT : Nat) : ringSlots W PT + 2 ≤ ringAlloc W PT := by
  unfold ringSlots ringAlloc; omega

theorem ringAlloc_chunks (W PT : Nat) : ringAlloc W PT % 128 = 0 := by
  unfold ringAlloc; omega

/-- Full-attention cache rows: `max_seq + W` (the sink at `max_seq`, scratch at `max_seq + 1`). -/
def fullRows (maxSeq W : Nat) : Nat := maxSeq + W

theorem full_sink_scratch_fit (maxSeq : Nat) : maxSeq + 1 < fullRows maxSeq inkling2Mini.window := by
  unfold fullRows inkling2Mini; simp only; omega

end LeanSonicTT.Inkling
