/-
  Ring-KV aliasing for the sliding-window layers. A prefill step writes the K/V of tokens p .. p+PT-1 into ring
  slots (position mod R) before its attention runs; token p+j attends to positions p+j-W+1 .. p+j. The step is
  correct only if no two positions it touches share a slot: every position in p-W+1 .. p+PT-1 must have its own
  slot. That holds exactly when R >= W + PT - 1; the engine uses R = W + PT.
-/
import LeanSonicTT.Inkling.Model

namespace LeanSonicTT.Proofs

open LeanSonicTT.Inkling

/-- Two positions less than R apart that share a slot are equal. -/
theorem mod_inj_window (R a b : Nat) (hab : a ≤ b) (hd : b - a < R) (h : a % R = b % R) : a = b := by
  have h0 : (b - a) % R = 0 := Nat.sub_mod_eq_zero_of_mod_eq h.symm
  rw [Nat.mod_eq_of_lt hd] at h0
  omega

/-- The ring of a prefill step never aliases: positions p-W+1 .. p+PT-1 (all keys any token of the step reads,
  and all slots it writes) map to distinct slots when R = W + PT. -/
theorem ring_no_alias (W PT p a b : Nat) (ha : p + 1 ≤ a + W) (hb : b < p + PT) (hab : a ≤ b)
    (h : a % ringSlots W PT = b % ringSlots W PT) : a = b := by
  apply mod_inj_window (ringSlots W PT) a b hab _ h
  unfold ringSlots; omega

/-- The same for every prefill chunk size the engine supports, with Inkling's window. -/
theorem ring_no_alias_inkling (PT : Nat) (_ : PT ∈ prefillTs) (p a b : Nat) (ha : p + 1 ≤ a + inkling2Mini.window)
    (hb : b < p + PT) (hab : a ≤ b)
    (h : a % ringSlots inkling2Mini.window PT = b % ringSlots inkling2Mini.window PT) : a = b :=
  ring_no_alias _ _ p a b ha hb hab h

/-- Decode (one token per step) is the PT = 1 case. -/
theorem ring_no_alias_decode (p a b : Nat) (ha : p + 1 ≤ a + 1024) (hb : b ≤ p) (hab : a ≤ b)
    (h : a % ringSlots 1024 1 = b % ringSlots 1024 1) : a = b :=
  ring_no_alias 1024 1 p a b ha (by omega) hab h

end LeanSonicTT.Proofs
