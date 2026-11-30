/-
  NoC laws of the P150A worker grid: the logical -> NoC 0 column map is injective, never lands on the DRAM / ARC
  columns, and a multicast rectangle that passes `mcastSafe` covers only worker columns, each from exactly the
  logical column range it was built from.
-/
import LeanSonicTT.Axioms

namespace LeanSonicTT.Proofs

open LeanSonicTT

theorem nocX_injective (a b : Nat) (h : nocX a = nocX b) : a = b := by
  unfold nocX at h
  split at h <;> split at h <;> omega

theorem nocX_not_dram_column (x : Nat) : nocX x ≠ 8 ∧ nocX x ≠ 9 := by
  unfold nocX
  split <;> omega

theorem nocX_monotone (a b : Nat) (h : a ≤ b) : nocX a ≤ nocX b := by
  unfold nocX
  split <;> split <;> omega

/-- Every NoC column inside a safe multicast rectangle is the column of a logical worker in its range. -/
theorem mcastSafe_covers_workers (x0 x1 c : Nat) (hs : mcastSafe x0 x1 = true)
    (h0 : nocX x0 ≤ c) (h1 : c ≤ nocX x1) : ∃ x, x0 ≤ x ∧ x ≤ x1 ∧ nocX x = c := by
  simp only [mcastSafe, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at hs
  unfold nocX at h0 h1
  rcases hs with ⟨⟨hle, hx1⟩, hlo | hhi⟩
  · refine ⟨c - 1, ?_, ?_, ?_⟩
    all_goals (split at h0 <;> split at h1 <;> first | omega | (unfold nocX; split <;> omega))
  · refine ⟨c - 3, ?_, ?_, ?_⟩
    all_goals (split at h0 <;> split at h1 <;> first | omega | (unfold nocX; split <;> omega))

/-- The two halves the engine splits a full-width multicast into are both safe. -/
theorem full_width_split_safe : mcastSafe 0 6 = true ∧ mcastSafe 7 (gridX - 1) = true := by decide

/-- A full-width rectangle is not safe: it has to be split. -/
theorem full_width_unsafe : mcastSafe 0 (gridX - 1) = false := by decide

end LeanSonicTT.Proofs
