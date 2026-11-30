/-
  The kernel table satisfies the Blackhole laws of `Axioms.lean`: every program that the engine runs (Gate 3
  checks that the table is exactly what runs) has valid circular buffers, fits the grid, and leaves room for the
  engine's resident L1 buffers on every core.
-/
import LeanSonicTT.Inkling.KernelTable

namespace LeanSonicTT.Proofs

open LeanSonicTT LeanSonicTT.Inkling

theorem all_programs_valid : programs.all ProgramSpec.valid = true := by decide

theorem all_programs_fit_bank :
    ∀ p ∈ programs, p.cbBytesPerCore + l1ResidentBudgetBytes ≤ l1BankBytes := fun p hp =>
  valid_fits_bank p (List.all_eq_true.1 all_programs_valid p hp)

end LeanSonicTT.Proofs
