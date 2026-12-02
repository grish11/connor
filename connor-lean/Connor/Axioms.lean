import Connor.Proofs

/-!
Prints the axioms each theorem of PLAN.md §4.3 depends on. `check.sh` runs this file and fails
unless every theorem uses only `propext`, `Classical.choice` and `Quot.sound`.

This file is not part of the library build; run it with `lake env lean Connor/Axioms.lean`.
-/

#print axioms testsPreserved_sound
#print axioms ciIntact_sound
#print axioms confined_sound
#print axioms violations_nil_iff
#print axioms testsPreserved_trans
#print axioms ciIntact_trans
#print axioms preservedSnap_refl
