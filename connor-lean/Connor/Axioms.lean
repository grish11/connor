import Connor.Proofs

/-!
Prints the axioms each theorem of PLAN.md §4.3 depends on. Run it by hand with
`lake env lean Connor/Axioms.lean`; every line should list only `propext`, `Classical.choice`
and `Quot.sound`.

This file is a convenience and is not part of the library build. `check.sh` does not read it: it
generates the same commands itself, so that nothing written here can change its result.
-/

#print axioms testsPreserved_sound
#print axioms ciIntact_sound
#print axioms confined_sound
#print axioms violations_nil_iff
#print axioms testsPreserved_trans
#print axioms ciIntact_trans
#print axioms preservedSnap_refl
