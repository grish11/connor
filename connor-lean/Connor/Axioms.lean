import Connor.Stretch

/-!
Prints the axioms each theorem of PLAN.md §4.3 and of Connor/Stretch.lean depends on. Run it by hand with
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
#print axioms accept_sound
#print axioms accept_guarantee
#print axioms testsPreserved_complete
#print axioms ciIntact_complete
#print axioms confined_complete
#print axioms approved_mono
#print axioms gate_chain
