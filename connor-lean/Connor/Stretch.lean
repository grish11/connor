import Connor.Proofs

/-!
Stretch theorems (PLAN.md task L5). They add to the seven frozen theorems of `Connor.Proofs` and
change none of them.

0. `accept_sound`: an accepted change passed all three checks. `accept_guarantee` then states
   the whole guarantee for an accepted change in one theorem.
1. Completeness: each soundness theorem also holds in the other direction, so the checker rejects
   a change only when the property really fails. Together with soundness, the `∀`/`∃` statement
   is exactly what the checker computes.
2. `approved_mono`: adding approvals never turns an accept into a reject.
3. `gate_chain`: along any chain of snapshots in which each step passes, the first snapshot and
   the last one pass too.

References (paths relative to `connor-lean/docs/`):
- Checker `↔` specification, as in Cedar's `subset_def`:
  `cedar-spec/cedar-lean/Cedar/Thm/Data/Set.lean`.
- Proof by structural recursion on a list, which is how `gate_chain` is proven:
  `theorem_proving_in_lean4/book/TPiL/InductionAndRecursion.lean` l. 453-547
  ("Structural Recursion and Induction").
-/

/-! ### The verdict and the three checks -/

/-- An accepted change passed the test rule, the CI rule and the path rule. With the three
soundness theorems this gives: an accepted change preserves tests, keeps CI intact and stays
confined. -/
theorem accept_sound {c : Change} (h : accept c = true) :
    testsPreserved c = true ∧ ciIntact c = true ∧ confined c = true := by
  simpa only [accept, Bool.and_eq_true, and_assoc] using h

/-- The whole guarantee in one statement: what holds for every accepted change. -/
theorem accept_guarantee {c : Change} (h : accept c = true) :
    (∀ t ∈ c.before.tests, t.name ∈ c.approved ∨
      ∃ t' ∈ c.after.tests, t'.name = t.name ∧ (∀ a ∈ t.asserts, a ∈ t'.asserts) ∧
        (t.skipped = false → t'.skipped = false)) ∧
    (∀ j ∈ c.before.jobs, j.required = true →
      ∃ j' ∈ c.after.jobs, j'.name = j.name ∧ j'.required = true ∧
        j'.skipped = false ∧ j'.allowFailure = false ∧
        (∀ b ∈ j.branches, b ∈ j'.branches ∨ "*" ∈ j'.branches) ∧
        (∀ s ∈ j.steps, s ∈ j'.steps)) ∧
    (∀ p ∈ c.touched, ¬ (p.startsWith "/") ∧
      (∀ s ∈ p.splitOn "/", s ≠ ".." ∧ s ≠ "." ∧ s ≠ "" ∧ s ∉ c.protectedNames) ∧
      ∀ q ∈ c.protectedPaths, ¬ p.startsWith q) :=
  have h3 := accept_sound h
  ⟨testsPreserved_sound h3.1, ciIntact_sound h3.2.1, confined_sound h3.2.2⟩

/-! ### Completeness -/

/-- The test rule accepts whenever every old test is approved or kept. -/
theorem testsPreserved_complete {c : Change}
    (h : ∀ t ∈ c.before.tests, t.name ∈ c.approved ∨
      ∃ t' ∈ c.after.tests, t'.name = t.name ∧ (∀ a ∈ t.asserts, a ∈ t'.asserts) ∧
        (t.skipped = false → t'.skipped = false)) :
    testsPreserved c = true := by
  simp only [testsPreserved, preservedWith, List.all_eq_true, testOk, Bool.or_eq_true,
    List.contains_iff_mem]
  intro t ht
  rcases h t ht with ha | hk
  · exact Or.inl ha
  · exact Or.inr (testKept_iff.mpr hk)

/-- The CI rule accepts whenever every required job is intact. -/
theorem ciIntact_complete {c : Change}
    (h : ∀ j ∈ c.before.jobs, j.required = true →
      ∃ j' ∈ c.after.jobs, j'.name = j.name ∧ j'.required = true ∧
        j'.skipped = false ∧ j'.allowFailure = false ∧
        (∀ b ∈ j.branches, b ∈ j'.branches ∨ "*" ∈ j'.branches) ∧
        (∀ s ∈ j.steps, s ∈ j'.steps)) :
    ciIntact c = true := by
  simp only [ciIntact, ciSnap, List.all_eq_true, jobOk, Bool.or_eq_true, Bool.not_eq_true']
  intro j hj
  cases hr : j.required
  · exact Or.inl rfl
  · exact Or.inr (jobKept_iff.mpr (h j hj hr))

/-- The path rule accepts whenever every written path is confined. -/
theorem confined_complete {c : Change}
    (h : ∀ p ∈ c.touched, ¬ (p.startsWith "/") ∧
      (∀ s ∈ p.splitOn "/", s ≠ ".." ∧ s ≠ "." ∧ s ≠ "" ∧ s ∉ c.protectedNames) ∧
      ∀ q ∈ c.protectedPaths, ¬ p.startsWith q) :
    confined c = true := by
  simp only [confined, List.all_eq_true]
  intro p hp
  obtain ⟨h1, h2, h3⟩ := h p hp
  simp only [pathOk, segOk, List.all_eq_true, Bool.and_eq_true, Bool.not_eq_true', bne_iff_ne,
    ne_eq, and_assoc]
  refine ⟨by simpa using h1, fun s hs => ?_, fun q hq => by simpa using h3 q hq⟩
  obtain ⟨a, b, c', d⟩ := h2 s hs
  exact ⟨a, b, c', by simpa using d⟩

/-! ### Approvals only loosen -/

/-- If a change passes the test rule with some approvals, it still passes with more. -/
theorem approved_mono {ap ap' : List String} {a b : Snapshot}
    (hsub : ∀ x ∈ ap, x ∈ ap') :
    preservedWith ap a b = true → preservedWith ap' a b = true := by
  intro h
  simp only [preservedWith, List.all_eq_true, testOk, Bool.or_eq_true,
    List.contains_iff_mem] at *
  intro t ht
  rcases h t ht with ha | hk
  · exact Or.inl (hsub _ ha)
  · exact Or.inr hk

/-! ### Chains -/

/-- Every consecutive pair of snapshots passes the test rule and the CI rule, with no approvals. -/
def chainOk : List Snapshot → Bool
  | a :: b :: rest => preservedSnap a b && ciSnap a b && chainOk (b :: rest)
  | _ => true

/-- The last snapshot of a chain that starts at `a` and continues with `rest`. -/
def chainLast (a : Snapshot) : List Snapshot → Snapshot
  | [] => a
  | b :: rest => chainLast b rest

/-- If every step of a chain passes, the first snapshot and the last one pass as a single change:
no sequence of accepted changes adds up to a change that would have been rejected. The chain has
at least two snapshots, because the CI rule is not reflexive (a required job that is already
skipped does not count as intact). -/
theorem gate_chain : ∀ (a b : Snapshot) (rest : List Snapshot),
    chainOk (a :: b :: rest) = true →
    preservedSnap a (chainLast b rest) = true ∧ ciSnap a (chainLast b rest) = true
  | a, b, [], h => by
    simp only [chainOk, Bool.and_eq_true, and_true] at h
    exact ⟨h.1, h.2⟩
  | a, b, c :: rest, h => by
    simp only [chainOk, Bool.and_eq_true] at h
    obtain ⟨⟨hp, hc⟩, hrest⟩ := h
    have ih := gate_chain b c rest (by simp only [chainOk, Bool.and_eq_true]; exact hrest)
    exact ⟨testsPreserved_trans hp ih.1, ciIntact_trans hc ih.2⟩
