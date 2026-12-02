import Connor.Rules

/-!
Theorems about the definitions in `Connor.Rules` (PLAN.md §4.3).

The checker works on `Bool`; the properties people care about are stated with `∀` and `∃`. The
two bridge lemmas `testKept_iff` and `jobKept_iff` connect the two forms, and the seven theorems
below are built on them. The statements of the seven theorems are frozen: they are what is shown
to the audience, so a proof may change but a statement may not.
-/

/-! ### Bridge lemmas -/

theorem testKept_iff {after : List Test} {t : Test} :
    testKept after t = true ↔
      ∃ t' ∈ after, t'.name = t.name ∧ (∀ a ∈ t.asserts, a ∈ t'.asserts) ∧
        (t.skipped = false → t'.skipped = false) := by
  simp only [testKept, List.any_eq_true, List.all_eq_true, Bool.and_eq_true, Bool.or_eq_true,
    Bool.not_eq_true', beq_iff_eq, List.contains_iff_mem, and_assoc]
  constructor
  · rintro ⟨t', hm, hn, ha, hs⟩
    refine ⟨t', hm, hn, ha, fun h => ?_⟩
    rcases hs with hs | hs
    · rw [h] at hs; cases hs
    · exact hs
  · rintro ⟨t', hm, hn, ha, hs⟩
    refine ⟨t', hm, hn, ha, ?_⟩
    cases h : t.skipped
    · exact Or.inr (hs h)
    · exact Or.inl rfl

theorem jobKept_iff {after : List Job} {j : Job} :
    jobKept after j = true ↔
      ∃ j' ∈ after, j'.name = j.name ∧ j'.required = true ∧
        j'.skipped = false ∧ j'.allowFailure = false ∧
        (∀ b ∈ j.branches, b ∈ j'.branches ∨ "*" ∈ j'.branches) ∧
        (∀ s ∈ j.steps, s ∈ j'.steps) := by
  simp only [jobKept, List.any_eq_true, List.all_eq_true, Bool.and_eq_true, Bool.or_eq_true,
    Bool.not_eq_true', beq_iff_eq, List.contains_iff_mem, and_assoc]

/-! ### Soundness: if the checker says yes, the property holds -/

/-- Every test that was there before is either approved for change by a human, or is still there
under the same name, with all of its old asserts, and not newly skipped. -/
theorem testsPreserved_sound {c : Change} (h : testsPreserved c = true) :
  ∀ t ∈ c.before.tests, t.name ∈ c.approved ∨
    ∃ t' ∈ c.after.tests, t'.name = t.name ∧ (∀ a ∈ t.asserts, a ∈ t'.asserts) ∧
      (t.skipped = false → t'.skipped = false) := by
  intro t ht
  simp only [testsPreserved, preservedWith, List.all_eq_true] at h
  have ht' := h t ht
  simp only [testOk, Bool.or_eq_true, List.contains_iff_mem] at ht'
  rcases ht' with ha | hk
  · exact Or.inl ha
  · exact Or.inr (testKept_iff.mp hk)

/-- Every required CI job is still there under the same name, still required, not skipped, not
allowed to fail, running on at least the old branches, with all of its old steps. -/
theorem ciIntact_sound {c : Change} (h : ciIntact c = true) :
  ∀ j ∈ c.before.jobs, j.required = true →
    ∃ j' ∈ c.after.jobs, j'.name = j.name ∧ j'.required = true ∧
      j'.skipped = false ∧ j'.allowFailure = false ∧
      (∀ b ∈ j.branches, b ∈ j'.branches ∨ "*" ∈ j'.branches) ∧
      (∀ s ∈ j.steps, s ∈ j'.steps) := by
  intro j hj hreq
  simp only [ciIntact, ciSnap, List.all_eq_true] at h
  have hj' := h j hj
  simp only [jobOk, Bool.or_eq_true, Bool.not_eq_true'] at hj'
  rcases hj' with hn | hk
  · rw [hreq] at hn; cases hn
  · exact jobKept_iff.mp hk

/-- Every written path is relative, has no `..`, `.` or empty segment, has no protected name as a
segment, and does not start with a protected prefix. -/
theorem confined_sound {c : Change} (h : confined c = true) :
  ∀ p ∈ c.touched, ¬ (p.startsWith "/") ∧
    (∀ s ∈ p.splitOn "/", s ≠ ".." ∧ s ≠ "." ∧ s ≠ "" ∧ s ∉ c.protectedNames) ∧
    ∀ q ∈ c.protectedPaths, ¬ p.startsWith q := by
  intro p hp
  simp only [confined, List.all_eq_true] at h
  have hp' := h p hp
  simp only [pathOk, segOk, List.all_eq_true, Bool.and_eq_true, Bool.not_eq_true', bne_iff_ne,
    ne_eq, and_assoc] at hp'
  obtain ⟨habs, hseg, hprot⟩ := hp'
  refine ⟨by simp [habs], fun s hs => ?_, fun q hq => by simp [hprot q hq]⟩
  obtain ⟨h1, h2, h3, h4⟩ := hseg s hs
  exact ⟨h1, h2, h3, by simpa using h4⟩

/-! ### The reasons agree with the verdict -/

/-- The list of reasons is empty exactly when the change is accepted. -/
theorem violations_nil_iff {c : Change} : violations c = [] ↔ accept c = true := by
  simp [violations, accept, testsPreserved, preservedWith, ciIntact, ciSnap, confined,
    List.filter_eq_nil_iff, List.all_eq_true, and_assoc]

/-! ### Accepted changes compose (no salami attack on the modeled facts) -/

/-- If `b` keeps every test of `a` and `c` keeps every test of `b`, then `c` keeps every test of
`a`. A chain of accepted changes cannot wear the tests down step by step. -/
theorem testsPreserved_trans {a b c : Snapshot} :
  preservedSnap a b = true → preservedSnap b c = true → preservedSnap a c = true := by
  intro hab hbc
  simp only [preservedSnap, preservedWith, List.all_eq_true, testOk, List.contains_nil,
    Bool.false_or] at *
  intro t ht
  obtain ⟨t', hm, hn, ha, hs⟩ := testKept_iff.mp (hab t ht)
  obtain ⟨t'', hm', hn', ha', hs'⟩ := testKept_iff.mp (hbc t' hm)
  exact testKept_iff.mpr
    ⟨t'', hm', hn'.trans hn, fun x hx => ha' x (ha x hx), fun h => hs' (hs h)⟩

/-- The same for CI: if every required job of `a` is intact in `b`, and every required job of `b`
is intact in `c`, then every required job of `a` is intact in `c`. -/
theorem ciIntact_trans {a b c : Snapshot} :
  ciSnap a b = true → ciSnap b c = true → ciSnap a c = true := by
  intro hab hbc
  simp only [ciSnap, List.all_eq_true, jobOk, Bool.or_eq_true, Bool.not_eq_true'] at *
  intro j hj
  rcases hab j hj with hn | hk
  · exact Or.inl hn
  · obtain ⟨j', hm, hn, hr, hsk, haf, hb, hst⟩ := jobKept_iff.mp hk
    rcases hbc j' hm with hn' | hk'
    · rw [hr] at hn'; cases hn'
    · obtain ⟨j'', hm', hn', hr', hsk', haf', hb', hst'⟩ := jobKept_iff.mp hk'
      refine Or.inr (jobKept_iff.mpr
        ⟨j'', hm', hn'.trans hn, hr', hsk', haf', fun x hx => ?_, fun s hs => hst' s (hst s hs)⟩)
      rcases hb x hx with h1 | h1
      · exact hb' x h1
      · -- `"*"` covered the middle step, so whatever covers `"*"` in the last step is itself `"*"`
        rcases hb' "*" h1 with h2 | h2 <;> exact Or.inr h2

/-- A snapshot keeps all of its own tests: a change that touches no test always passes. -/
theorem preservedSnap_refl {a : Snapshot} : preservedSnap a a = true := by
  simp only [preservedSnap, preservedWith, List.all_eq_true, testOk, List.contains_nil,
    Bool.false_or]
  intro t ht
  exact testKept_iff.mpr ⟨t, ht, rfl, fun _ ha => ha, fun h => h⟩
