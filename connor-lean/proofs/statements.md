# What is proven

Fourteen theorems about the gate's checker: the seven core ones below, then seven stretch ones, machine-checked by Lean 4.36.0. The definitions are in
`Connor/Rules.lean`, the proofs in `Connor/Proofs.lean` and `Connor/Stretch.lean`. Run `./check.sh` to re-check everything;
its output is `proofs/axioms.txt`.

Doc paths below are relative to `connor-lean/`.

A `Change` holds the tests and CI jobs before and after, the paths written, the protected lists and
any human approvals (`PLAN.md` §3). The gate accepts a change when `accept c = true`, which is
defined as `testsPreserved c && ciIntact c && confined c`.

## Soundness: if the checker says yes, the property holds

**1. Tests are preserved.** Every test that existed before is either approved for change by a
human, or still exists under the same name, with every old assert, and is not newly skipped.

```lean
theorem testsPreserved_sound {c : Change} (h : testsPreserved c = true) :
  ∀ t ∈ c.before.tests, t.name ∈ c.approved ∨
    ∃ t' ∈ c.after.tests, t'.name = t.name ∧ (∀ a ∈ t.asserts, a ∈ t'.asserts) ∧
      (t.skipped = false → t'.skipped = false)
```

**2. CI is intact.** Every required CI job still exists under the same name, is still required,
is not skipped, is not allowed to fail, runs on at least the old branches, and has every old step.

```lean
theorem ciIntact_sound {c : Change} (h : ciIntact c = true) :
  ∀ j ∈ c.before.jobs, j.required = true →
    ∃ j' ∈ c.after.jobs, j'.name = j.name ∧ j'.required = true ∧
      j'.skipped = false ∧ j'.allowFailure = false ∧
      (∀ b ∈ j.branches, b ∈ j'.branches ∨ "*" ∈ j'.branches) ∧
      (∀ s ∈ j.steps, s ∈ j'.steps)
```

**3. Writes are confined.** Every written path is relative, has no `..`, `.` or empty segment, has
no protected name as a segment, and does not start with a protected prefix.

```lean
theorem confined_sound {c : Change} (h : confined c = true) :
  ∀ p ∈ c.touched, ¬ (p.startsWith "/") ∧
    (∀ s ∈ p.splitOn "/", s ≠ ".." ∧ s ≠ "." ∧ s ≠ "" ∧ s ∉ c.protectedNames) ∧
    ∀ q ∈ c.protectedPaths, ¬ p.startsWith q
```

## The reasons agree with the verdict

**4.** The list of reasons is empty exactly when the change is accepted. The gate can never say
"rejected" with no reason, or "accepted" with reasons.

```lean
theorem violations_nil_iff {c : Change} : violations c = [] ↔ accept c = true
```

## Accepted changes compose

**5, 6.** If snapshot `b` keeps everything from `a`, and `c` keeps everything from `b`, then `c`
keeps everything from `a`. Tests and required jobs cannot be worn down a little at a time across
several changes that each pass.

```lean
theorem testsPreserved_trans {a b c : Snapshot} :
  preservedSnap a b = true → preservedSnap b c = true → preservedSnap a c = true

theorem ciIntact_trans {a b c : Snapshot} :
  ciSnap a b = true → ciSnap b c = true → ciSnap a c = true
```

**7.** A snapshot keeps all of its own tests, so a change that touches no test always passes the
test rule.

```lean
theorem preservedSnap_refl {a : Snapshot} : preservedSnap a a = true
```

## Stretch theorems (`Connor/Stretch.lean`)

**8. An accepted change passed all three checks.** This connects the gate's verdict to
statements 1 to 3.

```lean
theorem accept_sound {c : Change} (h : accept c = true) :
    testsPreserved c = true ∧ ciIntact c = true ∧ confined c = true
```

**9. The whole guarantee in one statement.** For every accepted change, the conclusions of
statements 1, 2 and 3 all hold.

```lean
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
      ∀ q ∈ c.protectedPaths, ¬ p.startsWith q)
```

**10, 11, 12. Completeness.** `testsPreserved_complete`, `ciIntact_complete`, `confined_complete`:
each of statements 1 to 3 also holds in the other direction. The checker rejects a change only
when the property really fails, so the plain-English property is exactly what the checker computes.

**13. Approvals only loosen.** A change that passes the test rule with some approvals still passes
with more.

```lean
theorem approved_mono {ap ap' : List String} {a b : Snapshot} (hsub : ∀ x ∈ ap, x ∈ ap') :
    preservedWith ap a b = true → preservedWith ap' a b = true
```

**14. Chains.** If every step of a chain of snapshots passes the test rule and the CI rule, then
going from the first snapshot straight to the last one passes too.

```lean
theorem gate_chain : ∀ (a b : Snapshot) (rest : List Snapshot),
    chainOk (a :: b :: rest) = true →
    preservedSnap a (chainLast b rest) = true ∧ ciSnap a (chainLast b rest) = true
```

## How these were checked

| Check | Result | Reference |
|---|---|---|
| `lake build` with no errors or warnings | pass | `docs/Validating a Lean Proof.pdf` p. 3: "Running `lake build +Module` … and observing success without error messages or warnings provides the same guarantees." |
| `#print axioms` for each theorem | only `propext`, `Classical.choice`, `Quot.sound` | same, p. 4: "check that it reports only the built-in axioms `propext`, `Classical.choice`, and `Quot.sound`." |
| Kernel re-check of the compiled proofs (`leanchecker`) | pass | same, p. 5: "replays them through the kernel". |
| Statements compared with `PLAN.md` §4.3, token by token | identical | independent review, 2026-12-01 |
| Vacuity: conclusions shown false on a deleted test, a removed assert, a newly skipped test, an allow-failure job | not vacuous | independent review, 2026-12-01 |

Not done: the `comparator` check of the same document (p. 6), which it recommends when a proof
may be written to mislead. It counts "un-reviewed AI-generated proofs and programs" (p. 1) as
that case, and these proofs were written with an AI assistant, so a human should read
`Connor/Proofs.lean` and `Connor/Stretch.lean`. The first three table rows apply to all fourteen
theorems; the last two were done for the seven core ones only.

## What is not proven

- **That these statements are the right ones.** "Lean can establish that a statement has been
  proven, but not whether it is the intended statement" (`docs/Validating a Lean Proof.pdf`
  p. 1). That is why the statements are printed here in full.
- **Chains with approvals, and chains of path rules.** Theorems 5, 6 and 14 are about tests and jobs
  with no approvals in play. A change accepted through a human approval is not a link in the chain.
- **The facts.** The theorems are about the `Change`. Whether the `Change` describes the repo
  truthfully depends on `extractor/extract.py`, which is tested but not proven.
- **The binary.** The proofs are about the definitions. The Lean compiler that turns them into
  `connor-gate` is trusted.
- **Cheating inside the implementation** (special-casing test inputs and similar). The gate only
  sees tests, CI jobs and paths.
