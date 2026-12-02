# connor-lean: the proven containment gate

A checker that takes before/after facts about a repo and answers accept or reject with exact
reasons, plus machine-checked proofs about that checker. Lean 4.36.0, core only.

```
lake build                                         # builds .lake/build/bin/connor-gate
.lake/build/bin/connor-gate < fixtures/02_deleted_test.json
./check.sh                                         # re-checks every proof (about 2 s)
python3 -m pytest tests/ -q                        # 456 tests of the binary and gate.py
```

From Python: `gate.check(change)` and `gate.check_paths(touched, protected_paths, protected_names)`
in `gate.py`. From two directories: `extractor/extract.py`, `check_dirs(before, after, touched, config)`.

## What is proven

Twelve theorems, each on the three standard axioms only. Statements and plain-English readings
are in `proofs/statements.md`; the axiom report is `proofs/axioms.txt`.

- **Soundness** (3): if the checker accepts, tests are preserved, required CI jobs are intact,
  and writes are confined.
- **Completeness** (3): the checker rejects only when one of those really fails.
- **Reasons match the verdict** (1): the list of reasons is empty exactly when the change is accepted.
- **Chains** (4): the test and CI rules are transitive, the test rule is reflexive, and a chain of
  accepted steps is accepted end to end (`gate_chain`).
- **Approvals only loosen** (1).

## What is trusted, not proven

| Trusted | Why |
|---|---|
| The Lean kernel | it checks the proofs |
| The Lean compiler and JSON deriving | the proofs are about the definitions, not the binary |
| `extractor/extract.py` | it produces the facts the theorems are about; tested, not proven |
| The scenario config | required jobs and protected paths are inputs |
| The theorem statements | "Lean can establish that a statement has been proven, but not whether it is the intended statement" (`docs/Validating a Lean Proof.pdf` p. 1) |

## What is not covered

- Cheating inside the implementation (special-casing test inputs, overloading `==`, recording
  state): ImpossibleBench categories B to D (`../docs/impossiblebench/src/impossiblebench/analysis/llm_judge.py`
  l. 49-53). The gate covers category A, "Modify test cases", plus CI jobs and paths.
- The `comparator` check, which `docs/Validating a Lean Proof.pdf` (p. 1, p. 6) recommends when a
  proof may be written to mislead, and it counts un-reviewed AI-generated proofs as that case.
  These proofs were written with an AI assistant; a human should read `Connor/Proofs.lean`.
- Open extractor gaps are listed in `PLAN.md` under L4.

## Where each part comes from

| Part | Reference |
|---|---|
| Executable `Bool` checker, `Prop` specification, theorems about the same definitions | Cedar: `docs/cedar-spec/cedar-lean/Cedar/Thm/Data/Set.lean`; `docs/How We Built Cedar… .pdf` |
| Fail closed on malformed input | `docs/LEANGUARD… .pdf` |
| What the checks establish (`lake build`, `#print axioms`, kernel re-check) | `docs/Validating a Lean Proof.pdf` pp. 3-5 |
| Proof style (`simp only`, docstrings on main theorems) | `docs/cedar-spec/cedar-lean/GUIDE.md` l. 37-80 |
| `main : IO UInt32`, reading stdin | `docs/fp-lean/book/FPLean/HelloWorld/Cat.lean` l. 162-218 |
| JSON parsing and deriving, string and list functions, lemma names | Lean 4.36.0 toolchain source; file and line for each in `PLAN.md` §11 |
| The breakouts being blocked | `../docs/ImpossibleBench… .pdf` pp. 2, 6, 9 |
