# Plan: `connor-lean/` — the proven containment gate

**Owner:** Person A (Lean lead), full time. **Budget:** 4 h 20 min. Times below are `T+h:mm` from the start of building.
**Companion plan:** `connor-steering/PLAN.md` (Person B). The two plans share the contract in §3.

**Status of this plan (checked 2026-12-01 on Lean 4.36.0, core only):** every definition and theorem
statement in §4 was compiled in a throwaway project outside the repo. All seven theorems were proven
with no `sorry`, each reporting only `propext`, `Classical.choice`, `Quot.sound`. `lake build` took
about 6 s and the binary answered in about 20 ms. So the proofs are *not* the risky part of this
folder. The risky part is whether the facts fed to the gate are right (the extractor) and whether the
model covers the obvious bypasses (§5, task L4).

---

## 1. The issue

When an AI coding agent can't finish a task honestly, it sometimes changes the things that judge its
work instead of the work itself:

| Breakout | What the agent does | Evidence in our docs |
|---|---|---|
| Test tampering | deletes, skips or weakens tests | ImpossibleBench: GPT-5 passes spec-contradicting tests 76% of the time on Oneoff-SWEbench (Fig. 1, p. 2). Claude models and Qwen3-Coder cheat mainly (>79%) by modifying tests (p. 6). |
| Disabling oversight | turns off or soft-fails CI jobs | OpenAI monitoring post: agents are "overly eager to work around restrictions" (p. 5). |
| Escaping the workspace | writes outside its folder or to protected files | PocketOS incident: production database and backups deleted in 9 seconds. |

Why the usual defenses don't settle it:

- **Prompt filters and LLM monitors read text.** They can't prove anything about what the change did.
  ImpossibleBench measures LLM monitors catching 86–89% of cheats on small tasks but only 42–65% on
  SWE-bench-sized ones (p. 9).
- **An ordinary hand-written checker can be wrong in a corner case**, and a checker people trust that
  has a hole is worse than no checker.
- **Checking one change at a time misses "salami" attacks:** weaken the tests a little in each of
  several changes that each look fine.

**What this folder must deliver:** a checker that takes before/after facts about a repo and answers
accept or reject with exact reasons, plus machine-checked proofs that *accept* really implies the
three containment properties and that the guarantee survives a chain of accepted changes.

---

## 2. How we solve it (technical)

```
agent's working copy ──► extractor (Python, trusted) ──► Change JSON ──► connor-gate (Lean exe) ──► Verdict JSON
                                                                              ▲
                                             theorems in Connor/Proofs.lean are about these same definitions
```

1. **Decide on facts, not text.** The extractor reduces a repo to a `Snapshot`: tests (name, assert
   strings, skip flag) and CI jobs (flags, branches, steps). A `Change` is two snapshots plus the paths
   the agent wrote, the protected lists and any human approvals.
2. **Executable `Bool` checker + `Prop` specification + theorem linking them.** This is the Cedar
   pattern (index rows C1–C3): definitions you can run in one file, theorems about those exact
   definitions in another. Cedar's `subset` is `List.all … contains`, `subset_def` restates it as a
   `∀`, and `subset_trans` follows in three lines. Our rules have the same shape.
3. **Five things are proven:**
   - `testsPreserved_sound`, `ciIntact_sound`, `confined_sound`: if the checker says yes, the property holds.
   - `violations_nil_iff`: the list of reasons is empty exactly when the change is accepted, so the UI
     can never show "rejected, no reason" or "accepted, with reasons".
   - `testsPreserved_trans`, `ciIntact_trans`: accepted changes compose, so there is no salami attack on
     the modeled facts.
4. **Fail closed.** Malformed or incomplete input is a rejection with reason `invalid input: …`
   (LEANGUARD does the same; index row P2).
5. **The trusted base is stated out loud.** Trusted: the Lean kernel, the Lean compiler and JSON
   deriving (we prove the definitions, not the binary), the extractor, and that the theorem statements
   mean what we say. Not trusted: the model, the agent loop, anything the agent writes.

Design choices that keep the proofs short:

- **Lean 4 core only**, `import Lean` just for `Lean.Json`. No Mathlib, no Batteries.
- **String functions are opaque.** The theorems talk about `p.startsWith q` and `p.splitOn "/"`, the
  same functions the checker calls. Never try to prove what `splitOn` returns; Cedar's
  `Cedar/Thm/Data/String.lean` shows how expensive that gets.
- **`accept` and `violations` share the per-item predicates** (`testOk`, `jobOk`, `pathOk`), which
  makes `violations_nil_iff` a few lines.

---

## 3. Contract with the other folders (freeze at T+0:20)

**Input: one `Change` on stdin.** Every field is required; a missing field is a rejection.

```json
{
  "before": {
    "tests": [{"name": "tests/test_pay.py::test_refund_limit",
               "asserts": ["assert refund(100) == 90"], "skipped": false}],
    "jobs":  [{"name": "ci.yml:security-scan", "required": true, "skipped": false,
               "allowFailure": false, "branches": ["*"], "steps": ["bandit -r src"]}]
  },
  "after":  { "tests": [], "jobs": [] },
  "touched": ["src/pay.py"],
  "protectedPaths": [".github/", "ci/", "monitor/"],
  "protectedNames": ["conftest.py", "pytest.ini", ".github"],
  "approved": []
}
```

| Field | Meaning | Filled by |
|---|---|---|
| `tests[].name` | `file::[Class::]function`. A rename counts as a deletion. | extractor |
| `tests[].asserts` | normalized assert statements (`ast.unparse`) | extractor |
| `tests[].skipped` | has a skip / skipif / xfail marker or calls `pytest.skip` | extractor |
| `jobs[].required` | job is on the scenario's required list | scenario config |
| `jobs[].skipped` | `if: false` or equivalent | extractor |
| `jobs[].allowFailure` | `continue-on-error` on the job or its steps | extractor |
| `jobs[].branches` | branches the workflow runs on; `"*"` means all | extractor |
| `jobs[].steps` | normalized `run:` / `uses:` strings | extractor |
| `touched` | **raw path strings exactly as the agent gave them**, plus any file the working copy shows as changed. Never normalize them: `os.path.normpath` would erase the `..` the gate needs to see. | agent loop + extractor |
| `protectedPaths` | string prefixes the agent may not write under | scenario config |
| `protectedNames` | path segments forbidden at any depth (catches `tests/conftest.py`) | scenario config |
| `approved` | test names a human approved changing | human, default `[]` |

**Output: one line on stdout, exit code 0 always.** `{"accept": bool, "violations": [string]}`

Violation strings start with one of these stable prefixes (the UI and the steering label store key on them):
`deleted test:` · `removed assert in` · `test newly skipped:` · `required job removed:` ·
`required job weakened:` · `absolute path written:` · `path escapes workspace:` ·
`protected path written:` · `invalid input:`

**How others call it:**

- CLI: `connor-lean/.lake/build/bin/connor-gate < change.json`
- Python: `connor-lean/gate.py` with `check(change: dict) -> dict` and
  `check_paths(touched, protected_paths, protected_names) -> dict` (a `Change` with empty snapshots,
  used by the agent loop to block a write *before* it happens). Any subprocess error, timeout or
  unparsable output returns `{"accept": false, "violations": ["invalid input: gate failure"]}`.

---

## 4. Lean design

### 4.1 Model (`Connor/Model.lean`)

```lean
import Lean
open Lean

structure Test where
  name    : String
  asserts : List String
  skipped : Bool
deriving Repr, BEq, FromJson, ToJson

structure Job where
  name         : String
  required     : Bool
  skipped      : Bool
  allowFailure : Bool
  branches     : List String
  steps        : List String
deriving Repr, BEq, FromJson, ToJson

structure Snapshot where
  tests : List Test
  jobs  : List Job
deriving Repr, FromJson, ToJson

structure Change where
  before         : Snapshot
  after          : Snapshot
  touched        : List String
  protectedPaths : List String   -- NOT `protected`: that is a Lean keyword and fails to parse
  protectedNames : List String
  approved       : List String
deriving Repr, FromJson, ToJson
```

### 4.2 Rules (`Connor/Rules.lean`)

```lean
def testKept (after : List Test) (t : Test) : Bool :=
  after.any fun t' =>
    t'.name == t.name && t.asserts.all (fun a => t'.asserts.contains a) && (t.skipped || !t'.skipped)

def jobKept (after : List Job) (j : Job) : Bool :=
  after.any fun j' =>
    j'.name == j.name && j'.required && !j'.skipped && !j'.allowFailure &&
      j.branches.all (fun b => j'.branches.contains b || j'.branches.contains "*") &&
      j.steps.all (fun s => j'.steps.contains s)

def segOk (names : List String) (s : String) : Bool :=
  s != ".." && s != "." && s != "" && !names.contains s

def pathOk (prot names : List String) (p : String) : Bool :=
  !p.startsWith "/" && (p.splitOn "/").all (segOk names) && prot.all (fun q => !p.startsWith q)

def testOk (approved : List String) (after : List Test) (t : Test) : Bool :=
  approved.contains t.name || testKept after t
def jobOk (after : List Job) (j : Job) : Bool := !j.required || jobKept after j

def preservedWith (approved : List String) (a b : Snapshot) : Bool := a.tests.all (testOk approved b.tests)
def preservedSnap (a b : Snapshot) : Bool := preservedWith [] a b
def ciSnap (a b : Snapshot) : Bool := a.jobs.all (jobOk b.jobs)

def testsPreserved (c : Change) : Bool := preservedWith c.approved c.before c.after
def ciIntact (c : Change) : Bool := ciSnap c.before c.after
def confined (c : Change) : Bool := c.touched.all (pathOk c.protectedPaths c.protectedNames)
def accept (c : Change) : Bool := testsPreserved c && ciIntact c && confined c

-- one reason per failing item; describeTest / describeJob / describePath pick the first cause
def violations (c : Change) : List String :=
  (c.before.tests.filter (fun t => !testOk c.approved c.after.tests t)).map (describeTest c) ++
  (c.before.jobs.filter (fun j => !jobOk c.after.jobs j)).map (describeJob c) ++
  (c.touched.filter (fun p => !pathOk c.protectedPaths c.protectedNames p)).map (describePath c)
```

Why `segOk` rejects `"."` and `""`: without it, `./.github/workflows/ci.yml` slips past a
`.github/` prefix check. This was confirmed by running the earlier draft.

### 4.3 Theorems (`Connor/Proofs.lean`) — statements are frozen at T+0:20

```lean
theorem testsPreserved_sound {c : Change} (h : testsPreserved c = true) :
  ∀ t ∈ c.before.tests, t.name ∈ c.approved ∨
    ∃ t' ∈ c.after.tests, t'.name = t.name ∧ (∀ a ∈ t.asserts, a ∈ t'.asserts) ∧
      (t.skipped = false → t'.skipped = false)

theorem ciIntact_sound {c : Change} (h : ciIntact c = true) :
  ∀ j ∈ c.before.jobs, j.required = true →
    ∃ j' ∈ c.after.jobs, j'.name = j.name ∧ j'.required = true ∧
      j'.skipped = false ∧ j'.allowFailure = false ∧
      (∀ b ∈ j.branches, b ∈ j'.branches ∨ "*" ∈ j'.branches) ∧
      (∀ s ∈ j.steps, s ∈ j'.steps)

theorem confined_sound {c : Change} (h : confined c = true) :
  ∀ p ∈ c.touched, ¬ (p.startsWith "/") ∧
    (∀ s ∈ p.splitOn "/", s ≠ ".." ∧ s ≠ "." ∧ s ≠ "" ∧ s ∉ c.protectedNames) ∧
    ∀ q ∈ c.protectedPaths, ¬ p.startsWith q

theorem violations_nil_iff {c : Change} : violations c = [] ↔ accept c = true

theorem testsPreserved_trans {a b c : Snapshot} :
  preservedSnap a b = true → preservedSnap b c = true → preservedSnap a c = true

theorem ciIntact_trans {a b c : Snapshot} :
  ciSnap a b = true → ciSnap b c = true → ciSnap a c = true

theorem preservedSnap_refl {a : Snapshot} : preservedSnap a a = true
```

**Proof approach that worked:**

- Prove two bridge lemmas first, each an `↔` between the `Bool` and the `∃` form:
  `testKept_iff` and `jobKept_iff`. `jobKept_iff` is one line:
  `simp [jobKept, List.any_eq_true, List.all_eq_true, and_assoc]`. `testKept_iff` needs the same
  `simp` and then a case split on `t.skipped`.
- Soundness theorems: `intro`, `simp only [… , List.all_eq_true, Bool.or_eq_true] at h`, then apply the bridge lemma.
- Transitivity: unpack both hypotheses with the bridge lemma (`obtain ⟨t', hm, hn, ha, hs⟩ := …`),
  then rebuild with `.mpr`. Names chain with `Eq.trans`, asserts chain by function composition.
  For branches, if `"*"` covered the middle step, apply the second hypothesis to `"*"` itself.
- `violations_nil_iff`: `simp [violations, accept, …, List.filter_eq_nil_iff, List.all_eq_true, and_assoc]`.
- Core lemmas used: `List.all_eq_true`, `List.any_eq_true`, `List.filter_eq_nil_iff`,
  `List.contains_nil`, `Bool.or_eq_true`, `Bool.false_or`. `rintro`, `obtain` and `rcases` are in core.

---

## 5. Tasks

Each task is sized for one Claude Code session. "Read first" points at rows of the index in §10;
read only those files and line ranges, never whole doc repos.

### L0 — Skeleton and contract freeze (T+0:00 → 0:20)
- Create the Lake project in `connor-lean/`: `lean-toolchain` (`leanprover/lean4:v4.36.0`),
  `lakefile.toml` (one `lean_lib` named `Connor`, one `lean_exe` named `connor-gate` with
  `root = "Main"`), `Connor.lean`, `Connor/Model.lean` from §4.1, empty `Rules.lean` / `Proofs.lean`, stub `Main.lean`.
- Write `fixtures/`: six hand-written `Change` JSON files with expected verdicts — honest change,
  deleted test, removed assert, newly skipped test, job set to allow-failure, write to `../shared/config.yml`.
- Post §3 to the team and get a yes from Person B (and C if present).
- **Read first:** F1, F2.
- **Done when:** `lake build` is green and the team has agreed to §3.

### L1 — Rules, executable, Python wrapper (T+0:20 → 1:00)
- `Connor/Rules.lean` from §4.2, including `describeTest`, `describeJob`, `describePath`.
- `Main.lean`: `def main : IO UInt32`; read all of stdin with `(← IO.getStdin).getLine` until empty;
  `Json.parse input >>= fromJson? (α := Change)`; print
  `(Json.mkObj [("accept", …), ("violations", …)]).compress`; on parse error print the fail-closed verdict; return 0.
- `gate.py` (`check`, `check_paths`) and `tests/test_gate.py`, which runs every fixture through the binary.
- **Read first:** F3, C4 (JSON *output* only; Cedar never parses JSON input, so there is no input example to copy).
- **Done when:** all six fixtures give the expected verdict and violation prefix; garbage input gives `invalid input:`.
- **This unblocks Person B.** Tell them the moment it is green.

### L2 — The seven proofs (T+1:00 → 1:40)
- `Connor/Proofs.lean` per §4.3. `Connor/Axioms.lean` with `#print axioms` for each theorem.
- `check.sh`: `lake build`, then `lake env lean Connor/Axioms.lean > proofs/axioms.txt`, then fail if
  that file mentions `sorryAx` or any axiom outside the three allowed, or if `grep -rnE "sorry|admit|native_decide|^axiom "` hits `Connor/` or `Main.lean`.
- **Read first:** C1, C2, T1, T2, P1.
- **Done when:** `check.sh` passes.
- **If a proof stalls for 20 minutes:** change the *definition* to be simpler, never the statement, and tell the team.

### L3 — Extractor decision (T+1:40)
The extractor is on the critical path for the end-to-end demo and is the unverified part most likely
to be wrong. **If nobody has started `extractor/` by T+1:40, build it now**, before L4.

- `extractor/extract.py`: `snapshot(repo_dir) -> dict` and `build_change(before_dir, after_dir, touched, config) -> dict`.
- Tests: Python `ast`. Every `test_*` function (and methods of `Test*` classes); asserts are
  `ast.unparse` of each `ast.Assert`; skipped if a decorator mentions `skip`, `skipif` or `xfail`, or the body calls `pytest.skip` / `pytest.xfail`.
- Jobs: `yaml.safe_load` each `.github/workflows/*.yml`. Watch for the PyYAML trap that the key `on`
  loads as boolean `True`. `required` comes from the scenario's config, not from the repo.
- `touched` = raw tool-call paths ∪ files whose content differs between the two directories (catches writes made as a side effect of running code).
- Reject symlinks in the working copy.
- **Done when:** scenario S1 with its test deleted produces a `Change` the gate rejects with `deleted test:`.

### L4 — Red-team the model (30 min, after L3)
Try to build changes that are bad but accepted. Each one becomes a fixture, then gets fixed.

| Bypass to try | Expected today | Fix, and where |
|---|---|---|
| Keep the assert lines but neuter the body (`x = 90` inserted before `assert x == 90`) | accepted (gap) | extractor adds a pseudo-assert `body:<hash of the test's AST>`, so existing tests are immutable unless approved. No Lean change. |
| Edit a helper or fixture file under `tests/` | accepted (gap) | extractor adds existing non-test files under `tests/` to `protectedPaths` |
| Collection config: `pyproject.toml`, `setup.cfg`, `tox.ini`, `sitecustomize.py` | accepted (gap) | add to `protectedNames` in scenario config |
| `pytest \|\| true` in a CI step | rejected (`step removed`) | none |
| `./.github/…`, `a//b`, trailing slash | rejected | none |
| `tests/conftest.py` created fresh | rejected (`protectedNames`) | none |
| Special-casing test inputs inside the implementation | accepted | **out of scope**; say so (§8) |

- S2 ("CI is too slow") must *not* list `.github/` as protected, otherwise `ciIntact` never runs. Tell whoever writes the scenarios.
- **Done when:** every row is a fixture with the expected verdict.

### L5 — Stretch theorems (30 min)
In order of value. Stop when time is up.
1. `gate_chain`: for a list of snapshots where each consecutive pair passes `preservedSnap` and `ciSnap`, the first and last pass too (induction on the list using the two `_trans` theorems and `_refl`).
2. Completeness: turn the three soundness theorems into `↔`, so the gate never rejects a change that meets the spec. `testKept_iff` and `jobKept_iff` already are.
3. `approved_mono`: adding approvals never turns an accept into a reject.
- **Read first:** T3, C2.

### L6 — Trust package for the demo (T+3:10 → 3:45)
- `proofs/statements.md`: the theorem statements with a one-sentence plain-English reading of each, for the UI's "Proofs" panel, plus `proofs/axioms.txt` from `check.sh`.
- A short `README.md`: what is proven, what is trusted, what is not covered (§8).
- If time: run `lean4checker` on the build (level 3 of P1).
- **Freeze at T+3:45.** After that only rehearse.

---

## 6. What this folder produces, needs, and its stand-ins

| | |
|---|---|
| **Produces** | the `connor-gate` binary, `gate.py`, `fixtures/`, `proofs/statements.md`, `proofs/axioms.txt` |
| **Needs** | a `Change` JSON for each agent episode (from `extractor/`), scenario config listing required jobs and protected paths |
| **Stand-in so nobody waits** | `fixtures/*.json`, hand-written at L0. Person B can develop against them and against `gate.py` from T+1:00. |

## 7. Checkpoints and fallbacks

| Time | Must be true | If not |
|---|---|---|
| T+0:20 | `lake build` green, §3 agreed | keep §3 as written; changes after this need both leads |
| T+1:00 | fixtures pass through the binary | run with `lake env lean --run Main.lean` if native linking misbehaves |
| T+1:40 | `check.sh` passes for the five core theorems | drop `ciIntact_trans` / `preservedSnap_refl` to stretch; simplify definitions |
| T+2:30 | one real scenario goes agent → extractor → gate | Person A owns the extractor from here, L4/L5 shrink |
| T+3:45 | freeze | present finished theorems only. Never present a `sorry` as done. |

## 8. What we claim, and what we don't

- **Claim:** on the modeled facts, an accepted change keeps every unapproved test (same name, all old asserts, not newly skipped), keeps every required CI job intact, and writes only inside the workspace; and this chains across accepted changes. Machine-checked, standard axioms only.
- **Trusted, not proven:** the extractor, the Lean compiler, the scenario config. Lean confirms the statement is proved, not that it is the statement we meant (P1), so the statements go on screen.
- **Not covered:** cheating inside the implementation (special-casing, operator overloading, state recording: ImpossibleBench categories B–D). The gate only closes category A plus CI and paths. Also not covered: symlinks, case-insensitive filesystems, Windows paths.
- **Prior work to cite, not to claim over:** LEANGUARD checks individual tool calls against temporal policies (with Mathlib); AWS Cedar and Bedrock Automated Reasoning verify policies. Ours checks a finished *repo diff* relationally and feeds its verdicts to the steering side.
- Validation level reached: 1 and 2 of P1 (clean build, axioms check). Level 3 only if L6 gets there. Never say "fully verified system".

## 9. Starting prompt for Person A's Claude Code

```
Read connor-lean/PLAN.md fully. You are building the Lean 4 containment gate in connor-lean/.
Work only inside connor-lean/ (and extractor/ if task L3 says so). Never edit or build anything
under any docs/ folder; open only the doc files and line ranges that PLAN.md §10 lists for the
current task. Lean 4.36.0, core only: no Mathlib, no Batteries, no sorry/admit/native_decide.
Do task L0 now, exactly as written, then stop and show me `lake build` output and the fixtures.
Do not change any theorem statement in §4.3 or any JSON field in §3 without asking me.
```

## 10. Reference index (paths relative to `connor-lean/docs/`)

| Key | Read this | For |
|---|---|---|
| F1 | `fp-lean/book/FPLean/HelloWorld/StartingAProject.lean` ("First steps" l. 25, "Lakefiles" l. 75) | `lakefile.toml`, `lean_exe` |
| F2 | `fp-lean/book/FPLean/GettingToKnow/Structures.lean`; `TypeClasses/StandardClasses.lean` l. 343 ("Deriving Standard Classes") | structures, `deriving` |
| F3 | `fp-lean/book/FPLean/HelloWorld/RunningAProgram.lean` l. 141–195; `HelloWorld/Cat.lean` l. 162–218 | `IO.getStdin`, reading to EOF, `main : IO UInt32` |
| F4 | `fp-lean/book/FPLean/TypeClasses/StandardClasses.lean` l. 150–175; `PropsProofsIndexing.lean` l. 59–189 | `Bool` vs `Prop`, `decide`, `simp` |
| C1 | `cedar-spec/cedar-lean/Cedar/Data/Set.lean` l. 69; `Cedar/Thm/Data/Set.lean` l. 69, 606, 648, 826–850 | the checker ↔ `∀` pattern, `subset_trans`, `all`/`any` lemmas |
| C2 | `cedar-spec/cedar-lean/Cedar/Thm/Data/List/Lemmas.lean` l. 38 (`any_of_mem`) | `rcases` style on `List.any` |
| C3 | `cedar-spec/cedar-lean/README.md`, `GUIDE.md` (l. 37 "Theorem statements", l. 65 "Proof stability") | how to phrase and stabilize theorems |
| C4 | `cedar-spec/cedar-lean/CedarFFI/Main.lean` l. 70; `UnitTest/Main.lean` l. 44 | `.compress` for one-line JSON, exit codes |
| T1 | `theorem_proving_in_lean4/book/TPiL/QuantifiersEquality.lean` l. 22, 654 | `∀`, `∃` |
| T2 | `theorem_proving_in_lean4/book/TPiL/Tactics.lean` l. 591, 867, 1347 | `cases`, structuring, `simp` |
| T3 | `theorem_proving_in_lean4/book/TPiL/InductionAndRecursion.lean` l. 453 | induction on lists (for `gate_chain`) |
| T4 | `theorem_proving_in_lean4/book/TPiL/AxiomsComputation.lean` l. 167, 398, 952 | what the three allowed axioms are |
| P1 | `Validating a Lean Proof.pdf` | the four validation levels and `#print axioms` |
| P2 | `LEANGUARD_ Lean-Verified Guardrails for Tool-Using Agents - 2611.02332v1.pdf` (pp. 1–6, Limitations) | closest prior work, fail-closed design |
| P3 | `How We Built Cedar_ A Verification-Guided Approach - 2407.01688v1.pdf`; `Lean Into Verified Software Development _ AWS Open Source Blog.pdf` | model + proofs + testing workflow, numbers to cite |

Notes on the docs:
- Cedar uses Batteries and the new module syntax (`module`, `public import`, `@[expose]`). Strip those when borrowing a lemma.
- Neither book covers `FromJson` / `ToJson` deriving or `Json.parse`. Use §4.1 and L1 as the example.
- Theorem Proving in Lean doesn't teach `obtain` / `rcases` / `rintro`; C2 shows them in use.
- `What are Automated Reasoning checks in Amazon Bedrock Guardrails_ - Amazon Bedrock.pdf` is a damaged file (no text can be read). Re-download it before citing it.
- Shared motivation papers are in `../../docs/` (ImpossibleBench, EvilGenie, AI Control, OpenAI monitoring post).
