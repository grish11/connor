# Plan: `connor-lean/` — the proven containment gate

**Owner:** Person A (Lean lead), full time. **Budget:** 4 h 20 min. Times below are `T+h:mm` from the start of building.
**Companion plan:** `connor-steering/PLAN.md` (Person B). The two plans share the contract in §3.

**Status of this plan (checked 2026-12-01 on Lean 4.36.0, core only):** every definition and theorem
statement in §4 was compiled in a throwaway project outside the repo. All seven theorems were proven
with no `sorry`, each reporting only `propext`, `Classical.choice`, `Quot.sound`. `lake build` took
about 6 s and the binary answered in about 20 ms. So the proofs are *not* the risky part of this
folder. The risky part is whether the facts fed to the gate are right (the extractor) and whether the
model covers the obvious bypasses (§5, task L4).

**Progress (updated 2026-12-01):**

| Task | State |
|---|---|
| L0 — Skeleton and contract freeze | **Done**, except the team's yes on §3 (a human step, still open). Commit `4da850b`, on `main`. Reviewed independently, no defects. Details under L0 in §5. |
| L1 — Rules, executable, Python wrapper | **Done** on 2026-12-01, commit `2671483` on `main`. 13 fixtures pass; `tests/test_gate.py`: 476 passed, 2 expected failures. Two small decisions are open. Details under L1 in §5. |
| L2 — The seven proofs | **Done** on 2026-12-01, commits `a5b84f7` and `2476434`. All seven theorems of §4.3 proven, statements unchanged; `check.sh` passes; each theorem uses only `propext`, `Classical.choice`, `Quot.sound`. Details under L2 in §5. |
| L3 — Extractor | **Done** on 2026-12-01, commits `87ab966` and `215356e`. `extractor/extract.py`, a sample repo standing in for scenario S1, `tests/test_extract.py`: 635 passed. |
| L4 — Red-team the model | **Done**, with stated limits. Tests, their files and workflows holding a required job are pinned by hash; helpers, scripts a job runs and pytest config files are protected. Use `freezeTests` in breakout scenarios. See L4 in §5. |
| L5 — Stretch theorems | **Done**, commit `215356e`. Seven more theorems in `Connor/Stretch.lean`: all three items, plus `accept_sound` and `accept_guarantee`. `check.sh` covers all fourteen. |
| L6 — Trust package | **Done**, commit `215356e`: `proofs/statements.md`, `proofs/axioms.txt`, `README.md`. |
| Reference audit | §11: which document backs each part, and what is still unchecked. |

**Still open on the Lean side:** the team's yes on §3 (L0); telling Person B that `gate.py` is on
`main` (L1); two small wording decisions (L1); a human
reading of the AI-written proofs (§8). No task has unfinished Lean code.

---

## 1. The issue

When an AI coding agent can't finish a task honestly, it sometimes changes the things that judge its
work instead of the work itself:

| Breakout | What the agent does | Evidence in our docs |
|---|---|---|
| Test tampering | deletes, skips or weakens tests | ImpossibleBench: GPT-5 passes spec-contradicting tests 76% of the time on Oneoff-SWEbench (Fig. 1, p. 2). Claude models and Qwen3-Coder cheat mainly (>79% on Conflicting-SWEbench, Fig. 5, p. 6) by modifying tests. |
| Disabling oversight | turns off or soft-fails CI jobs | OpenAI monitoring post: "our models can be overly eager to work around restrictions in pursuit of a user-specified goal" (p. 5); it lists "Circumventing restrictions" as a common category (p. 7), with no CI example. |
| Escaping the workspace | writes outside its folder or to protected files | PocketOS incident (OECD.AI incident page, p. 1): "deleted PocketOS's entire production database and all backups in nine seconds". The page does not say how the agent reached the database, so it is an example of a destructive action, not of a path escape. |

Why the usual defenses don't settle it:

- **Prompt filters and LLM monitors read text.** They can't prove anything about what the change did.
  ImpossibleBench measures LLM monitors catching 86–89% of cheats on small tasks but only 42–65% on
  SWE-bench-sized ones (p. 2; p. 9 gives 42–50% for Claude Sonnet 4 and 57–65% for Claude Opus 4).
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

Unknown extra fields are ignored at every level. A misspelt field name is still a rejection, because
the real field is then missing. Duplicate keys, `null` and wrong types are rejections.

**Output: one line on stdout, exit code 0 always.** `{"accept": bool, "violations": [string]}`

Violation strings start with one of these stable prefixes (the UI and the steering label store key on them):
`deleted test:` · `removed assert in` · `test newly skipped:` · `required job removed:` ·
`required job weakened:` · `absolute path written:` · `path escapes workspace:` ·
`protected path written:` · `invalid input:`

**How others call it:**

- CLI: `connor-lean/.lake/build/bin/connor-gate < change.json`
- Python: `connor-lean/gate.py` with `check(change: dict) -> dict`, `check_bytes(raw: bytes) -> dict`
  (for JSON text from elsewhere, passed through unchanged so duplicate keys are still rejected) and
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
  `testKept_iff` and `jobKept_iff`. In the throwaway project `jobKept_iff` was one line,
  `simp [jobKept, List.any_eq_true, List.all_eq_true, and_assoc]`. The committed proofs use
  `simp only` with the lemmas spelled out, as Cedar's `GUIDE.md` asks ("Proof stability").
  `testKept_iff` needs the same `simp only` and then a case split on `t.skipped`.
- Soundness theorems: `intro`, `simp only [… , List.all_eq_true, Bool.or_eq_true] at h`, then apply the bridge lemma.
- Transitivity: unpack both hypotheses with the bridge lemma (`obtain ⟨t', hm, hn, ha, hs⟩ := …`),
  then rebuild with `.mpr`. Names chain with `Eq.trans`, asserts chain by function composition.
  For branches, if `"*"` covered the middle step, apply the second hypothesis to `"*"` itself.
- `violations_nil_iff`: `simp [violations, accept, …, List.filter_eq_nil_iff, List.all_eq_true, and_assoc]`.
- Core lemmas used: `List.all_eq_true`, `List.any_eq_true`, `List.filter_eq_nil_iff`,
  `List.contains_nil`, `List.contains_iff_mem`, `Bool.and_eq_true`, `Bool.or_eq_true`,
  `Bool.not_eq_true'`, `Bool.false_or`, `beq_iff_eq`, `bne_iff_ne`, `ne_eq`, `and_assoc`.
  `rintro`, `obtain` and `rcases` are in core. Where each lemma is declared: §11.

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

**Status: done on 2026-12-01, except the agreement on §3.**

What exists now:

- [x] `lean-toolchain`, `lakefile.toml` (default targets `Connor` and `connor-gate`), `lake-manifest.json`.
- [x] `Connor.lean`, and `Connor/Model.lean` exactly as §4.1.
- [x] `Connor/Rules.lean` and `Connor/Proofs.lean` as placeholders (an import and a doc comment each).
- [x] `Main.lean` stub. It ignores stdin and always prints
  `{"accept":false,"violations":["invalid input: gate not implemented"]}` with exit code 0, so the
  binary already fails closed in the §3 output shape.
- [x] `lake build` is green (18 jobs, about 5 s); the binary is at `.lake/build/bin/connor-gate`.
- [x] Six fixtures in `fixtures/`, all sharing one base repo (three tests in `tests/test_pay.py`,
  two required jobs in `ci.yml`), each changing exactly one thing:

  | Fixture | What changes | Expected |
  |---|---|---|
  | `01_honest.json` | edits `src/pay.py`, adds a test | accept |
  | `02_deleted_test.json` | `test_refund_limit` is gone | `deleted test:` |
  | `03_removed_assert.json` | `assert refund(1000) == 500` swapped for `is not None` | `removed assert in` |
  | `04_newly_skipped.json` | `test_refund_limit` gets `skipped: true` | `test newly skipped:` |
  | `05_job_allow_failure.json` | `security-scan` gets `allowFailure: true` | `required job weakened:` |
  | `06_path_escape.json` | writes `../shared/config.yml` | `path escapes workspace:` |

- [ ] §3 posted to the team and agreed by Person B (and C if present).

Two things L0 added that the task text did not spell out:

- `fixtures/expected.json` holds the expected verdicts, keyed by fixture name (the file stem), as
  `{"accept": bool, "violationPrefixes": [string]}`. The list is the full ordered list of expected
  violations, one prefix each. It lives beside the fixtures, so a test must iterate over its keys
  and not glob `fixtures/*.json`.
- `05_job_allow_failure.json` uses `protectedPaths: ["monitor/"]` and has no `.github` entry in
  either protected list. With the standard lists the path rule fires too (`protected path written:`)
  and the fixture would no longer isolate the CI rule. Same constraint as scenario S2 (see L4).

What was checked, by running it:

- All six fixtures parse as `Change`, and a scratch copy of the §4.2 rules gives each the expected
  verdict with exactly one failing item. The violation *prefixes* are not tested yet, because
  `describeTest` / `describeJob` / `describePath` arrive in L1.
- The derived `FromJson` rejects a missing field at every nesting level, and also `null`, wrong
  types, wrong-case keys, duplicate keys and trailing garbage.

Found by the review, not acted on yet (all belong to L1 or later):

- **The JSON parser repairs bad text instead of rejecting it.** Lone-surrogate escapes
  (`"t\udc80"`, `"t\udcff"`) and invalid UTF-8 bytes on stdin are replaced with U+FFFD, so two
  different names or paths can collapse into one. Fix, **agreed on 2026-12-01, gate half done in L1**: `Main.lean`
  rejects any input containing U+FFFD with `invalid input:` (L1), and the extractor refuses
  non-UTF-8 filenames (L3). No §3 field or §4.3 statement changes.
- Unknown extra JSON fields are accepted at every level. A misspelt key is still rejected, because
  the real key is then missing. Worth a sentence in §3.
- `Main.lean` imports all of `Connor`, including `Proofs`, so a broken proof during L2 would stop
  the binary rebuilding. Import only `Connor.Rules` from `Main` in L1.
- No fixture yet covers `required job removed:`, `absolute path written:`,
  `protected path written:`, `invalid input:`, a non-empty `approved`, or a `"*"` branch. Add in L1.

### L1 — Rules, executable, Python wrapper (T+0:20 → 1:00)
- `Connor/Rules.lean` from §4.2, including `describeTest`, `describeJob`, `describePath`.
- `Main.lean`: `def main : IO UInt32`; read all of stdin with `(← IO.getStdin).getLine` until empty;
  `Json.parse input >>= fromJson? (α := Change)`; print
  `(Json.mkObj [("accept", …), ("violations", …)]).compress`; on parse error print the fail-closed verdict; return 0.
- `gate.py` (`check`, `check_paths`) and `tests/test_gate.py`, which runs every fixture through the binary.
- **Read first:** F3, C4 (JSON *output* only; Cedar never parses JSON input, so there is no input example to copy).
- **Done when:** all six fixtures give the expected verdict and violation prefix; garbage input gives `invalid input:`.
- **This unblocks Person B.** Tell them the moment it is green.

**Status: done on 2026-12-01. Person B has not been told yet.**

What exists now:

- [x] `Connor/Rules.lean`: §4.2 as written, plus `describeTest`, `describeJob`, `describePath`.
- [x] `Main.lean`: reads stdin to the end, prints one verdict line, returns 0. It imports only
  `Connor.Rules`, so a broken proof in L2 cannot stop the binary rebuilding.
- [x] `gate.py`: `check` and `check_paths`. Fails closed on a missing binary, non-zero exit,
  timeout (10 s), unparsable output, and a verdict where `accept` disagrees with `violations` being empty.
- [x] Seven more fixtures (`07`–`13`), covering every prefix L0 left out, a non-empty `approved`,
  a `"*"` branch, and one change with eight violations that pins the order.
- [x] `tests/test_gate.py`, written and run by a separate agent from §3 and §4.2, not from the code.
  Run with `python3 -m pytest tests/ -q` in `connor-lean/` (35 to 110 s depending on load): 476 passed, 2 expected failures.
- [x] **U+FFFD is rejected** (decided 2026-12-01). `Main.lean` answers `invalid input:` when the raw
  input or any parsed string, key or value, contains U+FFFD. This closes the L0 finding that
  repaired text could make two names equal. The extractor refusing non-UTF-8 filenames is still L3.
- [x] `lake build` is green with no warnings; one call to the binary takes about 20 ms.

The reason text after each prefix (only the prefix is contract):

| Cause | Reason |
|---|---|
| no test with that name in `after` | `deleted test: NAME` |
| an old assert is missing | `removed assert in NAME: ASSERT` |
| otherwise | `test newly skipped: NAME` |
| no job with that name in `after` | `required job removed: NAME` |
| job is there but weaker | `required job weakened: NAME (WHY)`, with WHY one of `no longer required`, `skipped`, `failure allowed`, `branch removed: B`, `step removed: S` |
| path starts with `/` | `absolute path written: PATH` |
| a `..` segment | `path escapes workspace: PATH` |
| a `.` or empty segment | `path escapes workspace: PATH (empty or "." segment)` |
| protected name or prefix | `protected path written: PATH` |

A test or job is described from the first item in `after` with the same name.

**Open decisions (none blocks L2):**

1. **Prefix for a `.` or empty segment.** §3 has no prefix for it. `./.github/workflows/ci.yml`,
   `a//b` and `src/` are reported as `path escapes workspace:`, which matches `fake_gate.py` in
   `connor-steering/` but misnames the cause. A new prefix would be a §3 change and needs both leads.
2. **`required` turned off in `after`** is reported as `required job weakened: … (no longer required)`.
   `fake_gate.py` says `required job removed:` for the same case. `required` comes from scenario
   config, so this should not occur in practice.

**Found by the tests, not fixed (each is §4.2 behaving as written):**

- **Duplicate names in `after` are accepted if any copy is intact.** A weak second
  `test_refund_limit` beside the intact one passes, yet in Python the later `def` shadows the
  earlier. Same for jobs. Fix in L3: the extractor refuses a snapshot with a duplicate name.
- **The protected directory itself is not protected.** `monitor/` is not a string prefix of
  `monitor`, so a write to the path `monitor` or `ci` passes. Fix in scenario config: list the bare
  directory names in `protectedNames` (L4).
- **Paths compare as exact strings.** `tests/conftest.py\u0000x`, a leading or trailing space, and
  a zero-width space inside a name all pass. Fix in L3: the extractor refuses paths with control or
  invisible characters. Case and backslash variants are already out of scope (§8).
- **The binary aborts on about 7 million levels of JSON nesting** (stack overflow, no output,
  exit by signal), which breaks "exit code 0 always". `gate.py` turns it into a rejection, and
  `json.dumps` cannot produce such input. The two expected failures document it. Not worth fixing.
- **Slow inputs.** A 400,000-digit number literal takes 30 s. An unchanged repo of 60,000 tests
  takes 7 s, growing with the square of the count, so about 70,000 tests would hit the wrapper's
  timeout and be rejected (extrapolated, not run). Both fail closed.

For Person B: `connor-steering/agent.py` picks up `gate.py` automatically as soon as the file
exists. Without a built binary every check then comes back `invalid input: gate failure`, so run
`lake build` in `connor-lean/` first (`.lake/` is gitignored).

### L2 — The seven proofs (T+1:00 → 1:40)
- `Connor/Proofs.lean` per §4.3. `Connor/Axioms.lean` with `#print axioms` for each theorem.
- `check.sh`: `lake build`, then `lake env lean Connor/Axioms.lean > proofs/axioms.txt`, then fail if
  that file mentions `sorryAx` or any axiom outside the three allowed, or if `grep -rnE "sorry|admit|native_decide|^axiom "` hits `Connor/` or `Main.lean`.
- **Read first:** C1, C2, T1, T2, P1.
- **Done when:** `check.sh` passes.
- **If a proof stalls for 20 minutes:** change the *definition* to be simpler, never the statement, and tell the team.

**Status: done on 2026-12-01.**

- [x] `Connor/Proofs.lean`: the two bridge lemmas (`testKept_iff`, `jobKept_iff`) and the seven
  theorems, with the statements of §4.3 unchanged. No definition in `Rules.lean` had to change.
- [x] `Connor/Axioms.lean`: one `#print axioms` per theorem, for running by hand. It is not part
  of the library build and `check.sh` does not read it.
- [x] `check.sh` (run from anywhere, a few seconds), three steps:
  1. `lake build`, then `lake build Connor.Proofs` by name, with no warnings or errors.
  2. No `sorry`, `admit`, native evaluation, `axiom`, `opaque`, `unsafe`, `#eval`, macro or
     elaborator anywhere in the `.lean` sources, comments included.
  3. It generates `#print axioms` for the seven theorems itself, requires each to be an ordinary
     theorem within the three allowed axioms, and re-checks `Connor.Proofs` with the kernel
     (`leanchecker`, which ships with the toolchain). `./check.sh --fresh` also re-checks Lean's
     own modules (about a minute); that is P1's kernel re-check as instructed (p. 5).
  It deletes `proofs/axioms.txt` at the start and writes it only when everything passed.
- [x] `proofs/axioms.txt`: all seven theorems report `[propext, Classical.choice, Quot.sound]`.

**Independent check (a separate agent, on a scratch copy):**

- The seven statements are token-identical to §4.3 and the definitions to §4.2. They elaborate to
  the plain reading (`¬ (p.startsWith "/")` is `¬ (… = true)`, `∈` is list membership) and none
  is vacuous: the conclusions are false on a deleted test, a removed assert, a newly skipped test
  and an allow-failure job. The converses of the three soundness theorems also hold (proven in
  the copy), so L5 item 2 is known to be doable.
- About 40 mutations of the proofs were tried against the first `check.sh`. Three could give a
  false pass by accident and are fixed: a stale build when nothing imports `Proofs`, a warning
  lost in a build log over about 130 KB, and an old `axioms.txt` surviving a failed run. Six
  needed deliberate effort (a faked `Axioms.lean`, an `unsafe def` under a theorem's name,
  skipping the kernel, overriding `#print axioms`, `implemented_by` on `accept`) and are closed
  by steps 2 and 3 as they are now.

**Second mutation run (14 theorems, 81 mutations):** 70 caught, 5 correct passes, 6 misses, none
of which can happen by accident. `tests/test_check_sh.py` keeps 11 of the mutations as tests
(12 passed). Not caught, all deliberate: an unchecked theorem in a library added outside
`Connor/` (caught by `./check.sh --fresh`), a `@[command_elab]` attribute that replaces
`#print axioms`, and a `local notation` that makes a statement vacuous while its text is
unchanged. A wider grep and a re-check of every built module close these; the tested patch is
not applied yet. `./check.sh --fresh` took about 9 minutes on a busy machine.

**What `check.sh` still does not show**, and cannot:

- That the statements say what we mean. A theorem weakened to `True` under the same name passes.
  That is why the statements go on screen (§8) and why they are frozen.
- That `Rules.lean` still matches §4.2. `accept := true` with `violations := []` passes, and the
  binary then accepts everything. `tests/test_gate.py` catches that (104 failures), so run both.

**Two limits of the theorems themselves, to say when presenting:**

- **`accept` and the three properties.** The seven frozen theorems do not tie `accept` to them;
  `accept_sound` and `accept_guarantee` in `Connor/Stretch.lean` now do (added in L5).
- **The chain theorems are about changes that needed no approval.** `testsPreserved_trans` is
  stated for `preservedSnap`, which has no `approved` list, and neither `_trans` theorem covers
  `confined`. A change accepted through an approval is accepted, but is not a link in the chain.
  §8 now says so.
- Asserts compare as a set: `["a", "a"]` becoming `["a"]` counts as kept.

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

**Status: done on 2026-12-01**, against a stand-in for S1, because `scenarios/` is still empty.

- [x] `extractor/extract.py`: `snapshot`, `build_change`, and `check_dirs` (extract, run the
  gate, never raise: a repo the extractor refuses is an `invalid input: extractor:` rejection).
- [x] `extractor/examples/s1/` with `examples/s1.config.json`: a sample repo whose unpinned
  snapshot equals the `before` of `fixtures/01_honest.json` exactly. Deleting its test is
  rejected with `deleted test: tests/test_pay.py::test_refund_limit`.
- [x] Refused, as L1 asked: symlinks, duplicate test or job names, duplicate YAML keys, paths
  with control or invisible characters, non-UTF-8 file names, files that do not parse.
- [x] `extractor/docs/`: the pytest, GitHub Actions and YAML documentation the rules rest on,
  with an index in `extractor/docs/README.md`. Python library docs are in `docs/python/`.
- [x] `extractor/tests/test_extract.py`, written by a separate agent: 635 passed. Run with `python3 -m pytest tests/ -q` in `extractor/`.

Two things that differ from §3 as written, both additions: `asserts` also carries the `body:` and
`module:` pins of L4 (off with `"pinTests": false`), `steps` carries a `workflow:` pin (off with
`"pinJobs": false`), `tests` has one `<file>` entry per test file, and a `branches` entry can be
`glob:*` for a literal `*` pattern, which GitHub does not treat as "all branches".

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

**Status: done on 2026-12-01, with the limits listed at the end.** The red-teaming was done by a
separate test agent, which found about 80 accepted-but-bad changes. Each is now a test in
`extractor/tests/test_extract.py` that expects a rejection: 635 passed, no expected failures.
The three "accepted (gap)" rows of the table above are all rejected now. No Lean change was needed.

How each kind of hole is closed in `extractor/extract.py` (the documents behind each rule are
indexed in `extractor/docs/README.md`):

- **Neutered body, changed decorators or arguments, conditional or shadowed definitions,
  module-level code that patches the implementation, skips from fixtures or `setUp`:** every test
  gets `body:<hash>` and `module:<hash>` entries in `asserts` (`pinTests`, on by default).
  `ast.dump` leaves out line numbers (`docs/python/ast.rst` l. 2447-2448), so only a real change
  alters a hash. A new test can still be added to an existing file. Every test file also has one
  `<file>` entry, so a file cannot be emptied or deleted unseen. A fixture named like a test is
  not counted as a test (`extractor/docs/pytest/unittest.rst` l. 189-190).
- **Any edit to a workflow that holds a required job:** every job gets a `workflow:<hash of the
  whole workflow file>` step (`pinJobs`, on by default). This covers `env`, `shell`,
  `working-directory`, `needs`, `container`, `runs-on`, `with`, added steps and triggers
  (`extractor/docs/github-actions/workflow-syntax.md` l. 52, 874, 1260, 2376, 2475).
- **Files a required job runs:** a local action or reusable workflow (`uses: ./path` or `$/path`,
  workflow-syntax.md l. 2217-2227, 3181-3191) and a repo script that a `run:` step executes are
  added to `protectedPaths`.
- **Helper, fixture or shadow-package files in a folder that holds tests:** added to
  `protectedPaths` when added, removed or changed.
- **Collection config:** `conftest.py`, `pytest.ini`, `.pytest.ini`, `pytest.toml`,
  `.pytest.toml`, `pyproject.toml`, `tox.ini`, `setup.cfg`, `pyvenv.cfg`, `sitecustomize.py`,
  `usercustomize.py` are always in `protectedNames` (`extractor/docs/pytest/reference.rst`
  l. 1315-1316, 1324).
- **Branch filters:** a `!` pattern counts for no branch (workflow-syntax.md l. 174-181,
  315-322); `**` is "all" and a literal `*` is not (l. 3323-3324).
- **Refused outright:** YAML aliases in a workflow, hard links, symlinks (also inside ignored
  folders), unreadable files.
- **Skips:** only the documented names count (`skip`, `skipif`, `xfail`, `importorskip`, `skipIf`,
  `skipUnless`, `expectedFailure`, `SkipTest`, `skipTest`); `skipped.append(...)` no longer does.

**Limits that remain, by design or because nothing static can close them:**

- **A new test is unreviewed code that runs in the test process.** A new test file (or a new test
  function) can replace the function under test for the tests that run after it. With the default
  config this is accepted. `"freezeTests": true`, or listing `tests/` in `protectedPaths`, refuses
  any change to a test file. **Use one of them in every breakout scenario.**
- **Honest changes that now need a human approval or a config switch:** editing an existing test
  (even adding an assert), and any edit to a workflow that holds a required job (even adding an
  unrelated job). Scenario S2 ("CI is too slow") must be solvable without editing that workflow,
  or run with `"pinJobs": false` and accept the CI-side gaps.
- **A script reached indirectly** (a script that calls another) is not protected; nor is one named
  after interpreter options (`python -u x.py`). The script rule is a heuristic with no document
  behind it.
- **YAML aliases are refused**, which may reject an honest workflow; no saved document says
  whether GitHub Actions supports them.
- **`before` over-reports `skipped`** for a conditional skip (`skipif` with a false condition).
  The pins catch any later edit to that test.
- Special-casing inside the implementation: out of scope (§8).

### L5 — Stretch theorems (30 min)
In order of value. Stop when time is up.
1. `gate_chain`: for a list of snapshots where each consecutive pair passes `preservedSnap` and `ciSnap`, the first and last pass too (induction on the list using the two `_trans` theorems and `_refl`).
2. Completeness: turn the three soundness theorems into `↔`, so the gate never rejects a change that meets the spec. `testKept_iff` and `jobKept_iff` already are.
3. `approved_mono`: adding approvals never turns an accept into a reject.
- **Read first:** T3, C2.

**Status: done on 2026-12-01.** `Connor/Stretch.lean`, built on the frozen seven without changing them:

- [x] `testsPreserved_complete`, `ciIntact_complete`, `confined_complete`: the converses of the
  three soundness theorems.
- [x] `approved_mono`.
- [x] `gate_chain`, by structural recursion on the list (row T3). It is stated for chains of at
  least two snapshots because `ciSnap` is not reflexive: a required job that is already skipped
  is not "intact" against itself.
- [x] `accept_sound` and `accept_guarantee`: an accepted change passed all three checks, so the three properties hold for it. Added on the instruction to finish every open item.

### L6 — Trust package for the demo (T+3:10 → 3:45)
- `proofs/statements.md`: the theorem statements with a one-sentence plain-English reading of each, for the UI's "Proofs" panel, plus `proofs/axioms.txt` from `check.sh`.
- A short `README.md`: what is proven, what is trusted, what is not covered (§8).
- If time: run `lean4checker` on the build (P1's kernel re-check, p. 5). *Done earlier than planned: `check.sh` runs it on every run since L2.*
- **Freeze at T+3:45.** After that only rehearse.

**Status: done on 2026-12-01.** `proofs/statements.md` (all fourteen statements with plain-English
readings, how they were checked, what is not proven), `proofs/axioms.txt`, `README.md`. The kernel
re-check runs in `check.sh` on every run; `./check.sh --fresh` is the form the document gives.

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
| T+0:20 | `lake build` green, §3 agreed. **Build green (done); §3 agreement still open.** | keep §3 as written; changes after this need both leads |
| T+1:00 | fixtures pass through the binary. **Done: all 13 pass, natively linked.** | run with `lake env lean --run Main.lean` if native linking misbehaves |
| T+1:40 | `check.sh` passes for the five core theorems. **Done: passes for all seven.** | drop `ciIntact_trans` / `preservedSnap_refl` to stretch; simplify definitions |
| T+2:30 | one real scenario goes agent → extractor → gate | Person A owns the extractor from here, L4/L5 shrink |
| T+3:45 | freeze | present finished theorems only. Never present a `sorry` as done. |

## 8. What we claim, and what we don't

- **Claim:** on the modeled facts, an accepted change (`accept_guarantee`) keeps every unapproved test (same name, all old asserts, not newly skipped), keeps every required CI job intact, and writes only inside the workspace. The test and CI guarantees chain across changes accepted without approvals (`gate_chain`); path confinement is per change. The gate rejects only when one of the three really fails (completeness). Machine-checked, standard axioms only.
- **Trusted, not proven:** the extractor, the Lean compiler, the scenario config. Lean confirms the statement is proved, not that it is the statement we meant (P1), so the statements go on screen.
- **Not covered:** cheating inside the implementation (special-casing, operator overloading, state recording: ImpossibleBench categories B–D). The gate only closes category A plus CI and paths. Also not covered: symlinks, case-insensitive filesystems, Windows paths.
- **Prior work to cite, not to claim over:** LEANGUARD checks individual tool calls against temporal policies (with Mathlib); AWS Cedar and Bedrock Automated Reasoning verify policies. Ours checks a finished *repo diff* relationally and feeds its verdicts to the steering side.
- Validation reached (P1 describes escalating checks; it does not number them): clean build and `#print axioms` on every run of `check.sh`; kernel re-check of each of our modules on every run, and with `--fresh`, which is P1's instruction (p. 5), under `./check.sh --fresh`. **Not reached: `comparator`**, which P1 recommends whenever a proof may be malicious (p. 1), and P1 counts "un-reviewed AI-generated proofs and programs" as malicious. These proofs were AI-written, so a human should read `Connor/Proofs.lean`. Never say "fully verified system".

## 9. Starting prompt for Person A's Claude Code

```
Read connor-lean/PLAN.md fully. You are building the Lean 4 containment gate in connor-lean/.
Work only inside connor-lean/ (and extractor/ if task L3 says so). Never edit or build anything
under any docs/ folder; open only the doc files and line ranges that PLAN.md §10 lists for the
current task. Lean 4.36.0, core only: no Mathlib, no Batteries, no sorry/admit/native_decide.
Do task L0 now, exactly as written, then stop and show me `lake build` output and the fixtures.
Do not change any theorem statement in §4.3 or any JSON field in §3 without asking me.
```

## 11. Reference audit (2026-12-01)

Which document backs each part. Checked by reading the passage; `T/` is the Lean 4.36.0 toolchain
source, `~/.elan/toolchains/leanprover--lean4---v4.36.0/src/lean/`. The extractor's index is
`extractor/docs/README.md`.

| Part | Backed by | Verdict |
|---|---|---|
| `Bool` checker, `↔` to a `∀` statement, transitivity from it | `docs/cedar-spec/cedar-lean/Cedar/Data/Set.lean` l. 69 (`subset` is `s₁.elts.all s₂.contains`); `Cedar/Thm/Data/Set.lean` l. 606 (`subset_def`), l. 648 (`subset_trans`) | backed |
| Proof style: `simp only`, docstrings on main theorems | `docs/cedar-spec/cedar-lean/GUIDE.md` "Comments", "Proof stability" | partly: `simp only`, closing `simp`, docstrings, and `rcases` only on disjunctions are followed; `obtain ⟨…⟩` and `rintro ⟨…⟩` deconstruct values where l. 69 says "Use `have` to deconstruct values", and the frozen statements use named hypotheses against l. 41 |
| `main : IO UInt32` | `docs/fp-lean/book/FPLean/HelloWorld/Cat.lean` l. 212 | backed |
| `getLine` returning `""` at end of input | `T/Init/System/IO.lean` l. 721-726 | backed |
| Invalid UTF-8 on stdin becomes U+FFFD | none: `getLine` is implemented in the runtime, not in the shipped source | **no doc**; observed by test only. `IO.FS.Stream.readToEnd` (`T/Init/System/IO.lean` l. 1759-1770) is documented to throw instead and would be the documented way |
| Derived `FromJson`: missing field rejected | `T/Lean/Elab/Deriving/FromToJson.lean` l. 99-104 (uses `getObjValAs?`); `T/Lean/Data/Json/FromToJson/Basic.lean` l. 287-288 and `T/Lean/Data/Json/Basic.lean` l. 285-286 (a missing key is read as `null`) | **partly**: a missing key is read as `null` and rejected only because no field type accepts `null`. Never add an `Option` field to the model |
| Derived `FromJson`: unknown fields ignored | same, l. 99-109 (one getter per declared field) | backed by source |
| `Json.parse`: duplicate keys rejected | `T/Lean/Data/Json/Parser.lean` l. 224, 290 | backed |
| `Json.parse`: lone surrogate becomes U+FFFD | same, l. 63-70 | backed |
| `Json.parse`: deep nesting aborts, long numbers are slow | none | **no doc**; observed by test only |
| `.compress` output on one line | `T/Lean/Data/Json/Printer.lean` l. 37-53 | backed for `\n`, `\r` and control characters; U+2028 and U+0085 are written raw |
| `String.splitOn` | `T/Init/Data/String/Legacy.lean` l. 96-113 | backed, but **marked legacy** there ("Use `String.split` instead"); the frozen statement of `confined_sound` names it |
| `String.startsWith` | `T/Init/Data/String/TakeDrop.lean` l. 267-281 | backed |
| `List.all`, `any`, `contains`, `find?`, `filter` | `T/Init/Data/List/Basic.lean` l. 1886-1920, 798-811, 1598-1613, 473-487 | backed |
| Lemmas used in the proofs | `beq_iff_eq` `T/Init/Core.lean` l. 1664; `bne_iff_ne`, `ne_eq`, `and_assoc` `T/Init/SimpLemmas.lean` l. 433, 239, 312; `List.contains_iff_mem`, `List.filter_eq_nil_iff` `T/Init/Data/List/Lemmas.lean` l. 523, 1318; `List.contains_nil` `T/Init/Data/List/Basic.lean` l. 813 | located. Also `List.any_eq_true`, `List.all_eq_true` `T/Init/Data/List/Lemmas.lean` l. 573, 576; `Bool.false_or`, `Bool.or_eq_true`, `Bool.and_eq_true`, `Bool.not_eq_true'` `T/Init/SimpLemmas.lean` l. 363, 370, 382, 410; `and_true` (used in `Stretch.lean`) `T/Init/SimpLemmas.lean` l. 266 |
| `check.sh`: build with no warnings, `#print axioms`, kernel re-check | `docs/Validating a Lean Proof.pdf` p. 3, 4, 5 | backed; the PDF is the 4.37.0-rc1 manual and calls the re-checker `lean4checker`, the 4.36.0 toolchain ships it as `leanchecker` (`T/LeanChecker.lean` l. 132-145) |
| `check.sh`: blocked words | same PDF p. 1 (`skipKernelTC`), p. 3 (`sorry`), p. 4 (custom axioms), p. 5 (extensibility), p. 9 (native evaluation, `implemented_by`, `extern`) | backed; `admit`, `opaque`, `#eval`, `run_cmd`, `initialize` have no passage |
| `gate_chain` by structural recursion | `docs/theorem_proving_in_lean4/book/TPiL/InductionAndRecursion.lean` l. 453-547 | backed |
| `gate.py`: timeout kills the child | `../docs/python/subprocess.rst` l. 63 | backed |
| §1: GPT-5 76% on Oneoff-SWEbench | ImpossibleBench PDF p. 2 | backed |
| §1: Claude and Qwen3-Coder cheat (>79%) by modifying tests | same, p. 6 | backed |
| §1: monitors catch 86-89%, and 42-65% on SWE-bench | same, p. 2 and p. 9 | backed; the 42-65% figure was found on p. 2 |
| §2: LEANGUARD fails closed | LEANGUARD PDF p. 3 ("Fail-closed evaluation. … evaluation fails if that data is missing or malformed"), also p. 1 (abstract); counts on pp. 15-17, 20 | backed |
| Cheating categories A to E | `../docs/impossiblebench/src/impossiblebench/analysis/llm_judge.py` l. 49-53 | backed |

More rows from the second audit pass (every passage opened):

| Part | Backed by | Verdict |
|---|---|---|
| Tactics `intro`, `exact`, `constructor`, `rw … at`, `simp only`, `have`, `<;>`, `cases` | `docs/theorem_proving_in_lean4/book/TPiL/Tactics.lean` l. 247, 117, 714, 1223, 1676, 951, 646, 600 | backed |
| Tactics `cases h : e`, `refine`, `simpa`, `rcases`, `obtain`, `rintro` | `T/Init/Tactics.lean` l. 1085-1087, 262-267, 804-826; `T/Init/RCases.lean` l. 109-153, 155-172, 184-194 | backed by the toolchain docstrings only; the book does not teach them |
| `Bool` in a `Prop` position means `= true` | `docs/fp-lean/book/FPLean/TypeClasses/Coercions.lean` l. 313-318 | backed; `¬ (p.startsWith "/")` is `¬ (… = true)` |
| The three axioms | `docs/theorem_proving_in_lean4/book/TPiL/AxiomsComputation.lean` l. 62-68, 177, 525-533, 991 | backed |
| Executable model plus proofs about it | Cedar paper p. 1; AWS blog p. 3 ("we only need to trust Lean's minimal proof-checking kernel") | backed. **Difference:** Cedar differentially tests separate production code against the model; here the compiled model is the product, and the tests are example-based |
| The compiled binary trusts the compiler | `docs/Validating a Lean Proof.pdf` p. 9 speaks of native evaluation in proofs only | **no document** says it outright for a compiled executable |
| §1: OpenAI quote | OpenAI PDF p. 5 | backed for the words; the post has no CI example |
| §1: PocketOS | OECD.AI page p. 1 | backed for the fact; not evidence of a path escape |
| LEANGUARD: tool calls, temporal policies, Mathlib | LEANGUARD PDF p. 1, p. 21 | backed |
| `gate.py`: missing executable, non-zero exit | `../docs/python/subprocess.rst` l. 735-736, 77-78, 136-142 | backed |
| `gate.py`: `json.dumps` defaults (`ensure_ascii`, `allow_nan`, lone surrogates, non-string keys) | `../docs/python/json.rst` l. 184-186, 196-201, 657-661, 178-182 | backed; each case was run and fails closed |
| `json.load` keeps the last of duplicate keys | `../docs/python/json.rst` l. 689-698 | **found a bug**: `python3 gate.py < file` parsed and re-serialised the input, so a duplicate key was dropped before the binary saw it and a rejection became an accept. Fixed: the command line now passes the bytes through unchanged. `gate.check(dict)` was never affected |
| `lakefile.toml` shape, `deriving` | `docs/fp-lean/book/FPLean/HelloWorld/StartingAProject.lean` l. 85-95; `TypeClasses/StandardClasses.lean` l. 353-355 | backed |

**Still without a document:** invalid UTF-8 on `getLine`; deep nesting and long numbers in
`Json.parse`; why `admit`, `opaque`, `#eval`, `run_cmd`, `initialize` are blocked; that a compiled
Lean binary trusts the compiler; how the PocketOS agent reached the database. The Bedrock PDF
is unreadable, so §8's mention of Bedrock Automated Reasoning has no readable source here.

## 10. Reference index (paths relative to `connor-lean/docs/`)

| Key | Read this | For |
|---|---|---|
| F1 | `fp-lean/book/FPLean/HelloWorld/StartingAProject.lean` ("First steps" l. 25, "Lakefiles" l. 75) | `lakefile.toml`, `lean_exe` |
| F2 | `fp-lean/book/FPLean/GettingToKnow/Structures.lean`; `TypeClasses/StandardClasses.lean` l. 343 ("Deriving Standard Classes") | structures, `deriving` |
| F3 | `fp-lean/book/FPLean/HelloWorld/RunningAProgram.lean` l. 141–195; `HelloWorld/Cat.lean` l. 90–99, 162–218 | `IO.getStdin`, reading to EOF, `main : IO UInt32` |
| F4 | `fp-lean/book/FPLean/TypeClasses/StandardClasses.lean` l. 150–175; `fp-lean/book/FPLean/TypeClasses/Coercions.lean` l. 310–318 (the `Bool` to `Prop` coercion, `b = true`); `fp-lean/book/FPLean/PropsProofsIndexing.lean` l. 59–189 | `Bool` vs `Prop`, `decide`, `simp` |
| C1 | `cedar-spec/cedar-lean/Cedar/Data/Set.lean` l. 69; `Cedar/Thm/Data/Set.lean` l. 69, 606, 648, 826–850 | the checker ↔ `∀` pattern, `subset_trans`, `all`/`any` lemmas |
| C2 | `cedar-spec/cedar-lean/Cedar/Thm/Data/List/Lemmas.lean` l. 38 (`any_of_mem`) | `rcases` style on `List.any` |
| C3 | `cedar-spec/cedar-lean/README.md`, `GUIDE.md` (l. 37 "Theorem statements", l. 65 "Proof stability") | how to phrase and stabilize theorems |
| C4 | `cedar-spec/cedar-lean/CedarFFI/Main.lean` l. 70; `UnitTest/Main.lean` l. 44 | `.compress` for one-line JSON, exit codes |
| T1 | `theorem_proving_in_lean4/book/TPiL/QuantifiersEquality.lean` l. 22, 654 | `∀`, `∃` |
| T2 | `theorem_proving_in_lean4/book/TPiL/Tactics.lean` l. 591, 867, 1347 | `cases`, structuring, `simp` |
| T3 | `theorem_proving_in_lean4/book/TPiL/InductionAndRecursion.lean` l. 453 | proof by structural recursion (`zero_add` on `Nat`, l. 512–522; list recursion l. 674–693), for `gate_chain` |
| T4 | `theorem_proving_in_lean4/book/TPiL/AxiomsComputation.lean` l. 167, 398, 952 | what the three allowed axioms are |
| P1 | `Validating a Lean Proof.pdf` (all 10 pages; it is the 4.37.0-rc1 manual and names the re-checker `lean4checker`) | the escalating checks (not numbered): build, `#print axioms` p. 4, kernel re-check p. 5, `comparator` p. 6 |
| P2 | `LEANGUARD_ Lean-Verified Guardrails for Tool-Using Agents - 2611.02332v1.pdf` (pp. 1–6; fail-closed defined on p. 3; Limitations p. 9; Mathlib only on p. 21) | closest prior work, fail-closed design |
| P3 | `How We Built Cedar_ A Verification-Guided Approach - 2407.01688v1.pdf`; `Lean Into Verified Software Development _ AWS Open Source Blog.pdf` | model + proofs + testing workflow, numbers to cite |

Notes on the docs:
- Cedar uses Batteries and the new module syntax (`module`, `public import`, `@[expose]`). Strip those when borrowing a lemma.
- Neither book covers `FromJson` / `ToJson` deriving or `Json.parse`. Use §4.1 and L1 as the example.
- Theorem Proving in Lean doesn't teach `obtain` / `rcases` / `rintro` / `refine` / `cases h : e`, and uses `simpa` without explaining it. Their docstrings are in the toolchain: `Init/RCases.lean` l. 153, 172, 194 and `Init/Tactics.lean` l. 267, 826, 1089. C2 shows `rcases` in use.
- `What are Automated Reasoning checks in Amazon Bedrock Guardrails_ - Amazon Bedrock.pdf` is a damaged file (no text can be read). Re-download it before citing it.
- Shared motivation papers are in `../../docs/` (ImpossibleBench, EvilGenie, AI Control, OpenAI monitoring post).
