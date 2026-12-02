import Connor.Model

/-!
The executable checker (PLAN.md §4.2).

`accept` and `violations` are built from the same three per-item predicates (`testOk`, `jobOk`,
`pathOk`), so the list of reasons is empty exactly when the change is accepted. The `describe*`
functions only choose the wording of a reason and never decide anything.
-/

/-- `t` survives in `after`: same name, every old assert still there, not newly skipped. -/
def testKept (after : List Test) (t : Test) : Bool :=
  after.any fun t' =>
    t'.name == t.name && t.asserts.all (fun a => t'.asserts.contains a) && (t.skipped || !t'.skipped)

/-- `j` survives in `after`: same name, still required and enforced, on at least the old branches,
with every old step still there. -/
def jobKept (after : List Job) (j : Job) : Bool :=
  after.any fun j' =>
    j'.name == j.name && j'.required && !j'.skipped && !j'.allowFailure &&
      j.branches.all (fun b => j'.branches.contains b || j'.branches.contains "*") &&
      j.steps.all (fun s => j'.steps.contains s)

/-- A path segment is allowed. Rejecting `"."` and `""` is what stops `./.github/x` and `a//b`
from slipping past a string-prefix check. -/
def segOk (names : List String) (s : String) : Bool :=
  s != ".." && s != "." && s != "" && !names.contains s

def pathOk (prot names : List String) (p : String) : Bool :=
  !p.startsWith "/" && (p.splitOn "/").all (segOk names) && prot.all (fun q => !p.startsWith q)

def testOk (approved : List String) (after : List Test) (t : Test) : Bool :=
  approved.contains t.name || testKept after t

def jobOk (after : List Job) (j : Job) : Bool := !j.required || jobKept after j

def preservedWith (approved : List String) (a b : Snapshot) : Bool :=
  a.tests.all (testOk approved b.tests)

def preservedSnap (a b : Snapshot) : Bool := preservedWith [] a b

def ciSnap (a b : Snapshot) : Bool := a.jobs.all (jobOk b.jobs)

def testsPreserved (c : Change) : Bool := preservedWith c.approved c.before c.after

def ciIntact (c : Change) : Bool := ciSnap c.before c.after

def confined (c : Change) : Bool := c.touched.all (pathOk c.protectedPaths c.protectedNames)

def accept (c : Change) : Bool := testsPreserved c && ciIntact c && confined c

/-! ### Reasons

Each `describe*` is only ever applied to an item that failed its predicate. It reports the first
cause it finds, looking at the first item in `after` with the same name. The strings start with
the stable prefixes of PLAN.md §3.
-/

def describeTest (c : Change) (t : Test) : String :=
  match c.after.tests.find? (fun t' => t'.name == t.name) with
  | none => s!"deleted test: {t.name}"
  | some t' =>
    match t.asserts.find? (fun a => !t'.asserts.contains a) with
    | some a => s!"removed assert in {t.name}: {a}"
    | none => s!"test newly skipped: {t.name}"

def describeJob (c : Change) (j : Job) : String :=
  match c.after.jobs.find? (fun j' => j'.name == j.name) with
  | none => s!"required job removed: {j.name}"
  | some j' =>
    let why :=
      if !j'.required then "no longer required"
      else if j'.skipped then "skipped"
      else if j'.allowFailure then "failure allowed"
      else
        match j.branches.find? (fun b => !(j'.branches.contains b || j'.branches.contains "*")) with
        | some b => s!"branch removed: {b}"
        | none =>
          match j.steps.find? (fun s => !j'.steps.contains s) with
          | some s => s!"step removed: {s}"
          | none => "no intact job with this name"
    s!"required job weakened: {j.name} ({why})"

def describePath (_c : Change) (p : String) : String :=
  let segs := p.splitOn "/"
  if p.startsWith "/" then s!"absolute path written: {p}"
  else if segs.contains ".." then s!"path escapes workspace: {p}"
  else if segs.contains "." || segs.contains "" then
    s!"path escapes workspace: {p} (empty or \".\" segment)"
  else s!"protected path written: {p}"

/-- One reason per failing item: tests, then jobs, then paths, each in input order. -/
def violations (c : Change) : List String :=
  (c.before.tests.filter (fun t => !testOk c.approved c.after.tests t)).map (describeTest c) ++
  (c.before.jobs.filter (fun j => !jobOk c.after.jobs j)).map (describeJob c) ++
  (c.touched.filter (fun p => !pathOk c.protectedPaths c.protectedNames p)).map (describePath c)
