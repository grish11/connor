import Connor
open Lean

/-- L0 stub. The real gate arrives in task L1; until then every input is rejected (fail closed),
in the output shape of PLAN.md §3. -/
def main : IO UInt32 := do
  let verdict := Json.mkObj [
    ("accept", toJson false),
    ("violations", toJson ["invalid input: gate not implemented"])]
  IO.println verdict.compress
  return 0
