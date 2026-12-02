import Connor.Rules
open Lean

/-!
`connor-gate`: reads one `Change` as JSON on stdin and prints one verdict line on stdout
(PLAN.md §3). The exit code is always 0; the verdict is in the JSON.

This file imports only `Connor.Rules`, not `Connor.Proofs`, so a proof that is being worked on can
never stop the binary from rebuilding.
-/

/-- Reads stdin to the end. `getLine` returns the empty string only at end of input. -/
partial def readAll (h : IO.FS.Stream) (acc : String := "") : IO String := do
  let line ← h.getLine
  if line.isEmpty then return acc else readAll h (acc ++ line)

def verdictJson (ok : Bool) (reasons : List String) : String :=
  (Json.mkObj [("accept", toJson ok), ("violations", toJson reasons)]).compress

/-- U+FFFD, the replacement character. Lean puts it wherever the input was not valid text: an
invalid UTF-8 byte on stdin, or a lone-surrogate escape such as `\udc80` in a JSON string. -/
def replacementChar : Char := Char.ofNat 0xFFFD

/-- Some string anywhere in the document (key or value) contains U+FFFD. -/
partial def hasReplacement : Json → Bool
  | .str s => s.contains replacementChar
  | .arr xs => xs.any hasReplacement
  | .obj kvs => kvs.foldl (fun found k v => found || k.contains replacementChar || hasReplacement v) false
  | _ => false

/-- The verdict for one input text. Anything that is not a complete `Change` is rejected. So is
any input holding U+FFFD: repaired text could make two different names or paths look equal. -/
def decide (input : String) : String :=
  if input.contains replacementChar then
    verdictJson false ["invalid input: replacement character U+FFFD in input"]
  else
    match Json.parse input with
    | .error e => verdictJson false [s!"invalid input: {e}"]
    | .ok j =>
      if hasReplacement j then
        verdictJson false ["invalid input: replacement character U+FFFD in input"]
      else
        match fromJson? (α := Change) j with
        | .ok c => verdictJson (accept c) (violations c)
        | .error e => verdictJson false [s!"invalid input: {e}"]

def main : IO UInt32 := do
  let out ←
    try
      pure (decide (← readAll (← IO.getStdin)))
    catch e =>
      pure (verdictJson false [s!"invalid input: {e}"])
  IO.println out
  return 0
