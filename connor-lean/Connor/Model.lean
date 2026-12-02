import Lean
open Lean

/-!
The facts the gate decides on (PLAN.md §4.1). Field names are the JSON contract of PLAN.md §3:
renaming one changes the wire format for the extractor, the UI and the steering side.
-/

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
