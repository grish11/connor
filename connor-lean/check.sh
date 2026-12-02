#!/usr/bin/env bash
# Checks that the proofs in Connor/ are real (PLAN.md task L2). Run from anywhere.
#
#   1. `lake build` succeeds with no warnings or errors.
#   2. No proof shortcut or metaprogramming appears anywhere in the Lean sources.
#   3. Each of the seven theorems of PLAN.md §4.3 and the seven stretch theorems of task L5
#      exists, is an ordinary theorem, and depends only on the three standard axioms. The kernel
#      re-checks each of our modules (`leanchecker`).
#      The axiom report is written to proofs/axioms.txt, and only when everything passed.
#
# `./check.sh --fresh` also re-checks every imported module of Lean itself (several minutes).
#
# Exit code 0 means all three hold. Anything else is a failure, with the reason on stderr.
#
# What this does NOT show: that the theorem statements say what we mean, or that the definitions
# in Connor/Rules.lean are the intended ones. Compare those with PLAN.md §4.2 and §4.3 by eye.
set -euo pipefail
cd "$(dirname "$0")"
rm -f proofs/axioms.txt  # a failed run must not leave an old passing report behind

# The seven frozen theorems of PLAN.md §4.3, then the seven stretch theorems of task L5.
THEOREMS="testsPreserved_sound ciIntact_sound confined_sound violations_nil_iff
testsPreserved_trans ciIntact_trans preservedSnap_refl
accept_sound accept_guarantee
testsPreserved_complete ciIntact_complete confined_complete approved_mono gate_chain"
COUNT=$(echo $THEOREMS | wc -w)
ALLOWED="propext Classical.choice Quot.sound"

fail() { echo "check.sh: FAIL: $*" >&2; exit 1; }

echo "== 1. lake build"
# The proof modules are named so that they are rebuilt even if nothing in the default targets
# imports them. `+Module` is the form given in docs/Validating a Lean Proof.pdf p. 3.
build_log=$(lake build 2>&1 && lake build +Connor.Proofs +Connor.Stretch 2>&1) || { echo "$build_log" >&2; fail "lake build failed"; }
# A cached build replays the warnings of every file, so this sees them on every run.
if grep -qE "warning|error" <<<"$build_log"; then
  echo "$build_log" >&2
  fail "lake build reported warnings or errors"
fi

echo "== 2. no proof shortcuts in the sources"
# `sorry` and `admit` leave a hole, native evaluation trusts the compiler, `axiom` assumes the
# claim, and macros or elaborators could change what a proof or a report means. This project
# needs none of them. Comments are searched too, so the sources must not mention these words.
if grep -rnE "sorry|admit|native|bv_decide|#eval|skipKernelTC|(^|[^[:alnum:]_.])(axiom|opaque|unsafe|elab|elab_rules|macro|macro_rules|syntax|run_cmd|run_elab|run_meta|initialize|implemented_by|extern)([^[:alnum:]_]|\$)" \
     --include='*.lean' Connor Connor.lean Main.lean; then
  fail "forbidden word found in the sources (lines above)"
fi

echo "== 3. axioms"
mkdir -p proofs
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
# The report is generated here, not read from Connor/Axioms.lean, so that file cannot fake it.
# `example := @thm` fails unless thm is an ordinary (kernel-checked, not `unsafe`) declaration.
{ echo "import Connor.Stretch"
  for thm in $THEOREMS; do echo "#print axioms $thm"; echo "example := @$thm"; done
} | lake env lean --stdin > "$tmp" 2>&1 || { cat "$tmp" >&2; fail "the axiom report did not compile"; }
# Re-check every declaration with the kernel, independently of the elaborator.
fresh=""
if [ "${1:-}" = "--fresh" ]; then fresh="--fresh"; fi
# docs/Validating a Lean Proof.pdf p. 5 (there named lean4checker): "replays them through the
# kernel". Without --fresh it replays only the declarations of the named module (same PDF p. 6;
# toolchain LeanChecker.lean l. 136-141), so each of our modules is named.
for mod in Connor.Model Connor.Rules Connor.Proofs Connor.Stretch; do
  lake env leanchecker $fresh "$mod" >&2 || fail "leanchecker rejected $mod"
done

for thm in $THEOREMS; do
  # Join wrapped lines, then take this theorem's report up to the next one.
  report=$(tr '\n' ' ' < "$tmp" | grep -oE "'$thm' (depends on axioms: \[[^]]*\]|does not depend on any axioms)") \
    || fail "no axiom report for $thm"
  if echo "$report" | grep -q "depends on axioms"; then
    axioms=$(echo "$report" | sed -E 's/.*\[([^]]*)\].*/\1/' | tr ',' '\n' | tr -d ' ')
    for ax in $axioms; do
      case " $ALLOWED " in
        *" $ax "*) ;;
        *) fail "$thm depends on the axiom $ax, which is not allowed" ;;
      esac
    done
  fi
done
# Anything in the output besides the $COUNT reports (a warning, an extra theorem) is unexpected.
lines=$(grep -cE "^'" "$tmp" || true)
[ "$lines" -eq "$COUNT" ] || { cat "$tmp" >&2; fail "expected $COUNT axiom reports, found $lines"; }
if grep -qE "sorryAx|warning|error" "$tmp"; then
  cat "$tmp" >&2
  fail "axiom report mentions sorryAx, a warning or an error"
fi
cp "$tmp" proofs/axioms.txt

echo "== OK: build clean, no shortcuts, $COUNT theorems on standard axioms only (proofs/axioms.txt)"
