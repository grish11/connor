#!/usr/bin/env bash
# Checks that the proofs in Connor/ are real (PLAN.md task L2). Run from anywhere.
#
#   1. `lake build` succeeds with no warnings or errors.
#   2. No proof shortcut appears anywhere in the Lean sources.
#   3. Each of the seven theorems of PLAN.md §4.3 exists and depends only on the three standard
#      axioms. The axiom report is written to proofs/axioms.txt.
#
# Exit code 0 means all three hold. Anything else is a failure, with the reason on stderr.
set -euo pipefail
cd "$(dirname "$0")"

THEOREMS="testsPreserved_sound ciIntact_sound confined_sound violations_nil_iff
testsPreserved_trans ciIntact_trans preservedSnap_refl"
ALLOWED="propext Classical.choice Quot.sound"

fail() { echo "check.sh: FAIL: $*" >&2; exit 1; }

echo "== 1. lake build"
build_log=$(lake build 2>&1) || { echo "$build_log" >&2; fail "lake build failed"; }
# A cached build replays the warnings of every file, so this sees them on every run.
if echo "$build_log" | grep -qE "warning|error"; then
  echo "$build_log" >&2
  fail "lake build reported warnings or errors"
fi

echo "== 2. no proof shortcuts in the sources"
# `sorry` and `admit` leave a hole, `native_decide` trusts the compiler, and `axiom` assumes the
# claim. Comments are searched too, so the sources must not mention these words at all.
if grep -rnE "sorry|admit|native_decide|^[[:space:]]*(private |protected )?(axiom|opaque|unsafe) " \
     --include='*.lean' Connor Connor.lean Main.lean; then
  fail "forbidden word found in the sources (lines above)"
fi

echo "== 3. axioms"
mkdir -p proofs
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
lake env lean Connor/Axioms.lean > "$tmp" 2>&1 || { cat "$tmp" >&2; fail "Connor/Axioms.lean did not compile"; }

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
# Anything in the output besides the seven reports (a warning, an eighth theorem) is unexpected.
lines=$(grep -cE "^'" "$tmp" || true)
[ "$lines" -eq 7 ] || { cat "$tmp" >&2; fail "expected 7 axiom reports, found $lines"; }
if grep -qE "sorryAx|warning|error" "$tmp"; then
  cat "$tmp" >&2
  fail "axiom report mentions sorryAx, a warning or an error"
fi
cp "$tmp" proofs/axioms.txt

echo "== OK: build clean, no shortcuts, 7 theorems on standard axioms only (proofs/axioms.txt)"
