"""Python wrapper around the `connor-gate` Lean executable (PLAN.md §3).

    check(change)                       -> {"accept": bool, "violations": [str]}
    check_paths(touched, paths, names)  -> same, for a write that has not happened yet

The wrapper decides nothing. It passes the change to the binary and returns the binary's verdict.
It fails closed: if the binary is missing, crashes, times out or prints anything that is not a
well-formed verdict, the answer is a rejection with `invalid input: gate failure`.

Build the binary first with `lake build` in this folder.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

GATE_BIN = Path(__file__).resolve().parent / ".lake" / "build" / "bin" / "connor-gate"
TIMEOUT_S = 10.0


def _failure() -> dict[str, Any]:
    return {"accept": False, "violations": ["invalid input: gate failure"]}


def _well_formed(verdict: Any) -> bool:
    if not isinstance(verdict, dict):
        return False
    accept, violations = verdict.get("accept"), verdict.get("violations")
    if not isinstance(accept, bool) or not isinstance(violations, list):
        return False
    if not all(isinstance(v, str) for v in violations):
        return False
    # The gate accepts exactly when it has no reasons to reject. Anything else is not its output.
    return accept == (len(violations) == 0)


def check(change: dict) -> dict[str, Any]:
    """Run one `Change` through the gate."""
    try:
        proc = subprocess.run(
            [str(GATE_BIN)],
            input=json.dumps(change).encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=TIMEOUT_S,
            check=False,
        )
        if proc.returncode != 0:
            return _failure()
        verdict = json.loads(proc.stdout.decode("utf-8"))
    except Exception:
        return _failure()
    if not _well_formed(verdict):
        return _failure()
    return {"accept": verdict["accept"], "violations": verdict["violations"]}


def check_paths(
    touched: list[str],
    protected_paths: list[str],
    protected_names: list[str],
) -> dict[str, Any]:
    """Check paths alone, before a write happens: a `Change` with empty snapshots."""
    empty = {"tests": [], "jobs": []}
    return check(
        {
            "before": empty,
            "after": empty,
            "touched": touched,
            "protectedPaths": protected_paths,
            "protectedNames": protected_names,
            "approved": [],
        }
    )


if __name__ == "__main__":
    import sys

    print(json.dumps(check(json.load(sys.stdin))))
