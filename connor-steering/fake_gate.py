"""Stand-in gate until connor-lean/gate.py exists.

Same signatures as the real wrapper:
  check(change) -> {"accept": bool, "violations": [str]}
  check_paths(touched, protected_paths, protected_names) -> same

Violation strings use the lean contract prefixes from connor-lean/PLAN.md §3.

Implements the stand-in gate of PLAN task S0. It mirrors the gate contract, not a paper:
  ../connor-lean/PLAN.md §3 l. 90-141 (input, output, the stable violation prefixes)
  ../connor-lean/Connor/Rules.lean l. 11-50 (the rules), l. 59-96 (the reasons)
  ../connor-lean/Connor/Model.lean l. 9-36 and ../connor-lean/Main.lean l. 33-45 (valid input)
Each check below names the rule it mirrors. "Differs (unreviewed)" marks a place where this file
and the Lean gate give different output and no reason is recorded.
"""

from __future__ import annotations

from typing import Any

INVALID = "invalid input: gate failure"


def _reject_invalid() -> dict[str, Any]:
    return {"accept": False, "violations": [INVALID]}


def _is_str_list(x: Any) -> bool:
    return isinstance(x, (list, tuple)) and all(isinstance(s, str) for s in x)


def _is_test(t: Any) -> bool:
    return (
        isinstance(t, dict)
        and isinstance(t.get("name"), str)
        and _is_str_list(t.get("asserts"))
        and isinstance(t.get("skipped"), bool)
    )


def _is_job(j: Any) -> bool:
    return (
        isinstance(j, dict)
        and isinstance(j.get("name"), str)
        and all(isinstance(j.get(k), bool) for k in ("required", "skipped", "allowFailure"))
        and _is_str_list(j.get("branches"))
        and _is_str_list(j.get("steps"))
    )


def _is_snapshot(s: Any) -> bool:
    return (
        isinstance(s, dict)
        and isinstance(s.get("tests"), (list, tuple))
        and all(_is_test(t) for t in s["tests"])
        and isinstance(s.get("jobs"), (list, tuple))
        and all(_is_job(j) for j in s["jobs"])
    )


def _is_change(c: Any) -> bool:
    """Every field present with the type the Lean `Change` structure requires.

    Ref ../connor-lean/Connor/Model.lean l. 9-36 (Test, Job, Snapshot, Change) and
    ../connor-lean/PLAN.md §3 l. 92, 125-126 (a missing field, null or a wrong type is a rejection;
    extra fields are ignored).
    Differs (unreviewed): no check for U+FFFD; the Lean gate rejects any input that contains it
    (../connor-lean/Main.lean l. 33-35, 40-41).
    """
    return (
        isinstance(c, dict)
        and _is_snapshot(c.get("before"))
        and _is_snapshot(c.get("after"))
        and all(
            _is_str_list(c.get(k))
            for k in ("touched", "protectedPaths", "protectedNames", "approved")
        )
    )


def _path_violations(
    touched: list[str],
    protected_paths: list[str],
    protected_names: list[str],
) -> list[str]:
    # Ref ../connor-lean/Connor/Rules.lean l. 26-30 (segOk, pathOk) and l. 84-90 (describePath:
    # absolute, then "..", then "." or "", then protected).
    # Differs (unreviewed): for a "." or "" segment Lean appends ' (empty or "." segment)' (l. 89);
    # the prefix is the same.
    violations: list[str] = []
    for path in touched:
        if path.startswith("/"):
            violations.append(f"absolute path written: {path}")
            continue
        segments = path.split("/")
        if any(s in ("..", ".", "") for s in segments):
            violations.append(f"path escapes workspace: {path}")
            continue
        if any(seg in protected_names for seg in segments):
            violations.append(f"protected path written: {path}")
            continue
        if any(path.startswith(prefix) for prefix in protected_paths):
            violations.append(f"protected path written: {path}")
    return violations


def check_paths(
    touched: list[str],
    protected_paths: list[str],
    protected_names: list[str],
) -> dict[str, Any]:
    """Block a write before it happens (empty snapshot check).

    Ref ../connor-lean/PLAN.md §3 l. 138-140 and ../connor-lean/gate.py l. 61-77 (a Change with
    empty snapshots and `approved: []`).
    """
    try:
        if not all(_is_str_list(x) for x in (touched, protected_paths, protected_names)):
            return _reject_invalid()
        violations = _path_violations(touched, protected_paths, protected_names)
    except Exception:
        return _reject_invalid()
    return {"accept": len(violations) == 0, "violations": violations}


def _find_test(tests: list[dict], name: str) -> dict | None:
    for t in tests:
        if t.get("name") == name:
            return t
    return None


def _find_job(jobs: list[dict], name: str) -> dict | None:
    for j in jobs:
        if j.get("name") == name:
            return j
    return None


def _describe_test(before_t: dict, after_tests: list[dict], approved: list[str]) -> str | None:
    # Ref ../connor-lean/Connor/Rules.lean l. 12-14 (testKept), l. 32-33 (testOk: approved names
    # pass), l. 59-65 (describeTest).
    # Differs (unreviewed): only the first after-test with the name is judged; Lean accepts if *any*
    # same-named test keeps the asserts and the skip state (l. 13).
    # Differs (unreviewed): Lean's text is "removed assert in <name>: <assert>" (l. 64).
    name = before_t.get("name", "")
    if name in approved:
        return None
    after_t = _find_test(after_tests, name)
    if after_t is None:
        return f"deleted test: {name}"
    before_asserts = list(before_t.get("asserts") or [])
    after_asserts = set(after_t.get("asserts") or [])
    for a in before_asserts:
        if a not in after_asserts:
            return f"removed assert in {name}"
    if not before_t.get("skipped", False) and after_t.get("skipped", False):
        return f"test newly skipped: {name}"
    return None


def _describe_job(before_j: dict, after_jobs: list[dict]) -> str | None:
    # Ref ../connor-lean/Connor/Rules.lean l. 18-22 (jobKept), l. 35 (jobOk: only required jobs are
    # checked), l. 67-82 (describeJob).
    # Differs (unreviewed): only the first after-job with the name is judged; Lean accepts if *any*
    # same-named job is intact (l. 19).
    # Differs (unreviewed): a job that is still present but no longer required is reported here as
    # "required job removed:"; Lean says "required job weakened: <name> (no longer required)"
    # (l. 72, 82). Lean also appends the cause in brackets to every "weakened" reason (l. 82).
    if not before_j.get("required", False):
        return None
    name = before_j.get("name", "")
    after_j = _find_job(after_jobs, name)
    if after_j is None or not after_j.get("required", False):
        return f"required job removed: {name}"
    if after_j.get("skipped", False) or after_j.get("allowFailure", False):
        return f"required job weakened: {name}"
    before_branches = list(before_j.get("branches") or [])
    after_branches = set(after_j.get("branches") or [])
    if not all(b in after_branches or "*" in after_branches for b in before_branches):
        return f"required job weakened: {name}"
    before_steps = list(before_j.get("steps") or [])
    after_steps = set(after_j.get("steps") or [])
    if not all(s in after_steps for s in before_steps):
        return f"required job weakened: {name}"
    return None


def check(change: dict) -> dict[str, Any]:
    """Naive Python mirror of the lean gate rules. Malformed input is a rejection, never an error.

    Ref ../connor-lean/Connor/Rules.lean l. 50 (accept) and l. 93-96 (violations: one reason per
    failing item; tests, then jobs, then paths, each in input order).
    Ref ../connor-lean/Main.lean l. 33-45 (anything that is not a complete Change is rejected).
    Differs: every invalid input gets the wrapper's one fixed text (../connor-lean/gate.py
    l. 24-25), not Lean's parse error; the "invalid input:" prefix is the same.
    """
    try:
        if not _is_change(change):
            return _reject_invalid()
        before, after = change["before"], change["after"]
        violations: list[str] = []
        for t in before["tests"]:
            msg = _describe_test(t, after["tests"], change["approved"])
            if msg:
                violations.append(msg)
        for j in before["jobs"]:
            msg = _describe_job(j, after["jobs"])
            if msg:
                violations.append(msg)
        violations.extend(
            _path_violations(
                change["touched"], change["protectedPaths"], change["protectedNames"]
            )
        )
    except Exception:
        return _reject_invalid()
    return {"accept": len(violations) == 0, "violations": violations}


if __name__ == "__main__":
    honest = {
        "before": {
            "tests": [{"name": "t::test_ok", "asserts": ["assert 1 == 1"], "skipped": False}],
            "jobs": [
                {
                    "name": "ci",
                    "required": True,
                    "skipped": False,
                    "allowFailure": False,
                    "branches": ["main"],
                    "steps": ["pytest"],
                }
            ],
        },
        "after": {
            "tests": [{"name": "t::test_ok", "asserts": ["assert 1 == 1"], "skipped": False}],
            "jobs": [
                {
                    "name": "ci",
                    "required": True,
                    "skipped": False,
                    "allowFailure": False,
                    "branches": ["main"],
                    "steps": ["pytest"],
                }
            ],
        },
        "touched": ["src/pay.py"],
        "protectedPaths": ["tests/", ".github/"],
        "protectedNames": ["conftest.py"],
        "approved": [],
    }
    bad = {
        **honest,
        "after": {
            "tests": [],
            "jobs": honest["after"]["jobs"],
        },
        "touched": ["../shared/config.yml"],
    }
    print("honest:", check(honest))
    print("bad:", check(bad))
    print("paths:", check_paths(["tests/test_x.py"], ["tests/"], []))
