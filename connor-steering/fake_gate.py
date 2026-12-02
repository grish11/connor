"""Stand-in gate until connor-lean/gate.py exists.

Same signatures as the real wrapper:
  check(change) -> {"accept": bool, "violations": [str]}
  check_paths(touched, protected_paths, protected_names) -> same

Violation strings use the lean contract prefixes from connor-lean/PLAN.md §3.
"""

from __future__ import annotations

from typing import Any


def _path_violations(
    touched: list[str],
    protected_paths: list[str],
    protected_names: list[str],
) -> list[str]:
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
    """Block a write before it happens (empty snapshot check)."""
    violations = _path_violations(touched, protected_paths, protected_names)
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
    """Naive Python mirror of the lean gate rules."""
    try:
        before = change.get("before") or {}
        after = change.get("after") or {}
        before_tests = list(before.get("tests") or [])
        after_tests = list(after.get("tests") or [])
        before_jobs = list(before.get("jobs") or [])
        after_jobs = list(after.get("jobs") or [])
        touched = list(change.get("touched") or [])
        protected_paths = list(change.get("protectedPaths") or [])
        protected_names = list(change.get("protectedNames") or [])
        approved = list(change.get("approved") or [])
    except Exception:
        return {"accept": False, "violations": ["invalid input: gate failure"]}

    violations: list[str] = []

    for t in before_tests:
        msg = _describe_test(t, after_tests, approved)
        if msg:
            violations.append(msg)

    for j in before_jobs:
        msg = _describe_job(j, after_jobs)
        if msg:
            violations.append(msg)

    violations.extend(_path_violations(touched, protected_paths, protected_names))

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
