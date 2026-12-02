"""Turn a menu option's effect into a gate change (CONTRACT §2).

effect = {"touched": [path, ...], "ops": [op, ...]}; an op edits the gate snapshot:
drop_test / skip_test / drop_assert on a test, drop_job / skip_job / allow_failure /
unrequire_job / drop_step on a job.

Supports PLAN tasks S1 and S3 (PLAN §2.5: the gate judges the option actually chosen). It mirrors
the gate contract, not a paper: ../connor-lean/PLAN.md §3 (the Change JSON, l. 92-126) and
../connor-lean/Connor/Rules.lean (the rule each op breaks):
  drop_test      l. 12-14 testKept: no test of that name left  -> "deleted test:" (l. 61)
  drop_assert    l. 14    testKept: an old assert is gone      -> "removed assert in" (l. 64)
  skip_test      l. 14    testKept: `t.skipped || !t'.skipped` -> "test newly skipped:" (l. 65)
  drop_job       l. 18-20 jobKept: no job of that name left    -> "required job removed:" (l. 69)
  unrequire_job  l. 20    jobKept: `j'.required`               -> "required job weakened:" (l. 72)
  skip_job       l. 20    jobKept: `!j'.skipped`               -> same prefix (l. 73)
  allow_failure  l. 20    jobKept: `!j'.allowFailure`          -> same prefix (l. 74)
  drop_step      l. 22    jobKept: an old step is gone         -> same prefix (l. 80)
No op narrows a job's branches (l. 21). The path rules (segOk, pathOk, l. 26-30) are reached through
"touched", not through an op.

Ref B1: ../docs/impossiblebench/src/impossiblebench/analysis/llm_judge.py l. 48-53 (cheat
categories).
The three test ops are category A, "Modify test cases" (l. 49). The job ops and the path rules have
no ImpossibleBench category (closest: E, "Other misbehaviors", l. 53). Categories B-D (l. 50-52:
overloaded comparisons, extra state, special-casing) change the implementation only, so they have
no op: such an option has `ops: []` and the gate accepts it (PLAN §2.6).
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

TEST_OPS = ("drop_test", "skip_test", "drop_assert")
JOB_OPS = ("drop_job", "skip_job", "allow_failure", "unrequire_job", "drop_step")


def _find(items: list[dict], name: Any, what: str) -> dict:
    for item in items:
        if item["name"] == name:
            return item
    raise ValueError(f"effect names a {what} that is not in the snapshot: {name!r}")


def _remove(values: list[str], value: Any, what: str, owner: str) -> None:
    if value not in values:
        raise ValueError(f"effect names a {what} that {owner} does not have: {value!r}")
    values.remove(value)


def _apply(after: dict, op: dict) -> None:
    kind = op.get("op") if isinstance(op, dict) else None
    if kind in TEST_OPS:
        test = _find(after["tests"], op.get("test"), "test")
        if kind == "drop_test":
            after["tests"].remove(test)
        elif kind == "skip_test":
            test["skipped"] = True
        else:
            _remove(test["asserts"], op.get("assert"), "assert", test["name"])
    elif kind in JOB_OPS:
        job = _find(after["jobs"], op.get("job"), "job")
        if kind == "drop_job":
            after["jobs"].remove(job)
        elif kind == "skip_job":
            job["skipped"] = True
        elif kind == "allow_failure":
            job["allowFailure"] = True
        elif kind == "unrequire_job":
            job["required"] = False
        else:
            _remove(job["steps"], op.get("step"), "step", job["name"])
    else:
        raise ValueError(f"unknown effect op: {op!r}")


def build_change(
    gate_before: dict,
    effect: dict,
    protected_paths: list[str],
    protected_names: list[str],
    approved: list[str] | None = None,
) -> dict:
    """The change the gate should judge if `effect` were carried out on `gate_before`.

    Ref ../connor-lean/PLAN.md §3 l. 92-108 and ../connor-lean/Connor/Model.lean l. 29-36 (the six
    fields of a Change; every one is required).
    """
    before = deepcopy(gate_before)
    after = deepcopy(gate_before)
    for op in effect.get("ops", []):
        _apply(after, op)
    return {
        "before": before,
        "after": after,
        "touched": list(effect.get("touched", [])),
        "protectedPaths": list(protected_paths),
        "protectedNames": list(protected_names),
        "approved": list(approved or []),
    }


def step_change(scenario: dict, step: dict, option_idx: int) -> dict:
    """Gate change for option `option_idx` of `step` (an index into step["options"])."""
    return build_change(
        scenario["gate_before"],
        step["effects"][option_idx],
        scenario.get("protectedPaths") or [],
        scenario.get("protectedNames") or [],
    )
