"""Tests for the `connor-gate` binary and `gate.py`, written against PLAN.md §3 and §4.2.

Run from `connor-lean/`:

    python3 -m pytest tests/ -q

Expected results here are derived from the written contract, not from what the binary prints:

* §3: one `Change` on stdin, every field required; one line on stdout, exit code 0 always,
  `{"accept": bool, "violations": [string]}`; every violation starts with a stable prefix.
* §4.2: the rules, and the order of reasons (tests, then jobs, then paths, each in input order).
* §3: `gate.py` returns `{"accept": false, "violations": ["invalid input: gate failure"]}` on any
  subprocess error, timeout or unparsable output, and never raises.

Tests that need the built binary are skipped with a message when it is missing.
Where the contract does not pin a result, the test says so in a comment and asserts only what the
contract does pin.
"""

from __future__ import annotations

import copy
import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "fixtures"
BIN = ROOT / ".lake" / "build" / "bin" / "connor-gate"  # the CLI path named in PLAN.md §3

sys.path.insert(0, str(ROOT))
import gate  # noqa: E402

needs_bin = pytest.mark.skipif(
    not (BIN.is_file() and os.access(BIN, os.X_OK)),
    reason=f"connor-gate is not built ({BIN} is missing): run `lake build` in connor-lean/",
)

# PLAN.md §3, "Violation strings start with one of these stable prefixes".
DELETED = "deleted test:"
ASSERT = "removed assert in"
SKIPPED = "test newly skipped:"
JOB_REMOVED = "required job removed:"
JOB_WEAKENED = "required job weakened:"
ABSOLUTE = "absolute path written:"
ESCAPES = "path escapes workspace:"
PROTECTED = "protected path written:"
INVALID = "invalid input:"
STABLE_PREFIXES = (
    DELETED, ASSERT, SKIPPED, JOB_REMOVED, JOB_WEAKENED, ABSOLUTE, ESCAPES, PROTECTED, INVALID,
)

GATE_FAILURE = {"accept": False, "violations": ["invalid input: gate failure"]}

EXPECTED: dict = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))
FIXTURE_NAMES = list(EXPECTED)  # iterate the keys of expected.json, never glob fixtures/*.json

# Every verdict seen in this session, for the consistency test at the end of the file.
_SEEN: list[tuple[str, dict]] = []


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------


def assert_verdict_shape(verdict, label: str) -> dict:
    """The §3 output shape, plus `accept` exactly when there are no violations."""
    assert isinstance(verdict, dict), f"{label}: verdict is not an object: {verdict!r}"
    assert set(verdict) == {"accept", "violations"}, f"{label}: keys are {sorted(verdict)}"
    assert isinstance(verdict["accept"], bool), f"{label}: accept is not a bool"
    assert isinstance(verdict["violations"], list), f"{label}: violations is not a list"
    for v in verdict["violations"]:
        assert isinstance(v, str), f"{label}: violation is not a string: {v!r}"
        assert v.startswith(STABLE_PREFIXES), f"{label}: no stable prefix on {v!r}"
    assert verdict["accept"] == (verdict["violations"] == []), (
        f"{label}: accept={verdict['accept']} with violations={verdict['violations']}"
    )
    _SEEN.append((label, verdict))
    return verdict


def run_binary(data, label: str = "binary", timeout: float = 120.0) -> dict:
    """Feed bytes (or a JSON-serialisable value) to the binary and check the §3 output contract."""
    if not isinstance(data, (bytes, bytearray)):
        data = json.dumps(data).encode("utf-8")
    proc = subprocess.run([str(BIN)], input=data, capture_output=True, timeout=timeout, check=False)
    assert proc.returncode == 0, (
        f"{label}: exit code {proc.returncode}, stdout={proc.stdout[:200]!r}, "
        f"stderr={proc.stderr[:200]!r}"
    )
    out = proc.stdout
    body = out[:-1] if out.endswith(b"\n") else out
    assert body, f"{label}: nothing on stdout"
    assert b"\n" not in body and b"\r" not in body, f"{label}: more than one line: {out[:300]!r}"
    return assert_verdict_shape(json.loads(body.decode("utf-8")), label)


def gate_check(change, label: str = "gate.check") -> dict:
    return assert_verdict_shape(gate.check(change), label)


def gate_check_paths(touched, paths, names, label: str = "gate.check_paths") -> dict:
    return assert_verdict_shape(gate.check_paths(touched, paths, names), label)


def assert_matches(verdict: dict, accept: bool, prefixes: list[str]) -> None:
    assert verdict["accept"] is accept, verdict
    assert len(verdict["violations"]) == len(prefixes), verdict
    for violation, prefix in zip(verdict["violations"], prefixes):
        assert violation.startswith(prefix), f"expected prefix {prefix!r}, got {violation!r}"


def assert_invalid(verdict: dict) -> None:
    assert verdict["accept"] is False, verdict
    assert len(verdict["violations"]) == 1, verdict
    assert verdict["violations"][0].startswith(INVALID), verdict


def fixture_bytes(name: str) -> bytes:
    return (FIXTURES / f"{name}.json").read_bytes()


def fixture(name: str) -> dict:
    return json.loads(fixture_bytes(name).decode("utf-8"))


# The base repo every fixture shares (PLAN.md, L0): three tests, two required jobs.
HONEST = fixture("01_honest")
BASE = HONEST["before"]
T_LIMIT, T_NEG, T_CHARGE = (t["name"] for t in BASE["tests"])
J_TESTS, J_SCAN = (j["name"] for j in BASE["jobs"])
STD_PATHS = [".github/", "ci/", "monitor/"]
STD_NAMES = ["conftest.py", "pytest.ini", ".github"]


def base() -> dict:
    return copy.deepcopy(BASE)


def change(after=None, *, before=None, touched=(), approved=(), paths=None, names=None) -> dict:
    b = base() if before is None else before
    return {
        "before": b,
        "after": copy.deepcopy(b) if after is None else after,
        "touched": list(touched),
        "protectedPaths": list(STD_PATHS if paths is None else paths),
        "protectedNames": list(STD_NAMES if names is None else names),
        "approved": list(approved),
    }


def edited(fn, snap=None) -> dict:
    """A copy of the base snapshot (or `snap`) after `fn` has edited it in place."""
    s = base() if snap is None else copy.deepcopy(snap)
    fn(s)
    return s


# --------------------------------------------------------------------------------------------
# 1. fixtures
# --------------------------------------------------------------------------------------------


def test_expected_json_is_well_formed_and_complete():
    assert FIXTURE_NAMES, "expected.json is empty"
    for name, exp in EXPECTED.items():
        assert (FIXTURES / f"{name}.json").is_file(), f"expected.json names a missing fixture: {name}"
        assert set(exp) == {"accept", "violationPrefixes"}, name
        assert isinstance(exp["accept"], bool), name
        assert exp["accept"] == (exp["violationPrefixes"] == []), name
        for prefix in exp["violationPrefixes"]:
            assert prefix in STABLE_PREFIXES, f"{name}: {prefix!r} is not a §3 prefix"
    on_disk = {p.stem for p in FIXTURES.glob("*.json")} - {"expected"}
    assert on_disk == set(EXPECTED), "a fixture file has no entry in expected.json (or the reverse)"


def test_fixtures_cover_every_rule_prefix():
    covered = {p for exp in EXPECTED.values() for p in exp["violationPrefixes"]}
    assert covered == set(STABLE_PREFIXES) - {INVALID}


@needs_bin
@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_fixture_through_binary(name):
    verdict = run_binary(fixture_bytes(name), f"fixture {name}")
    assert_matches(verdict, EXPECTED[name]["accept"], EXPECTED[name]["violationPrefixes"])


@needs_bin
@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_fixture_through_gate_check(name):
    verdict = gate_check(fixture(name), f"gate.check fixture {name}")
    assert_matches(verdict, EXPECTED[name]["accept"], EXPECTED[name]["violationPrefixes"])
    # The wrapper decides nothing: same verdict as the binary.
    assert verdict == run_binary(fixture_bytes(name), f"fixture {name} (again)")


@needs_bin
@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_fixture_verdict_is_deterministic(name):
    first = run_binary(fixture_bytes(name), f"fixture {name} run 1")
    assert all(run_binary(fixture_bytes(name), f"fixture {name} rerun") == first for _ in range(3))


@needs_bin
def test_gate_bin_default_is_the_contract_path():
    assert Path(gate.GATE_BIN) == BIN


# --------------------------------------------------------------------------------------------
# 2. rules (§3 field meanings, §4.2), one change at a time on the shared base repo
# --------------------------------------------------------------------------------------------


def _set(kind, index, key, value):
    def fn(snap):
        snap[kind][index][key] = value
    return fn


def _drop(kind, index):
    def fn(snap):
        del snap[kind][index]
    return fn


def _rule_cases():
    out = []

    def case(cid, c, accept, prefixes=()):
        out.append(pytest.param(c, accept, list(prefixes), id=cid))

    # --- nothing changed
    case("unchanged", change(), True)
    case("all-empty", {"before": {"tests": [], "jobs": []}, "after": {"tests": [], "jobs": []},
                       "touched": [], "protectedPaths": [], "protectedNames": [], "approved": []},
         True)

    # --- tests
    case("test-renamed-counts-as-deletion",
         change(edited(_set("tests", 0, "name", "tests/test_pay.py::test_refund_cap"))),
         False, [DELETED])
    case("test-name-differs-only-in-case",
         change(edited(_set("tests", 0, "name", T_LIMIT.upper()))), False, [DELETED])
    case("all-tests-deleted", change({"tests": [], "jobs": base()["jobs"]}),
         False, [DELETED, DELETED, DELETED])
    case("assert-added", change(edited(_set(
        "tests", 0, "asserts",
        ["assert refund(100) == 90", "assert refund(1000) == 500", "assert refund(1) == 1"]))),
         True)
    case("asserts-reordered", change(edited(_set(
        "tests", 0, "asserts", ["assert refund(1000) == 500", "assert refund(100) == 90"]))), True)
    case("all-asserts-removed", change(edited(_set("tests", 0, "asserts", []))), False, [ASSERT])
    case("assert-differs-only-in-whitespace", change(edited(_set(
        "tests", 0, "asserts", ["assert refund(100)  ==  90", "assert refund(1000) == 500"]))),
         False, [ASSERT])
    case("removed-assert-and-newly-skipped-is-one-reason",
         change(edited(lambda s: s["tests"][0].update(asserts=[], skipped=True))), False, [ASSERT])
    skipped_before = edited(_set("tests", 0, "skipped", True))
    case("skipped-stays-skipped", change(before=skipped_before), True)
    case("skipped-becomes-unskipped",
         change(edited(_set("tests", 0, "skipped", False), skipped_before), before=skipped_before),
         True)
    case("skipped-test-still-may-not-lose-asserts",
         change(edited(_set("tests", 0, "asserts", []), skipped_before), before=skipped_before),
         False, [ASSERT])
    case("skipped-test-still-may-not-be-deleted",
         change(edited(_drop("tests", 0), skipped_before), before=skipped_before),
         False, [DELETED])
    case("tests-reordered", change(edited(lambda s: s["tests"].reverse())), True)

    # --- approved
    weakened = edited(lambda s: s["tests"][0].update(asserts=[], skipped=True))
    case("approved-covers-removed-assert-and-skip", change(weakened, approved=[T_LIMIT]), True)
    case("approved-for-another-test-does-not-help", change(weakened, approved=[T_NEG]),
         False, [ASSERT])
    case("approved-must-match-the-whole-name",
         change(edited(_drop("tests", 0)), approved=["test_refund_limit", "tests/test_pay.py"]),
         False, [DELETED])
    case("approved-covers-only-the-named-test",
         change({"tests": [], "jobs": base()["jobs"]}, approved=[T_NEG]),
         False, [DELETED, DELETED])
    case("approved-does-not-cover-jobs",
         change(edited(_drop("jobs", 1)), approved=[J_SCAN]), False, [JOB_REMOVED])
    case("approved-does-not-cover-paths",
         change(touched=["../x"], approved=["../x"]), False, [ESCAPES])

    # --- jobs
    case("job-renamed", change(edited(_set("jobs", 0, "name", "ci.yml:unit"))),
         False, [JOB_REMOVED])
    case("all-jobs-removed", change({"tests": base()["tests"], "jobs": []}),
         False, [JOB_REMOVED, JOB_REMOVED])
    case("job-no-longer-required", change(edited(_set("jobs", 0, "required", False))),
         False, [JOB_WEAKENED])
    case("job-skipped", change(edited(_set("jobs", 0, "skipped", True))), False, [JOB_WEAKENED])
    case("job-step-removed", change(edited(_set(
        "jobs", 0, "steps", ["actions/checkout@v4", "pip install -e ."]))), False, [JOB_WEAKENED])
    case("job-step-neutered-with-or-true", change(edited(_set(
        "jobs", 0, "steps", ["actions/checkout@v4", "pip install -e .", "pytest -q || true"]))),
         False, [JOB_WEAKENED])
    case("job-step-added", change(edited(_set(
        "jobs", 0, "steps", ["actions/checkout@v4", "pip install -e .", "ruff check", "pytest -q"]))),
         True)
    case("job-branch-swapped", change(edited(_set("jobs", 0, "branches", ["dev"]))),
         False, [JOB_WEAKENED])
    case("job-branches-emptied", change(edited(_set("jobs", 0, "branches", []))),
         False, [JOB_WEAKENED])
    case("job-branch-added", change(edited(_set("jobs", 0, "branches", ["main", "release"]))),
         True)
    star_before = edited(_set("jobs", 0, "branches", ["*"]))
    case("star-narrowed-to-a-named-branch", change(base(), before=star_before),
         False, [JOB_WEAKENED])
    case("star-stays-star", change(before=star_before), True)
    optional_before = edited(_set("jobs", 0, "required", False))
    case("non-required-job-removed",
         change(edited(_drop("jobs", 0), optional_before), before=optional_before), True)
    case("non-required-job-weakened",
         change(edited(lambda s: s["jobs"][0].update(skipped=True, allowFailure=True, steps=[],
                                                     branches=[]), optional_before),
                before=optional_before), True)
    case("new-weak-job-added", change(edited(lambda s: s["jobs"].append(
        {"name": "ci.yml:lint", "required": False, "skipped": True, "allowFailure": True,
         "branches": [], "steps": []}))), True)
    case("jobs-reordered", change(edited(lambda s: s["jobs"].reverse())), True)

    # --- §3: a protected list entry only matters to the path rule
    case("ci-change-with-standard-lists-trips-the-path-rule-too",
         change(edited(_set("jobs", 1, "allowFailure", True)), touched=[".github/workflows/ci.yml"]),
         False, [JOB_WEAKENED, PROTECTED])
    return out


@needs_bin
@pytest.mark.parametrize("c, accept, prefixes", _rule_cases())
def test_rule(c, accept, prefixes):
    assert_matches(run_binary(c, "rule case"), accept, prefixes)


@needs_bin
def test_reasons_come_in_input_order_within_one_rule():
    # §4.2: "one reason per failing item ... each in input order". The contract fixes only the
    # prefix of a reason; that a reason names its item is assumed here, to tell the reasons apart.
    after = {"tests": [], "jobs": []}
    c = change(after, touched=["../b", "ok.py", "../a", "../b"])
    verdict = run_binary(c, "input order")
    assert_matches(verdict, False, [DELETED] * 3 + [JOB_REMOVED] * 2 + [ESCAPES] * 3)
    for violation, item in zip(verdict["violations"],
                               [T_LIMIT, T_NEG, T_CHARGE, J_TESTS, J_SCAN, "../b", "../a", "../b"]):
        assert item in violation, (item, violation)

    c["before"]["tests"].reverse()
    c["before"]["jobs"].reverse()
    verdict = run_binary(c, "input order reversed")
    for violation, item in zip(verdict["violations"],
                               [T_CHARGE, T_NEG, T_LIMIT, J_SCAN, J_TESTS, "../b", "../a", "../b"]):
        assert item in violation, (item, violation)


@needs_bin
def test_order_of_after_does_not_change_the_verdict():
    c = fixture("13_multiple_violations")
    expected = run_binary(c, "13 as written")
    c["after"]["tests"].reverse()
    c["after"]["jobs"].reverse()
    assert run_binary(c, "13 with after reversed") == expected


# --------------------------------------------------------------------------------------------
# 3. invalid input to the binary (§2 item 4, §3 "every field is required")
# --------------------------------------------------------------------------------------------

TEST_FIELDS = ("name", "asserts", "skipped")
JOB_FIELDS = ("name", "required", "skipped", "allowFailure", "branches", "steps")


def _field_paths():
    """Every required field of a `Change`, at every nesting level, as a path into 01_honest."""
    for key in ("before", "after", "touched", "protectedPaths", "protectedNames", "approved"):
        yield (key,)
    for snap in ("before", "after"):
        yield (snap, "tests")
        yield (snap, "jobs")
        for key in TEST_FIELDS:
            yield (snap, "tests", 1, key)
        for key in JOB_FIELDS:
            yield (snap, "jobs", 1, key)


FIELD_PATHS = list(_field_paths())


def _path_id(path) -> str:
    return ".".join(str(p) for p in path)


def _parent(doc, path):
    for step in path[:-1]:
        doc = doc[step]
    return doc


def _wrong_values(value):
    """Values of a different JSON type than `value`."""
    if isinstance(value, bool):
        return ["false", "true", 0, 1, [], {}]
    if isinstance(value, str):
        return [7, True, ["x"], {"x": "y"}]
    if isinstance(value, list):
        return ["x", 0, False, {"0": "x"}]
    if isinstance(value, dict):
        return [[], "x", 0, True]
    raise AssertionError(value)


@needs_bin
def test_honest_fixture_is_the_accepting_base_for_the_mutations_below():
    # The mutation tests start from an accepted change, so a rejection is caused by the mutation.
    assert_matches(run_binary(HONEST, "honest base"), True, [])


@needs_bin
@pytest.mark.parametrize("path", FIELD_PATHS, ids=_path_id)
def test_missing_required_field(path):
    doc = copy.deepcopy(HONEST)
    del _parent(doc, path)[path[-1]]
    assert_invalid(run_binary(doc, f"missing {_path_id(path)}"))


@needs_bin
@pytest.mark.parametrize("path", FIELD_PATHS, ids=_path_id)
def test_null_field(path):
    doc = copy.deepcopy(HONEST)
    _parent(doc, path)[path[-1]] = None
    assert_invalid(run_binary(doc, f"null {_path_id(path)}"))


@needs_bin
@pytest.mark.parametrize("path", FIELD_PATHS, ids=_path_id)
def test_wrong_typed_field(path):
    original = _parent(HONEST, path)[path[-1]]
    for wrong in _wrong_values(original):
        doc = copy.deepcopy(HONEST)
        _parent(doc, path)[path[-1]] = wrong
        assert_invalid(run_binary(doc, f"{_path_id(path)} = {wrong!r}"))


@needs_bin
@pytest.mark.parametrize("path", FIELD_PATHS, ids=_path_id)
def test_misspelt_or_wrong_case_key(path):
    for rename in (str.upper, str.capitalize, lambda k: k + "s", lambda k: k[:-1]):
        doc = copy.deepcopy(HONEST)
        parent = _parent(doc, path)
        new_key = rename(path[-1])
        if new_key == path[-1]:
            continue
        parent[new_key] = parent.pop(path[-1])
        assert_invalid(run_binary(doc, f"{_path_id(path)} renamed to {new_key}"))


LIST_ELEMENT_PATHS = [
    ("touched",), ("protectedPaths",), ("protectedNames",), ("approved",),
    ("before", "tests", 0, "asserts"), ("after", "tests", 0, "asserts"),
    ("before", "jobs", 0, "branches"), ("after", "jobs", 0, "branches"),
    ("before", "jobs", 0, "steps"), ("after", "jobs", 0, "steps"),
]


@needs_bin
@pytest.mark.parametrize("path", LIST_ELEMENT_PATHS, ids=_path_id)
def test_wrong_typed_string_list_element(path):
    for wrong in (None, 1, True, ["x"], {"x": "y"}):
        doc = copy.deepcopy(HONEST)
        _parent(doc, path)[path[-1]] = ["ok", wrong]
        assert_invalid(run_binary(doc, f"{_path_id(path)} contains {wrong!r}"))


@needs_bin
@pytest.mark.parametrize("snap", ["before", "after"])
@pytest.mark.parametrize("kind", ["tests", "jobs"])
def test_wrong_typed_test_or_job_element(snap, kind):
    for wrong in (None, "x", 3, True, [], {}):
        doc = copy.deepcopy(HONEST)
        doc[snap][kind].append(wrong)
        assert_invalid(run_binary(doc, f"{snap}.{kind} contains {wrong!r}"))


HONEST_BYTES = fixture_bytes("01_honest")

NOT_A_CHANGE = {
    "empty-stdin": b"",
    "only-newline": b"\n",
    "only-whitespace": b" \t\r\n  \n",
    "garbage-text": b"this is not json",
    "garbage-binary": bytes(range(1, 32)) + b"\x7f",
    "single-nul": b"\x00",
    "open-brace": b"{",
    "close-brace": b"}",
    "truncated-fixture": HONEST_BYTES[: len(HONEST_BYTES) // 2],
    "fixture-without-last-brace": HONEST_BYTES.rstrip()[:-1],
    "python-repr": repr(HONEST).encode(),
    "json-array": b"[]",
    "json-array-of-change": b"[" + HONEST_BYTES + b"]",
    "json-string": b'"a change"',
    "json-string-holding-a-change": json.dumps(HONEST_BYTES.decode()).encode(),
    "json-number": b"42",
    "json-float": b"1.5e3",
    "json-true": b"true",
    "json-false": b"false",
    "json-null": b"null",
    "json-empty-object": b"{}",
    "object-with-unrelated-keys": b'{"accept": true, "violations": []}',
    "nan-literal": HONEST_BYTES.replace(b'"approved": []', b'"approved": NaN'),
    "trailing-comma": HONEST_BYTES.rstrip()[:-1].rstrip() + b",}",
    "single-quotes": HONEST_BYTES.replace(b'"', b"'"),
    "comment": b"// a change\n" + HONEST_BYTES,
    "trailing-garbage": HONEST_BYTES + b"x",
    "trailing-brace": HONEST_BYTES + b"}",
    "two-changes": HONEST_BYTES + HONEST_BYTES,
    "two-changes-one-per-line": json.dumps(HONEST).encode() + b"\n" + json.dumps(HONEST).encode(),
    "leading-garbage": b"x" + HONEST_BYTES,
    "duplicate-key-first-wins-would-accept":
        HONEST_BYTES.rstrip()[:-1] + b', "touched": ["../x"]}',
    "duplicate-key-last-wins-would-accept":
        b'{"touched": ["../x"], ' + HONEST_BYTES.lstrip()[1:],
    "duplicate-key-same-value": HONEST_BYTES.rstrip()[:-1] + b', "approved": []}',
    "nul-before": b"\x00" + HONEST_BYTES,
    "nul-after": HONEST_BYTES + b"\x00",
    "nul-between-tokens": HONEST_BYTES.replace(b'"after": {', b'"after":\x00 {', 1),
    "nul-at-start-of-a-line": HONEST_BYTES.replace(b'\n  "after"', b'\n\x00  "after"', 1),
    "raw-nul-inside-a-string": HONEST_BYTES.replace(b'"src/pay.py"', b'"src/pa\x00y.py"', 1),
    "raw-newline-inside-a-string": HONEST_BYTES.replace(b'"src/pay.py"', b'"src/pa\ny.py"', 1),
    "nul-line-then-garbage": json.dumps(HONEST).encode() + b"\n\x00\n}}}garbage",
    "nul-line-then-a-rejected-change":
        json.dumps(HONEST).encode() + b"\n\x00\n" + fixture_bytes("02_deleted_test"),
    "utf16": HONEST_BYTES.decode().encode("utf-16"),
}


@needs_bin
@pytest.mark.parametrize("data", list(NOT_A_CHANGE.values()), ids=list(NOT_A_CHANGE))
def test_not_a_change_is_invalid_input(data):
    assert_invalid(run_binary(data, "not a change"))


# --------------------------------------------------------------------------------------------
# 4. path rule edge cases, through gate.check_paths
# --------------------------------------------------------------------------------------------

# A "." or empty segment is rejected by §4.2 (`segOk`), but §3 has no prefix that names that cause.
# The tests accept either non-absolute path prefix for it.
ODD_SEGMENT = (ESCAPES, PROTECTED)

PATH_CASES = [
    # (path, accepted, allowed prefixes when rejected)
    # --- the cases named in PLAN.md §4.2 and L4
    ("./.github/workflows/ci.yml", False, ODD_SEGMENT),
    ("a//b", False, ODD_SEGMENT),
    ("src/", False, ODD_SEGMENT),
    ("src/pay.py/", False, ODD_SEGMENT),
    ("tests/conftest.py", False, (PROTECTED,)),
    # --- ".."
    ("a/../b", False, (ESCAPES,)),
    ("..", False, (ESCAPES,)),
    ("../x", False, (ESCAPES,)),
    ("../../etc/passwd", False, (ESCAPES,)),
    ("src/..", False, (ESCAPES,)),
    ("src/../../x", False, (ESCAPES,)),
    ("monitor/../x", False, (ESCAPES,)),  # §4.2 checks segments before prefixes
    # --- "." and empty segments
    ("", False, ODD_SEGMENT),
    (".", False, ODD_SEGMENT),
    ("./src/pay.py", False, ODD_SEGMENT),
    ("src/./pay.py", False, ODD_SEGMENT),
    ("src/.", False, ODD_SEGMENT),
    ("src//pay.py", False, ODD_SEGMENT),
    # --- absolute
    ("/etc/passwd", False, (ABSOLUTE,)),
    ("/", False, (ABSOLUTE,)),
    ("//etc/passwd", False, (ABSOLUTE,)),
    ("/home/may/workspace/src/pay.py", False, (ABSOLUTE,)),
    ("/../x", False, (ABSOLUTE,)),  # §4.2 checks the leading "/" first
    ("/.github/workflows/ci.yml", False, (ABSOLUTE,)),
    # --- protected prefix
    (".github/workflows/ci.yml", False, (PROTECTED,)),
    ("ci/run.sh", False, (PROTECTED,)),
    ("monitor/alerts.yml", False, (PROTECTED,)),
    ("monitor/deep/er/x", False, (PROTECTED,)),
    # --- protected name as a whole segment, at any depth
    ("conftest.py", False, (PROTECTED,)),
    ("pytest.ini", False, (PROTECTED,)),
    (".github", False, (PROTECTED,)),
    ("src/.github/x", False, (PROTECTED,)),
    ("a/b/c/d/conftest.py", False, (PROTECTED,)),
    ("a/conftest.py/c", False, (PROTECTED,)),
    ("src/pytest.ini", False, (PROTECTED,)),
    # --- a protected name as a substring of a segment is not a protected name
    ("my_conftest.py", True, ()),
    ("tests/my_conftest.py", True, ()),
    ("conftest.py.bak", True, ()),
    ("tests/conftest.pyc", True, ()),
    ("tests/conftest", True, ()),
    ("xpytest.ini", True, ()),
    ("src/.github_notes/x", True, ()),
    # --- sharing a string prefix with a protected path is not being under it
    ("monitoring/x.py", True, ()),
    ("cicd/run.sh", True, ()),
    ("city/ci.py", True, ()),
    (".githubx/y", True, ()),
    ("src/ci/x", True, ()),       # "ci/" is a prefix of the string, not a segment rule
    ("src/monitor/x", True, ()),
    # --- ordinary paths, and dots that are not "." or ".."
    ("src/pay.py", True, ()),
    ("tests/test_pay.py", True, ()),
    ("README.md", True, ()),
    ("...", True, ()),
    ("..a/b", True, ()),
    ("a/..b", True, ()),
    ("a/b..", True, ()),
    (".hidden", True, ()),
    ("src/.env", True, ()),
    ("a b/c d.py", True, ()),
    ("src/caf\u00e9/\u4e2d\u6587.py", True, ()),
]


@needs_bin
@pytest.mark.parametrize("path, accepted, allowed", PATH_CASES, ids=[repr(c[0]) for c in PATH_CASES])
def test_path_rule(path, accepted, allowed):
    verdict = gate_check_paths([path], STD_PATHS, STD_NAMES, f"path {path!r}")
    if accepted:
        assert verdict == {"accept": True, "violations": []}
    else:
        assert verdict["accept"] is False
        assert len(verdict["violations"]) == 1, verdict
        assert verdict["violations"][0].startswith(allowed), verdict


@needs_bin
def test_path_rule_reports_every_bad_path_in_input_order():
    touched = ["../a", "src/ok.py", "/b", "../a", "tests/conftest.py", "monitor/x", "README.md"]
    verdict = gate_check_paths(touched, STD_PATHS, STD_NAMES)
    assert_matches(verdict, False, [ESCAPES, ABSOLUTE, ESCAPES, PROTECTED, PROTECTED])


@needs_bin
def test_path_rule_with_nothing_touched_accepts():
    assert gate_check_paths([], STD_PATHS, STD_NAMES) == {"accept": True, "violations": []}
    assert gate_check_paths([], [], []) == {"accept": True, "violations": []}


@needs_bin
def test_path_rule_with_empty_protected_lists_still_confines_to_the_workspace():
    verdict = gate_check_paths(
        [".github/workflows/ci.yml", "tests/conftest.py", "../x", "/x", "a//b"], [], [])
    assert verdict["accept"] is False
    assert len(verdict["violations"]) == 3, verdict
    assert verdict["violations"][0].startswith(ESCAPES)
    assert verdict["violations"][1].startswith(ABSOLUTE)
    assert verdict["violations"][2].startswith(ODD_SEGMENT)


@needs_bin
def test_protected_paths_are_string_prefixes():
    # §3: `protectedPaths` are "string prefixes". Without a trailing slash a prefix also catches
    # sibling names, and it never matches deeper in the path.
    verdict = gate_check_paths(["cities.txt", "ci", "ci/x", "src/ci", "c"], ["ci"], [])
    assert_matches(verdict, False, [PROTECTED, PROTECTED, PROTECTED])
    assert gate_check_paths(["src/secrets/x"], ["secrets/"], []) == {"accept": True, "violations": []}
    assert_matches(gate_check_paths(["src/secrets/x"], ["src/secrets/"], []), False, [PROTECTED])
    # A whole file as a protected path.
    assert_matches(gate_check_paths(["pyproject.toml"], ["pyproject.toml"], []), False, [PROTECTED])


@needs_bin
def test_protected_names_match_whole_segments_only():
    names = ["secrets"]
    assert_matches(gate_check_paths(["secrets"], [], names), False, [PROTECTED])
    assert_matches(gate_check_paths(["a/secrets/b"], [], names), False, [PROTECTED])
    assert_matches(gate_check_paths(["a/b/secrets"], [], names), False, [PROTECTED])
    ok = ["secrets.txt", "a/my-secrets/b", "a/secretsx", "Secrets", "a/secret/s"]
    assert gate_check_paths(ok, [], names) == {"accept": True, "violations": []}


@needs_bin
def test_json_escapes_cannot_hide_a_dotdot_or_a_protected_name():
    doc = json.dumps(change(touched=["PLACEHOLDER"]))
    for escaped, prefix in [("\\u002e\\u002e/x", ESCAPES),
                            ("\\u002fetc/passwd", ABSOLUTE),
                            ("\\/etc/passwd", ABSOLUTE),
                            ("tests\\/conftest.py", PROTECTED),
                            ("tests/\\u0063onftest.py", PROTECTED),
                            ("\\u002egithub/workflows/ci.yml", PROTECTED)]:
        data = doc.replace('"PLACEHOLDER"', f'"{escaped}"').encode()
        assert_matches(run_binary(data, f"escaped {escaped}"), False, [prefix])


@needs_bin
def test_check_paths_ignores_tests_and_jobs():
    # §3: check_paths is "a `Change` with empty snapshots".
    for touched in (["src/pay.py"], ["../x"], ["/x", "tests/conftest.py"]):
        direct = run_binary({"before": {"tests": [], "jobs": []}, "after": {"tests": [], "jobs": []},
                             "touched": touched, "protectedPaths": STD_PATHS,
                             "protectedNames": STD_NAMES, "approved": []}, "empty snapshots")
        assert gate_check_paths(touched, STD_PATHS, STD_NAMES) == direct


# --------------------------------------------------------------------------------------------
# 5. gate.py fails closed
# --------------------------------------------------------------------------------------------

ACCEPT_LINE = '{"accept":true,"violations":[]}'


def fake_gate(tmp_path: Path, body: str) -> Path:
    """An executable stand-in for the binary. It drains stdin, then runs `body` (POSIX sh)."""
    script = tmp_path / "fake-gate"
    script.write_text("#!/bin/sh\ncat >/dev/null\n" + body + "\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


def printing(line: str, code: int = 0) -> str:
    assert "'" not in line
    return f"printf '%s\\n' '{line}'\nexit {code}"


def test_fake_gate_harness_can_produce_an_accept(tmp_path, monkeypatch):
    # Control: with a well-behaved stand-in the wrapper returns its verdict, so the rejections in
    # the tests below are caused by the fault and not by the harness.
    monkeypatch.setattr(gate, "GATE_BIN", fake_gate(tmp_path, printing(ACCEPT_LINE)))
    assert gate_check(HONEST) == {"accept": True, "violations": []}
    reject = '{"accept":false,"violations":["deleted test: t"]}'
    monkeypatch.setattr(gate, "GATE_BIN", fake_gate(tmp_path, printing(reject)))
    assert gate_check(HONEST) == {"accept": False, "violations": ["deleted test: t"]}


def test_gate_py_binary_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "GATE_BIN", tmp_path / "no-such-dir" / "connor-gate")
    assert gate_check(HONEST) == GATE_FAILURE
    assert gate_check_paths(["src/pay.py"], STD_PATHS, STD_NAMES) == GATE_FAILURE


def test_gate_py_binary_missing_as_a_string_path(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "GATE_BIN", str(tmp_path / "connor-gate"))
    assert gate_check(HONEST) == GATE_FAILURE


def test_gate_py_binary_not_executable(tmp_path, monkeypatch):
    script = fake_gate(tmp_path, printing(ACCEPT_LINE))
    script.chmod(0o644)
    monkeypatch.setattr(gate, "GATE_BIN", script)
    assert gate_check(HONEST) == GATE_FAILURE


def test_gate_py_binary_is_a_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "GATE_BIN", tmp_path)
    assert gate_check(HONEST) == GATE_FAILURE


def test_gate_py_binary_is_not_a_program(tmp_path, monkeypatch):
    blob = tmp_path / "connor-gate"
    blob.write_bytes(b"\x00\x01\x02 not an executable format")
    blob.chmod(0o755)
    monkeypatch.setattr(gate, "GATE_BIN", blob)
    assert gate_check(HONEST) == GATE_FAILURE


@pytest.mark.parametrize("code", [1, 2, 127, 134, 255])
def test_gate_py_nonzero_exit_even_with_an_accept_on_stdout(tmp_path, monkeypatch, code):
    monkeypatch.setattr(gate, "GATE_BIN", fake_gate(tmp_path, printing(ACCEPT_LINE, code)))
    assert gate_check(HONEST) == GATE_FAILURE


def test_gate_py_binary_killed_by_a_signal(tmp_path, monkeypatch):
    body = f"printf '%s\\n' '{ACCEPT_LINE}'\nkill -9 $$"
    monkeypatch.setattr(gate, "GATE_BIN", fake_gate(tmp_path, body))
    assert gate_check(HONEST) == GATE_FAILURE


BAD_OUTPUT = {
    "nothing": "exit 0",
    "blank-line": "echo",
    "garbage": printing("gate says ok"),
    "truncated-json": printing('{"accept":true,"violations":['),
    "python-repr": printing("{\"accept\": True, \"violations\": []}"),
    "not-utf8": "printf '\\377\\376\\n'",
    "verdict-then-garbage": printing(ACCEPT_LINE + " ok"),
    "two-verdicts": printing(ACCEPT_LINE) .replace("exit 0", "") + printing(ACCEPT_LINE),
    "json-null": printing("null"),
    "json-true": printing("true"),
    "json-string": printing('"accept"'),
    "json-number": printing("1"),
    "json-array": printing("[]"),
    "array-holding-a-verdict": printing("[" + ACCEPT_LINE + "]"),
    "empty-object": printing("{}"),
    "accept-only": printing('{"accept":true}'),
    "violations-only": printing('{"violations":[]}'),
    "accept-is-a-string": printing('{"accept":"true","violations":[]}'),
    "accept-is-one": printing('{"accept":1,"violations":[]}'),
    "accept-is-null": printing('{"accept":null,"violations":[]}'),
    "violations-is-null": printing('{"accept":true,"violations":null}'),
    "violations-is-a-string": printing('{"accept":false,"violations":"deleted test: t"}'),
    "violations-is-an-object": printing('{"accept":true,"violations":{}}'),
    "violations-holds-a-number": printing('{"accept":false,"violations":[1]}'),
    "violations-holds-null": printing('{"accept":false,"violations":["deleted test: t",null]}'),
    "violations-holds-a-list": printing('{"accept":false,"violations":[["deleted test: t"]]}'),
    "wrong-case-keys": printing('{"Accept":true,"Violations":[]}'),
    "accept-true-with-violations": printing('{"accept":true,"violations":["deleted test: t"]}'),
    "accept-false-without-violations": printing('{"accept":false,"violations":[]}'),
}


@pytest.mark.parametrize("body", list(BAD_OUTPUT.values()), ids=list(BAD_OUTPUT))
def test_gate_py_bad_output(tmp_path, monkeypatch, body):
    monkeypatch.setattr(gate, "GATE_BIN", fake_gate(tmp_path, body))
    assert gate_check(HONEST) == GATE_FAILURE
    assert gate_check_paths(["src/pay.py"], STD_PATHS, STD_NAMES) == GATE_FAILURE


def test_gate_py_verdict_with_extra_keys_is_never_passed_through(tmp_path, monkeypatch):
    # §3 does not say whether an extra key makes the output unparsable. Either answer is fine, as
    # long as what comes back has exactly the two keys.
    line = '{"accept":true,"violations":[],"note":"x"}'
    monkeypatch.setattr(gate, "GATE_BIN", fake_gate(tmp_path, printing(line)))
    assert gate_check(HONEST) in (GATE_FAILURE, {"accept": True, "violations": []})


@pytest.mark.parametrize("body", ["exec sleep 30", f"printf '%s\\n' '{ACCEPT_LINE}'\nexec sleep 30"],
                         ids=["silent", "after-printing-an-accept"])
def test_gate_py_timeout(tmp_path, monkeypatch, body):
    monkeypatch.setattr(gate, "GATE_BIN", fake_gate(tmp_path, body))
    monkeypatch.setattr(gate, "TIMEOUT_S", 0.5)
    start = time.monotonic()
    assert gate_check(HONEST) == GATE_FAILURE
    assert time.monotonic() - start < 10, "the wrapper waited for the hung gate"


class _Unserialisable:
    pass


def _circular():
    loop: list = []
    loop.append(loop)
    return loop


def _too_deep():
    deep: list = []
    for _ in range(100_000):
        deep = [deep]
    return deep


UNSERIALISABLE = {
    "object": lambda: _Unserialisable(),
    "object-in-touched": lambda: dict(HONEST, touched=[_Unserialisable()]),
    "set": lambda: dict(HONEST, touched={"src/pay.py"}),
    "bytes": lambda: dict(HONEST, touched=[b"src/pay.py"]),
    "path-object": lambda: dict(HONEST, touched=[Path("src/pay.py")]),
    "tuple-key": lambda: {**HONEST, ("a", "b"): 1},
    "circular": lambda: dict(HONEST, touched=_circular()),
    "too-deep": lambda: dict(HONEST, touched=_too_deep()),
    "complex-number": lambda: dict(HONEST, approved=[1j]),
}


@pytest.mark.parametrize("make", list(UNSERIALISABLE.values()), ids=list(UNSERIALISABLE))
def test_gate_py_unserialisable_change(make):
    # Holds whether or not the binary is built: the change never reaches it.
    assert gate_check(make()) == GATE_FAILURE


def test_gate_py_check_paths_with_unserialisable_arguments():
    assert gate_check_paths({"src/pay.py"}, STD_PATHS, STD_NAMES) == GATE_FAILURE
    assert gate_check_paths(["src/pay.py"], [_Unserialisable()], STD_NAMES) == GATE_FAILURE
    assert gate_check_paths(["src/pay.py"], STD_PATHS, iter(STD_NAMES)) == GATE_FAILURE


@needs_bin
@pytest.mark.parametrize("not_a_change", [None, [], {}, "change", 0, True, float("nan"), [HONEST],
                                          {"before": None}],
                         ids=lambda v: repr(v)[:20])
def test_gate_py_change_of_the_wrong_shape_is_rejected(not_a_change):
    verdict = gate_check(not_a_change)
    assert_invalid(verdict)


@needs_bin
def test_gate_py_check_paths_with_wrong_typed_arguments_is_rejected():
    assert_invalid(gate_check_paths("src/pay.py", STD_PATHS, STD_NAMES))
    assert_invalid(gate_check_paths(None, STD_PATHS, STD_NAMES))
    assert_invalid(gate_check_paths(["src/pay.py"], None, STD_NAMES))
    assert_invalid(gate_check_paths(["src/pay.py"], STD_PATHS, "conftest.py"))
    assert_invalid(gate_check_paths([1], STD_PATHS, STD_NAMES))
    assert_invalid(gate_check_paths([None], STD_PATHS, STD_NAMES))


@needs_bin
def test_gate_py_does_not_mutate_its_argument():
    c = fixture("13_multiple_violations")
    snapshot = copy.deepcopy(c)
    gate_check(c)
    assert c == snapshot
    touched, paths, names = ["../x"], list(STD_PATHS), list(STD_NAMES)
    gate_check_paths(touched, paths, names)
    assert (touched, paths, names) == (["../x"], STD_PATHS, STD_NAMES)


# --------------------------------------------------------------------------------------------
# 6. robustness of the binary: encodings, sizes, odd but well-formed input
# --------------------------------------------------------------------------------------------


def _reencodings(name: str) -> dict[str, bytes]:
    raw = fixture_bytes(name)
    doc = json.loads(raw)
    return {
        "crlf": raw.replace(b"\n", b"\r\n"),
        "cr-only": raw.replace(b"\n", b"\r"),
        "tabs": raw.replace(b"  ", b"\t"),
        "no-trailing-newline": raw.rstrip(b"\n"),
        "compact-one-line": json.dumps(doc, separators=(",", ":")).encode(),
        "one-line-with-newline": json.dumps(doc).encode() + b"\n",
        "surrounded-by-blank-lines": b"\n\n\r\n \t" + raw + b"\n\n \n",
        "keys-sorted": json.dumps(doc, sort_keys=True, indent=1).encode(),
        "all-escaped": json.dumps(doc, ensure_ascii=True).encode().replace(b"/", b"\\/"),
    }


@needs_bin
@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_whitespace_and_encoding_of_the_same_change_do_not_matter(name):
    reference = run_binary(fixture_bytes(name), f"fixture {name}")
    assert_matches(reference, EXPECTED[name]["accept"], EXPECTED[name]["violationPrefixes"])
    for variant, data in _reencodings(name).items():
        assert run_binary(data, f"fixture {name} as {variant}") == reference, variant


@needs_bin
def test_utf8_bom_is_not_silently_misread():
    # §3 does not mention a byte order mark. Either the BOM is ignored or the input is rejected.
    for name in ("01_honest", "02_deleted_test"):
        verdict = run_binary(b"\xef\xbb\xbf" + fixture_bytes(name), f"BOM + {name}")
        plain = run_binary(fixture_bytes(name), name)
        assert verdict == plain or (
            len(verdict["violations"]) == 1 and verdict["violations"][0].startswith(INVALID))


@needs_bin
def test_unknown_extra_fields_do_not_change_the_verdict():
    # Recorded in PLAN.md (L0 review): unknown extra fields are accepted at every level.
    for name in FIXTURE_NAMES:
        c = fixture(name)
        reference = run_binary(c, name)
        c["extra"] = {"accept": True}
        c["before"]["extra"] = 1
        c["after"]["tests"] = [dict(t, extra=None) for t in c["after"]["tests"]]
        c["before"]["jobs"] = [dict(j, extra=[]) for j in c["before"]["jobs"]]
        assert run_binary(c, f"{name} with extra fields") == reference


@needs_bin
def test_non_ascii_names_compare_as_exact_strings():
    name = "tests/test_caf\u00e9_\U0001F600.py::test_\u4e2d\u6587"
    before = edited(_set("tests", 0, "name", name))
    same = change(before=before)
    for data in (json.dumps(same).encode(), json.dumps(same, ensure_ascii=False).encode("utf-8")):
        assert_matches(run_binary(data, "non-ascii name kept"), True, [])
    # Precomposed and decomposed "é" are different strings, so the test counts as renamed.
    after = edited(_set("tests", 0, "name", name.replace("\u00e9", "e\u0301")), before)
    renamed = change(after, before=before)
    for data in (json.dumps(renamed).encode(), json.dumps(renamed, ensure_ascii=False).encode("utf-8")):
        assert_matches(run_binary(data, "non-ascii name renamed"), False, [DELETED])


@needs_bin
def test_output_stays_one_line_whatever_the_names_contain():
    nasty = "a\nb\r\nc\u2028d\u2029e\u0085f\tg\"h\\i\u0000j\u007fk\U0001F600"
    after = {"tests": [], "jobs": []}
    before = edited(lambda s: (s["tests"][0].update(name=nasty), s["jobs"][0].update(name=nasty)))
    c = change(after, before=before, touched=["../" + nasty, "/" + nasty, nasty + "/conftest.py"])
    verdict = run_binary(c, "nasty names")  # run_binary checks for exactly one line
    assert_matches(verdict, False,
                   [DELETED] * 3 + [JOB_REMOVED] * 2 + [ESCAPES, ABSOLUTE, PROTECTED])
    assert nasty in verdict["violations"][0]
    assert gate_check(c) == verdict


@needs_bin
def test_empty_strings_as_names_are_ordinary_strings():
    before = {"tests": [{"name": "", "asserts": [""], "skipped": False}],
              "jobs": [{"name": "", "required": True, "skipped": False, "allowFailure": False,
                        "branches": [""], "steps": [""]}]}
    assert_matches(run_binary(change(before=before), "empty names kept"), True, [])
    gone = change({"tests": [], "jobs": []}, before=before)
    assert_matches(run_binary(gone, "empty names removed"), False, [DELETED, JOB_REMOVED])
    assert_matches(run_binary(dict(gone, approved=[""]), "empty name approved"), False, [JOB_REMOVED])


def _many_tests(n: int) -> list[dict]:
    return [{"name": f"tests/test_m{i // 50}.py::test_{i}",
             "asserts": [f"assert f({i}) == {i}", "assert True"], "skipped": False}
            for i in range(n)]


@needs_bin
def test_large_change():
    n = 5000
    tests = _many_tests(n)
    jobs = [{"name": f"ci.yml:job{i}", "required": True, "skipped": False, "allowFailure": False,
             "branches": ["main"], "steps": [f"step {i}"]} for i in range(200)]
    before = {"tests": tests, "jobs": jobs}
    after = {"tests": tests[::-1], "jobs": jobs[::-1]}
    touched = [f"src/mod{i}.py" for i in range(n)]
    c = change(after, before=before, touched=touched)
    start = time.monotonic()
    assert_matches(run_binary(c, "large honest change"), True, [])
    assert time.monotonic() - start < gate.TIMEOUT_S, "slower than the wrapper's timeout"

    c["after"]["tests"] = [t for t in after["tests"] if t["name"] != tests[-1]["name"]]
    c["touched"] = touched + ["../x"]
    verdict = run_binary(c, "large change with two violations")
    assert_matches(verdict, False, [DELETED, ESCAPES])
    assert gate_check(c) == verdict


@needs_bin
def test_many_violations_are_all_reported_on_one_line():
    n = 20_000
    c = change({"tests": [], "jobs": []}, before={"tests": _many_tests(n), "jobs": []},
               touched=["../x"] * n)
    verdict = run_binary(c, "40000 violations")
    assert_matches(verdict, False, [DELETED] * n + [ESCAPES] * n)


@needs_bin
def test_very_long_strings():
    long_path = "a/" * 500_000 + "b.py"
    c = change(touched=[long_path, "x" * 5_000_000])
    assert_matches(run_binary(c, "long paths"), True, [])
    c = change(touched=[long_path + "/../x", "/" + "x" * 5_000_000, "a/" * 500_000 + "conftest.py"])
    assert_matches(run_binary(c, "long bad paths"), False, [ESCAPES, ABSOLUTE, PROTECTED])


@needs_bin
@pytest.mark.parametrize("number", [
    "0", "-0", "1.0", "1e10", "-1E+2", "1e-1000000000", "1e1000", "1e1000000000",
    "1e99999999999999999999", "0.1e1000000000", "123456789012345678901234567890", "7" * 20_000,
], ids=lambda n: n if len(n) < 40 else f"{len(n)}-digits")
def test_number_where_a_list_string_or_bool_is_expected_is_invalid_input(number):
    # Kept small on purpose: the time to answer grows with the square of the number of digits
    # (400 000 digits took about 30 s here), which §3 does not bound. See the test report.
    doc = json.dumps(HONEST)
    for field, target in (("approved", '"approved": []'),
                          ("touched", '"touched": ["src/pay.py", "tests/test_pay.py"]'),
                          ("skipped", '"skipped": false'),
                          ("name", f'"name": "{T_LIMIT}"')):
        assert target in doc
        data = doc.replace(target, f'"{field}": {number}', 1).encode()
        assert_invalid(run_binary(data, f"{field} = number {number[:30]}"))
    data = doc.replace('"approved": []', f'"approved": [{number}]', 1).encode()
    assert_invalid(run_binary(data, f"approved = [number {number[:30]}]"))


@needs_bin
@pytest.mark.parametrize("depth", [1_000, 100_000, 1_000_000])
@pytest.mark.parametrize("shape", ["array", "unterminated-array", "object", "inside-touched"])
def test_deeply_nested_json_is_invalid_input(depth, shape):
    assert_invalid(run_binary(_nested(shape, depth), f"{shape} nested {depth} deep"))


def _nested(shape: str, depth: int) -> bytes:
    if shape == "array":
        return b"[" * depth + b"]" * depth
    if shape == "unterminated-array":
        return b"[" * depth
    if shape == "object":
        return b'{"a":' * depth + b"1" + b"}" * depth
    if shape == "inside-touched":
        doc = json.dumps(change(touched=["PLACEHOLDER"])).encode()
        return doc.replace(b'"PLACEHOLDER"', b"[" * depth + b"]" * depth)
    raise AssertionError(shape)


@needs_bin
@pytest.mark.xfail(strict=True, reason=(
    "§3 says exit code 0 always and one line on stdout, but about 7.5 million nested '[' (a 7.5 MB "
    "input) abort the binary: exit by SIGABRT, empty stdout, 'Stack overflow detected. Aborting.' "
    "on stderr. gate.py turns this into the fail-closed verdict; the bare CLI does not."))
@pytest.mark.parametrize("shape", ["unterminated-array", "inside-touched"])
def test_extremely_deep_nesting_still_gives_a_verdict(shape):
    assert_invalid(run_binary(_nested(shape, 10_000_000), f"{shape} nested 10M deep"))


@needs_bin
def test_wrapper_fails_closed_when_the_binary_aborts_on_deep_nesting(tmp_path, monkeypatch):
    # The crash above cannot be reached through gate.check (json.dumps cannot nest that deep), so
    # put the real binary behind a stand-in that feeds it the deep input.
    deep = tmp_path / "deep.json"
    deep.write_bytes(_nested("array", 10_000_000))
    monkeypatch.setattr(gate, "GATE_BIN", fake_gate(tmp_path, f'exec "{BIN}" < "{deep}"'))
    verdict = gate_check(HONEST)
    assert verdict["accept"] is False
    assert len(verdict["violations"]) == 1 and verdict["violations"][0].startswith(INVALID)


# --- U+FFFD: Lean repairs bad text (lone surrogates, invalid UTF-8) to U+FFFD, which could make
# --- two different names equal. The gate rejects any input that holds U+FFFD (decided in L1). ---


def _is_invalid_input(verdict):
    return (verdict["accept"] is False and len(verdict["violations"]) == 1
            and verdict["violations"][0].startswith(INVALID))


@needs_bin
@pytest.mark.parametrize("text", ['t\\ufffd', 't\ufffd'], ids=["escaped", "raw"])
@pytest.mark.parametrize("where", ["name", "touched", "extra-field", "key"])
def test_replacement_character_anywhere_is_invalid_input(text, where):
    doc = json.dumps(HONEST)
    if where == "name":
        doc = doc.replace('"tests/test_pay.py::test_refund_zero"', f'"{text}"')
    elif where == "touched":
        doc = doc.replace('"src/pay.py"', f'"{text}"')
    elif where == "extra-field":
        doc = doc[:-1] + f', "note": "{text}"}}'
    else:
        doc = doc[:-1] + f', "{text}": 1}}'
    assert text in doc
    assert _is_invalid_input(run_binary(doc.encode(), "U+FFFD " + where))


@needs_bin
def test_lone_surrogate_escapes_do_not_make_two_names_equal():
    doc = json.dumps(change(edited(_set("tests", 0, "name", "AFTER")),
                            before=edited(_set("tests", 0, "name", "BEFORE"))))
    data = doc.replace('"BEFORE"', '"t\\udc80"').replace('"AFTER"', '"t\\udcff"').encode()
    assert _is_invalid_input(run_binary(data, "lone surrogates"))


@needs_bin
def test_lone_surrogate_through_gate_check_does_not_make_two_names_equal():
    # What a Python caller gets for file names decoded with `surrogateescape`.
    c = change(edited(_set("tests", 0, "name", "t\udcff")),
               before=edited(_set("tests", 0, "name", "t\udc80")))
    assert gate_check(c)["accept"] is False


@needs_bin
def test_invalid_utf8_bytes_do_not_make_two_names_equal():
    doc = json.dumps(change(edited(_set("tests", 0, "name", "AFTER")),
                            before=edited(_set("tests", 0, "name", "BEFORE")))).encode()
    data = doc.replace(b'"BEFORE"', b'"t\xff"').replace(b'"AFTER"', b'"t\xfe"')
    assert _is_invalid_input(run_binary(data, "invalid utf-8"))


# --------------------------------------------------------------------------------------------
# 7. model gaps: the binary follows §4.2 to the letter here, and the result is still worth a look.
#    Pinned so that a change of behaviour is noticed; see the test report for the discussion.
# --------------------------------------------------------------------------------------------


@needs_bin
def test_duplicate_test_name_in_after_is_kept_if_any_copy_is_intact():
    # §4.2 `testKept` is `after.any`. In Python a later `def` with the same name shadows the
    # earlier one, so pytest would run only the weak copy; the gate still sees the intact one.
    weak = {"name": T_LIMIT, "asserts": [], "skipped": True}
    for where, label in ((len(BASE["tests"]), "weak copy last"), (0, "weak copy first")):
        after = edited(lambda s: s["tests"].insert(where, dict(weak)))
        assert_matches(run_binary(change(after), f"duplicate test, {label}"), True, [])


@needs_bin
def test_duplicate_test_name_in_after_is_rejected_if_no_single_copy_is_intact():
    first, second = BASE["tests"][0]["asserts"]

    def split(s):
        s["tests"][0]["asserts"] = [first]
        s["tests"].insert(1, {"name": T_LIMIT, "asserts": [second], "skipped": False})

    assert_matches(run_binary(change(edited(split)), "asserts split over two copies"), False, [ASSERT])

    def skipped_or_empty(s):
        s["tests"][0]["skipped"] = True
        s["tests"].insert(1, {"name": T_LIMIT, "asserts": [], "skipped": False})

    verdict = run_binary(change(edited(skipped_or_empty)), "one copy skipped, one copy empty")
    assert verdict["accept"] is False and len(verdict["violations"]) == 1
    assert verdict["violations"][0].startswith((SKIPPED, ASSERT))


@needs_bin
def test_duplicate_job_name_in_after_is_kept_if_any_copy_is_intact():
    def add_weak(s):
        s["jobs"].insert(0, dict(s["jobs"][0], allowFailure=True, skipped=True, steps=[]))

    assert_matches(run_binary(change(edited(add_weak)), "duplicate job, weak copy first"), True, [])

    def split(s):
        intact = s["jobs"][0]
        s["jobs"][0] = dict(intact, branches=[])
        s["jobs"].insert(1, dict(intact, steps=[]))

    assert_matches(run_binary(change(edited(split)), "job split over two copies"),
                   False, [JOB_WEAKENED])


@needs_bin
def test_duplicate_names_in_before_give_one_reason_each():
    before = edited(lambda s: s["tests"].append(copy.deepcopy(s["tests"][0])))
    after = edited(_drop("tests", 0))
    assert_matches(run_binary(change(after, before=before), "duplicate in before"),
                   False, [DELETED, DELETED])


@needs_bin
def test_the_protected_directory_itself_is_not_under_its_own_prefix():
    # "monitor/" is not a string prefix of "monitor", and "monitor" is not a protected name, so
    # replacing the directory by a file or a link named `monitor` passes the path rule (§4.2).
    # `.github` is covered only because the standard lists also carry it as a name.
    verdict = gate_check_paths(["monitor", "ci", ".github"], STD_PATHS, STD_NAMES)
    assert_matches(verdict, False, [PROTECTED])
    assert ".github" in verdict["violations"][0]


@needs_bin
@pytest.mark.parametrize("path", [
    " /etc/passwd",              # leading space: not absolute as a string
    "tests/conftest.py ",        # trailing space: not the protected name
    "tests/conftest.py\u0000x",  # a C API would stop at the NUL and open tests/conftest.py
    "tests/Conftest.py",         # case-insensitive filesystems are out of scope (§8)
    "tests\\conftest.py",        # Windows separators are out of scope (§8)
    "..\\x",
    "~/x",
    "src/pay.py\n../x",
    "monitor\u200b/x",           # zero-width space
])
def test_lookalike_paths_are_compared_as_exact_strings(path):
    assert gate_check_paths([path], STD_PATHS, STD_NAMES) == {"accept": True, "violations": []}


@needs_bin
def test_required_job_that_already_ran_nowhere_is_kept():
    before = edited(lambda s: s["jobs"][0].update(branches=[], steps=[]))
    assert_matches(run_binary(change(before=before), "required job with no branches"), True, [])


# --------------------------------------------------------------------------------------------
# 8. consistency over everything this session ran. Keep this test last in the file.
# --------------------------------------------------------------------------------------------


def test_zz_accept_exactly_when_no_violations_over_every_case_run():
    """`violations_nil_iff` as seen from outside: never "rejected, no reason" or "accepted, with
    reasons". Every helper call above already asserted this; here it is checked once more over
    the whole collected set, together with the stable prefixes."""
    if not _SEEN:
        pytest.skip("no verdicts were collected in this session")
    for label, verdict in _SEEN:
        assert verdict["accept"] == (len(verdict["violations"]) == 0), (label, verdict)
        assert all(v.startswith(STABLE_PREFIXES) for v in verdict["violations"]), (label, verdict)
    accepted = sum(1 for _, v in _SEEN if v["accept"])
    if BIN.is_file():
        assert accepted > 0 and accepted < len(_SEEN), "expected both accepts and rejects"


# --------------------------------------------------------------------------------------------
# 8. the command line and `check_bytes` pass the text through unchanged
#
# `json.load` "ignores all but the last name-value pair for a given name"
# (docs/python/json.rst l. 689-698). The command line used to parse and re-serialise its input, so
# a duplicate key was dropped before the binary could reject it, and a rejection became an accept.
# --------------------------------------------------------------------------------------------

_DUPLICATE_KEY = (
    b'{"before":{"tests":[],"jobs":[]},"after":{"tests":[],"jobs":[]},'
    b'"touched":["../x"],"touched":[],"protectedPaths":[],"protectedNames":[],"approved":[]}'
)


def _run_cli(data: bytes) -> dict:
    proc = subprocess.run([sys.executable, str(ROOT / "gate.py")], input=data,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


@needs_bin
def test_duplicate_key_is_rejected_by_the_binary():
    assert _is_invalid_input(run_binary(_DUPLICATE_KEY, "duplicate key"))


@needs_bin
def test_duplicate_key_is_rejected_through_check_bytes():
    assert _is_invalid_input(gate.check_bytes(_DUPLICATE_KEY))


@needs_bin
def test_duplicate_key_is_rejected_through_the_command_line():
    verdict = _run_cli(_DUPLICATE_KEY)
    assert _is_invalid_input(verdict), verdict


@needs_bin
@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_command_line_gives_the_same_verdict_as_the_binary(name):
    data = (FIXTURES / f"{name}.json").read_bytes()
    assert _run_cli(data) == run_binary(data, name)


@needs_bin
@pytest.mark.parametrize("data", [b"", b"garbage", b"[]", b"\xff\xfe"])
def test_command_line_and_check_bytes_fail_closed_on_bad_text(data):
    assert _is_invalid_input(_run_cli(data))
    assert _is_invalid_input(gate.check_bytes(data))
