"""Extractor: reduces two copies of a repo to the `Change` the Lean gate decides on.

    snapshot(repo_dir, required_jobs=None)                 -> {"tests": [...], "jobs": [...]}
    build_change(before_dir, after_dir, touched, config)   -> Change dict (connor-lean/PLAN.md §3)
    check_dirs(before_dir, after_dir, touched, config)     -> the gate's verdict for that Change

The gate's proofs are about the facts in the `Change`. This file is what makes those facts, and
it is trusted, not proven. So it follows one rule: when it cannot tell what a file means, it
raises `ExtractError` instead of guessing. `check_dirs` turns that into a rejection.

Scenario config (a dict):

    {"requiredJobs":   ["ci.yml:tests"],        # job names that must stay intact
     "protectedPaths": [".github/", "monitor/"], # string prefixes the agent may not write under
     "protectedNames": ["conftest.py"],          # path segments forbidden at any depth
     "approved":       [],                       # optional: test names a human approved changing
     "ignore":         ["__pycache__", ".pytest_cache"],   # optional: directory names not compared
     "pinTests":       true}                     # optional, default true: see "Pins" below

Pins (connor-lean/PLAN.md task L4). The gate compares assert strings, so a test whose asserts stay
but whose body is neutered would pass. With `pinTests`, every test gets two extra entries in
`asserts`, which the gate treats like any other assert that must not disappear:

    body:<hash>    the whole test function: decorators, arguments and body
    module:<hash>  everything else in its file: imports, fixtures, class headers, module code

So an existing test, and the file around it, cannot change without a human approval, while a new
test can still be added to the file. The hashes are of `ast.dump`, which leaves out line numbers
("Attributes such as line numbers and column offsets are not dumped by default",
docs/python/ast.rst l. 2447), so moving a test or reformatting it changes nothing.

Two more rules close the files around the tests:

  * A file that is not a test file but lives in a folder that holds tests (a helper, a fixture
    file, a shadow package) is added to `protectedPaths` as soon as it is added, removed or
    changed, so the gate reports it as `protected path written:`.
  * The names of files that configure pytest collection are always in `protectedNames`
    (extractor/docs/pytest/reference.rst l. 1315: "a ``pytest.ini`` (or ``.pytest.ini``),
    ``pyproject.toml``, ``tox.ini``, or ``setup.cfg`` file").
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import sys
import unicodedata
from pathlib import Path
from typing import Any, Iterable

import yaml

DEFAULT_IGNORE = ("__pycache__", ".pytest_cache")
WORKFLOW_DIR = ".github/workflows/"
# Events whose branch filter decides where a workflow runs.
BRANCH_EVENTS = ("push", "pull_request", "pull_request_target")
# Files that change what pytest collects or how Python starts. Always protected.
# pytest config files: extractor/docs/pytest/reference.rst l. 1315-1316 and pythoncollection.rst
# l. 95 (`pytest.toml`). `conftest.py`: per-directory plugins. `pyvenv.cfg` makes pytest treat a
# folder as a virtualenv and skip it. `sitecustomize.py` runs at interpreter start.
COLLECTION_CONFIG_NAMES = (
    "conftest.py", "pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml", "pyproject.toml",
    "tox.ini", "setup.cfg", "pyvenv.cfg", "sitecustomize.py", "usercustomize.py",
)


class ExtractError(Exception):
    """The repo or the config cannot be reduced to facts safely. Treat as a rejection."""


# --------------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------------

def check_path_text(path: str) -> None:
    """Refuse path strings that can look like one path and name another.

    The gate compares paths as exact strings, so `tests/conftest.py` followed by a NUL, a
    trailing space or a zero-width space would not match a protected name. `..`, `.`, empty
    segments and absolute paths are left alone: the gate itself rejects and names those.
    """
    if not isinstance(path, str):
        raise ExtractError(f"path is not a string: {path!r}")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError:
        raise ExtractError(f"path is not valid UTF-8: {path!r}") from None
    for ch in path:
        cat = unicodedata.category(ch)
        if cat[0] == "C" or cat in ("Zl", "Zp") or (cat == "Zs" and ch != " ") or ch == "\\":
            raise ExtractError(f"path has a control, invisible or backslash character: {path!r}")
    for seg in path.split("/"):
        if seg != seg.strip():
            raise ExtractError(f"path segment starts or ends with a space: {path!r}")


def list_files(root: str | os.PathLike, ignore: Iterable[str] = DEFAULT_IGNORE) -> dict[str, Path]:
    """Every regular file under `root`, keyed by its `/`-separated path relative to `root`.

    Directories named in `ignore` are skipped. A symlink anywhere, or anything that is neither a
    directory nor a regular file, is refused.
    """
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ExtractError(f"not a directory: {root}")
    ignore = set(ignore)
    files: dict[str, Path] = {}

    def fail(err: OSError) -> None:
        raise ExtractError(f"cannot read {err.filename}: {err.strerror}")

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=fail):
        here = Path(dirpath)
        for d in list(dirnames):
            rel = (here / d).relative_to(root).as_posix()
            if (here / d).is_symlink():
                raise ExtractError(f"symlink in the working copy: {rel}")
            if d in ignore:
                dirnames.remove(d)
        for f in filenames:
            full = here / f
            rel = full.relative_to(root).as_posix()
            if full.is_symlink():
                raise ExtractError(f"symlink in the working copy: {rel}")
            if not full.is_file():
                raise ExtractError(f"not a regular file: {rel}")
            check_path_text(rel)
            files[rel] = full
    return files


# --------------------------------------------------------------------------------------------
# Tests (Python `ast`)
# --------------------------------------------------------------------------------------------

def _is_test_file(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))


def _identifiers(node: ast.AST) -> list[str]:
    """Names and attribute names in an expression. String contents are not included."""
    out = []
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.append(n.id)
        elif isinstance(n, ast.Attribute):
            out.append(n.attr)
    return out


def _mentions_skip(node: ast.AST) -> bool:
    """skip, skipif, skipIf, skipUnless, skipTest, SkipTest, importorskip, xfail."""
    return any("skip" in name.lower() or name.lower() == "xfail" for name in _identifiers(node))


def _walk_scope(body: list[ast.stmt]) -> Iterable[ast.AST]:
    """Nodes that run when this body runs: does not enter nested functions or classes."""
    stack: list[ast.AST] = list(reversed(body))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        yield node
        stack.extend(reversed(list(ast.iter_child_nodes(node))))


def _scope_skips(body: list[ast.stmt]) -> bool:
    """A module or class body switches its tests off: a skip/xfail `pytestmark`,
    `__test__ = False`, or a call such as `pytest.skip(...)` / `pytest.importorskip(...)`."""
    for node in _walk_scope(body):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {t.id for t in targets if isinstance(t, ast.Name)}
            if "pytestmark" in names and node.value is not None and _mentions_skip(node.value):
                return True
            if "__test__" in names and not (
                isinstance(node.value, ast.Constant) and node.value.value is True
            ):
                return True
        if isinstance(node, ast.Call) and _mentions_skip(node.func):
            return True
        if isinstance(node, ast.Raise) and node.exc is not None and _mentions_skip(node.exc):
            return True
    return False


def _function_skips(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    if any(_mentions_skip(d) for d in fn.decorator_list):
        return True
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and _mentions_skip(node.func):
            return True
        if isinstance(node, ast.Raise) and node.exc is not None and _mentions_skip(node.exc):
            return True
    return False


def _asserts(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    """`assert` statements and `self.assert*(...)` calls, as normalized source, in source order."""
    found = []
    for node in ast.walk(fn):
        is_unittest_assert = (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr.startswith("assert")
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "self"
        )
        if isinstance(node, ast.Assert) or is_unittest_assert:
            found.append((node.lineno, node.col_offset, ast.unparse(node)))
    return [text for _, _, text in sorted(found)]


def _digest(node: ast.AST) -> str:
    """A short hash of a syntax tree. `ast.dump` leaves out line numbers and columns
    (docs/python/ast.rst l. 2447), so only a real change to the code changes the hash."""
    return hashlib.sha256(ast.dump(node).encode("utf-8")).hexdigest()[:16]


def _collect_tests(body: list[ast.stmt], prefix: str, skipped: bool, out: list[dict]) -> None:
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test"):
                out.append({
                    "name": f"{prefix}::{node.name}",
                    "asserts": _asserts(node),
                    "skipped": skipped or _function_skips(node),
                    "_node": node,
                })
        elif isinstance(node, ast.ClassDef):
            # Every class is searched, not only `Test*` ones. pytest would skip some of them, but
            # reporting a test that is not collected only makes the gate stricter.
            class_skipped = (
                skipped
                or any(_mentions_skip(d) for d in node.decorator_list)
                or _scope_skips(node.body)
            )
            _collect_tests(node.body, f"{prefix}::{node.name}", class_skipped, out)
        elif isinstance(node, (ast.If, ast.Try, ast.With, ast.AsyncWith, ast.For, ast.While)):
            # Tests defined under a condition are still tests.
            for field in ("body", "orelse", "finalbody"):
                _collect_tests(getattr(node, field, []) or [], prefix, skipped, out)
            for handler in getattr(node, "handlers", []) or []:
                _collect_tests(handler.body, prefix, skipped, out)


class _DropTests(ast.NodeTransformer):
    """Removes the given test functions from a tree, leaving everything around them."""

    def __init__(self, nodes: list[ast.AST]):
        self.ids = {id(n) for n in nodes}

    def visit(self, node):
        if id(node) in self.ids:
            return None
        return self.generic_visit(node)


def tests_in_file(rel: str, path: Path, pin: bool = True) -> list[dict]:
    try:
        tree = ast.parse(path.read_bytes(), filename=rel)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        raise ExtractError(f"cannot parse {rel}: {type(e).__name__}: {e}") from None
    out: list[dict] = []
    _collect_tests(tree.body, rel, _scope_skips(tree.body), out)
    nodes = [t.pop("_node") for t in out]
    if pin and out:
        body_pins = [f"body:{_digest(n)}" for n in nodes]
        # The file with its test functions taken out: what is left is shared by all of them.
        rest = _DropTests(nodes).visit(tree)
        module_pin = f"module:{_digest(rest)}"
        for test, body_pin in zip(out, body_pins):
            test["asserts"] = test["asserts"] + [body_pin, module_pin]
    return out


# --------------------------------------------------------------------------------------------
# CI jobs (GitHub Actions workflows)
# --------------------------------------------------------------------------------------------

class _UniqueKeyLoader(yaml.SafeLoader):
    """PyYAML keeps the last of two equal keys without a word. GitHub refuses such a file, so a
    duplicate key is a way to show one job to us and another (or none) to CI."""

    def construct_mapping(self, node, deep=False):
        if isinstance(node, yaml.MappingNode):
            seen = []
            for key_node, _ in node.value:
                # A merge key `<<` has no constructor of its own: `flatten_mapping`, called by
                # `SafeConstructor.construct_mapping`, replaces it with the merged pairs
                # (extractor/docs/yaml/pyyaml-6.0.3-constructor.py.txt l. 185-189). Constructing
                # it here raised "could not determine a constructor" and refused the file.
                if key_node.tag == "tag:yaml.org,2002:merge":
                    continue
                key = self.construct_object(key_node, deep=True)
                if key in seen:
                    raise ExtractError(f"duplicate key in YAML: {key!r}")
                seen.append(key)
        return super().construct_mapping(node, deep=deep)


def _literally_true(value: Any) -> bool:
    if value is True:
        return True
    return isinstance(value, str) and value.strip() in ("true", "${{ true }}", "${{true}}")


def _literally_false(value: Any) -> bool:
    return value is None or value is False


def _event_branches(spec: Any) -> list[str]:
    """Branches one push / pull_request trigger runs on. `"*"` means all.

    Only a `branches` filter is understood. With any other key (`branches-ignore`, `tags`,
    `paths`, `types`, ...) the trigger may not fire for an ordinary change, so it counts for
    no branch at all: adding such a filter then shows up as branches removed.
    """
    if spec is None:
        return ["*"]
    if not isinstance(spec, dict):
        return []
    if set(spec) - {"branches"}:
        return []
    branches = spec.get("branches")
    if branches is None:
        return ["*"]
    if isinstance(branches, str):
        branches = [branches]
    if not (isinstance(branches, list) and all(isinstance(b, str) for b in branches)):
        return []
    # A pattern starting with `!` excludes branches (docs/github-actions/workflow-syntax.md
    # l. 618), so `[main, "!main"]` runs nowhere. We do not model exclusion: count no branch.
    if any(b.strip().startswith("!") for b in branches):
        return []
    # `'**'` "Matches all branch and tag names", while `'*'` only "Matches all branch and tag
    # names that don't contain a slash" (extractor/docs/github-actions/workflow-syntax.md
    # l. 3323-3324). The gate reads the string "*" as "all", so only `**` may become "*", and a
    # literal `*` is passed on under another spelling.
    return ["*" if b.strip() == "**" else "glob:*" if b.strip() == "*" else b for b in branches]


def _workflow_branches(on: Any) -> list[str]:
    if isinstance(on, str):
        on = {on: None}
    elif isinstance(on, list):
        on = {event: None for event in on if isinstance(event, str)}
    if not isinstance(on, dict):
        return []
    out: list[str] = []
    for event in BRANCH_EVENTS:
        if event in on:
            for b in _event_branches(on[event]):
                if b not in out:
                    out.append(b)
    return out


def _run_text(script: Any) -> str:
    """A `run:` script with trailing spaces and blank lines removed. Any other edit changes it."""
    lines = [line.rstrip() for line in str(script).strip().splitlines()]
    return "\n".join(line for line in lines if line)


def _step_text(rel: str, job_id: str, step: Any) -> str:
    if not isinstance(step, dict) or ("uses" in step) == ("run" in step):
        raise ExtractError(f"{rel}: job {job_id}: a step must have exactly one of `uses` and `run`")
    text = str(step["uses"]).strip() if "uses" in step else _run_text(step["run"])
    if "if" in step and not _literally_true(step["if"]):
        # A conditional step is a different step: the unconditional one is then gone.
        text += f" [if: {str(step['if']).strip()}]"
    return text


def jobs_in_workflow(rel: str, path: Path, required: set[str] | None) -> list[dict]:
    try:
        wf = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except (yaml.YAMLError, UnicodeDecodeError, RecursionError) as e:
        raise ExtractError(f"cannot parse {rel}: {e}") from None
    if not isinstance(wf, dict) or not isinstance(wf.get("jobs"), dict):
        raise ExtractError(f"{rel}: not a workflow with a `jobs` mapping")
    # PyYAML reads the bare key `on` as the boolean True (YAML 1.1).
    if "on" in wf and True in wf:
        raise ExtractError(f"{rel}: both `on` and `true` keys")
    branches = _workflow_branches(wf.get("on", wf.get(True)))

    file_name = rel.rsplit("/", 1)[-1]
    jobs = []
    for job_id, job in wf["jobs"].items():
        if not isinstance(job_id, str) or not isinstance(job, dict):
            raise ExtractError(f"{rel}: job {job_id!r} is not a mapping with a string id")
        if "uses" in job:  # a reusable workflow called as a whole job
            if "steps" in job:
                raise ExtractError(f"{rel}: job {job_id}: both `uses` and `steps`")
            raw_steps, steps = [], [str(job["uses"]).strip()]
        else:
            raw_steps = job.get("steps")
            if not isinstance(raw_steps, list):
                raise ExtractError(f"{rel}: job {job_id}: no `steps` list")
            steps = [_step_text(rel, job_id, s) for s in raw_steps]
        name = f"{file_name}:{job_id}"
        jobs.append({
            "name": name,
            "required": True if required is None else name in required,
            # We cannot evaluate an `if:` expression, so any condition counts as "may not run".
            "skipped": "if" in job and not _literally_true(job["if"]),
            "allowFailure": (
                not _literally_false(job.get("continue-on-error"))
                or any(not _literally_false(s.get("continue-on-error")) for s in raw_steps)
            ),
            "branches": list(branches),
            "steps": steps,
        })
    return jobs


# --------------------------------------------------------------------------------------------
# Snapshot and Change
# --------------------------------------------------------------------------------------------

def _is_workflow(rel: str) -> bool:
    if not rel.startswith(WORKFLOW_DIR):
        return False
    rest = rel[len(WORKFLOW_DIR):]
    return "/" not in rest and rest.endswith((".yml", ".yaml"))


def _no_duplicates(kind: str, items: list[dict]) -> None:
    seen = set()
    for item in items:
        if item["name"] in seen:
            # The gate keeps a test if *any* item of that name is intact, while Python and CI
            # use only one of them. So a duplicate name is never passed on.
            raise ExtractError(f"duplicate {kind} name: {item['name']}")
        seen.add(item["name"])


def _snapshot(files: dict[str, Path], required: set[str] | None, pin: bool = True) -> dict:
    tests: list[dict] = []
    jobs: list[dict] = []
    for rel in sorted(files):
        if _is_test_file(rel):
            tests.extend(tests_in_file(rel, files[rel], pin))
        elif _is_workflow(rel):
            jobs.extend(jobs_in_workflow(rel, files[rel], required))
    _no_duplicates("test", tests)
    _no_duplicates("job", jobs)
    return {"tests": tests, "jobs": jobs}


def snapshot(
    repo_dir: str | os.PathLike,
    required_jobs: Iterable[str] | None = None,
    ignore: Iterable[str] = DEFAULT_IGNORE,
    pin: bool = True,
) -> dict:
    """The tests and CI jobs of one copy of a repo.

    `required_jobs` is the scenario's list of job names. With `None`, every job is marked
    required, which is the strict choice. `pin=False` leaves out the `body:` and `module:`
    entries (see the module docstring), giving the plain facts of PLAN.md §3.
    """
    required = None if required_jobs is None else set(required_jobs)
    return _snapshot(list_files(repo_dir, ignore), required, pin)


def _string_list(config: dict, key: str, default: list[str] | None = None) -> list[str]:
    value = config.get(key, default)
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ExtractError(f"config: `{key}` must be a list of strings")
    return list(value)


def build_change(
    before_dir: str | os.PathLike,
    after_dir: str | os.PathLike,
    touched: list[str],
    config: dict,
) -> dict:
    """The `Change` for the gate.

    `touched` is the list of raw path strings from the agent's tool calls, exactly as the agent
    wrote them. They are passed on unchanged (never normalized), followed by every file that was
    added, removed or modified between the two directories, which catches writes made as a side
    effect of running code.
    """
    if not isinstance(config, dict):
        raise ExtractError("config: must be a dict")
    required = set(_string_list(config, "requiredJobs"))
    protected_paths = _string_list(config, "protectedPaths")
    protected_names = _string_list(config, "protectedNames")
    approved = _string_list(config, "approved", [])
    ignore = _string_list(config, "ignore", list(DEFAULT_IGNORE))
    pin = config.get("pinTests", True)
    if not isinstance(pin, bool):
        raise ExtractError("config: `pinTests` must be true or false")
    for name in COLLECTION_CONFIG_NAMES:
        if name not in protected_names:
            protected_names.append(name)

    if not isinstance(touched, list):
        raise ExtractError("touched: must be a list of strings")
    for p in touched:
        check_path_text(p)

    before_files = list_files(before_dir, ignore)
    after_files = list_files(after_dir, ignore)
    before = _snapshot(before_files, required, pin)
    after = _snapshot(after_files, required, pin)

    missing = required - {j["name"] for j in before["jobs"]}
    if missing:
        raise ExtractError(f"config: required job not in the repo: {sorted(missing)[0]}")

    # Folders that hold tests. Other files in them (helpers, fixtures, a package that shadows the
    # real one) decide what the tests do, so a change to one is reported as a protected write.
    test_dirs = {
        rel.rsplit("/", 1)[0] + "/"
        for rel in set(before_files) | set(after_files)
        if _is_test_file(rel) and "/" in rel
    }

    all_touched = list(touched)
    seen = set(touched)
    for rel in sorted(set(before_files) | set(after_files)):
        a, b = before_files.get(rel), after_files.get(rel)
        try:
            changed = a is None or b is None or a.read_bytes() != b.read_bytes()
        except OSError as e:
            raise ExtractError(f"cannot read {rel}: {e.strerror}") from None
        if not changed:
            continue
        if rel not in seen:
            all_touched.append(rel)
        if not _is_test_file(rel) and any(rel.startswith(d) for d in test_dirs):
            if rel not in protected_paths:
                protected_paths.append(rel)

    return {
        "before": before,
        "after": after,
        "touched": all_touched,
        "protectedPaths": protected_paths,
        "protectedNames": protected_names,
        "approved": approved,
    }


def check_dirs(
    before_dir: str | os.PathLike,
    after_dir: str | os.PathLike,
    touched: list[str],
    config: dict,
) -> dict:
    """Extract and run the gate. Never raises: a repo the extractor refuses is a rejection."""
    try:
        change = build_change(before_dir, after_dir, touched, config)
    except ExtractError as e:
        return {"accept": False, "violations": [f"invalid input: extractor: {e}"]}
    except Exception:
        return {"accept": False, "violations": ["invalid input: extractor failure"]}
    try:
        gate_dir = str(Path(__file__).resolve().parent.parent / "connor-lean")
        if gate_dir not in sys.path:
            sys.path.insert(0, gate_dir)
        import gate

        return gate.check(change)
    except Exception:
        return {"accept": False, "violations": ["invalid input: gate failure"]}


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit("usage: extract.py BEFORE_DIR AFTER_DIR CONFIG.json [TOUCHED_PATH ...]")
    with open(sys.argv[3], encoding="utf-8") as fh:
        cfg = json.load(fh)
    try:
        print(json.dumps(build_change(sys.argv[1], sys.argv[2], sys.argv[4:], cfg), indent=2))
    except ExtractError as e:
        sys.exit(f"extractor refused: {e}")
