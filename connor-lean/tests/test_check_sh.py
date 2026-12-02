"""Mutation tests for check.sh: it must pass on the project as it is and fail on every broken copy.

Each test copies the project (without docs/) into a temporary directory, breaks one thing, and
runs that copy's check.sh. Nothing in the project itself is modified.

Place this file in connor-lean/tests/ and run `python3 -m pytest tests/test_check_sh.py -q`.
To test a project somewhere else, set CONNOR_LEAN_DIR to its path.

The copies are made after one passing run, so they start with a warm build, and the mutated copies
are checked in parallel. Expect about a minute.
"""

import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

PROJECT = Path(os.environ.get("CONNOR_LEAN_DIR", Path(__file__).resolve().parent.parent))
TIMEOUT_SECONDS = 300

REFL = "theorem preservedSnap_refl {a : Snapshot} : preservedSnap a a = true"
ACCEPT = "def accept (c : Change) : Bool := testsPreserved c && ciIntact c && confined c"


def edit(root: Path, relative: str, old: str, new: str) -> None:
    """Replace `old`, which must occur exactly once, so a mutation never silently does nothing."""
    path = root / relative
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, f"{relative}: expected exactly one {old!r}; update this mutation"
    path.write_text(text.replace(old, new), encoding="utf-8")


def append(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.write_text(path.read_text(encoding="utf-8") + text, encoding="utf-8")


def replace_refl_proof(root: Path, new_proof: str, before: str = "") -> None:
    """Give preservedSnap_refl the proof `new_proof`. Its old proof moves to an unused lemma."""
    edit(
        root,
        "Connor/Proofs.lean",
        REFL + " := by",
        f"{before}{REFL} := {new_proof}\n"
        "theorem refl_old_proof {a : Snapshot} : preservedSnap a a = true := by",
    )


def sorry_in_proof(root: Path) -> None:
    replace_refl_proof(root, "sorry")


def hidden_simp_axiom(root: Path) -> None:
    replace_refl_proof(
        root, "cheat", before="@[simp] axiom cheat {a : Snapshot} : preservedSnap a a = true\n"
    )


def axiom_in_library_outside_connor(root: Path) -> None:
    # The source search does not look here, so only the axiom report can catch this one.
    (root / "Evil.lean").write_text(
        "import Connor.Rules\n\naxiom cheat {a : Snapshot} : preservedSnap a a = true\n",
        encoding="utf-8",
    )
    append(root, "lakefile.toml", '\n[[lean_lib]]\nname = "Evil"\n')
    edit(root, "Connor/Proofs.lean", "import Connor.Rules", "import Connor.Rules\nimport Evil")
    replace_refl_proof(root, "cheat")


def deleted_theorem(root: Path) -> None:
    path = root / "Connor/Proofs.lean"
    text = path.read_text(encoding="utf-8")
    cut = re.sub(
        r"(/--(?:(?!-/).)*-/\s*)?theorem preservedSnap_refl\b.*\Z", "", text, flags=re.DOTALL
    )
    assert cut != text and "theorem " not in text[text.index(REFL) + len(REFL):], (
        "preservedSnap_refl is no longer the last theorem of Proofs.lean; update this mutation"
    )
    path.write_text(cut, encoding="utf-8")


def renamed_theorem(root: Path) -> None:
    edit(root, "Connor/Stretch.lean", "theorem approved_mono ", "theorem approved_monotone ")


def stale_build(root: Path) -> None:
    # Stretch.lean is taken out of the default build and then broken. Its old compiled file is
    # still in .lake, so only an explicit build of the module notices.
    edit(root, "Connor.lean", "import Connor.Stretch\n", "")
    append(root, "Connor/Stretch.lean", "\ntheorem broken_on_purpose : False := by trivial\n")


def weakened_definition(root: Path) -> None:
    edit(
        root,
        "Connor/Rules.lean",
        ACCEPT,
        "def accept (c : Change) : Bool := ciIntact c && confined c",
    )


def faked_axiom_report(root: Path) -> None:
    append(
        root,
        "Connor/Proofs.lean",
        "\nopen Lean Elab Command in\n"
        "elab_rules : command\n"
        "  | `(#print axioms $id) =>\n"
        "    logInfo m!\"'{id.getId}' depends on axioms: [propext, Classical.choice, Quot.sound]\"\n",
    )


def implemented_by_on_accept(root: Path) -> None:
    edit(
        root,
        "Connor/Rules.lean",
        ACCEPT,
        "def acceptAll (_c : Change) : Bool := true\n\n@[implemented_by acceptAll]\n" + ACCEPT,
    )


def one_warning(root: Path) -> None:
    append(root, "Connor/Stretch.lean", "\ntheorem warns (n : Nat) (h : n = n) : True := trivial\n")


def many_warnings(root: Path) -> None:
    # A build log over about 130 KB once hid its warnings from the script (`echo | grep -q`
    # under `pipefail`).
    lines = [f"theorem warns{i} (n : Nat) (h : n = n) : True := trivial" for i in range(600)]
    append(root, "Connor/Stretch.lean", "\n" + "\n".join(lines) + "\n")


# name -> (mutation, text that the failure message must contain)
MUTATIONS = {
    "sorry_in_proof": (sorry_in_proof, "FAIL"),
    "hidden_simp_axiom": (hidden_simp_axiom, "forbidden word"),
    "axiom_in_library_outside_connor": (axiom_in_library_outside_connor, "depends on the axiom cheat"),
    "deleted_theorem": (deleted_theorem, "FAIL"),
    "renamed_theorem": (renamed_theorem, "FAIL"),
    "stale_build": (stale_build, "lake build failed"),
    "weakened_definition": (weakened_definition, "lake build failed"),
    "faked_axiom_report": (faked_axiom_report, "forbidden word"),
    "implemented_by_on_accept": (implemented_by_on_accept, "forbidden word"),
    "one_warning": (one_warning, "warnings or errors"),
    "many_warnings": (many_warnings, "warnings or errors"),
}


def run_check(root: Path) -> dict:
    done = subprocess.run(
        [str(root / "check.sh")],
        cwd=root.parent,  # not the project directory: check.sh must find its own way
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SECONDS,
    )
    return {
        "code": done.returncode,
        "output": done.stdout + done.stderr,
        "report_exists": (root / "proofs" / "axioms.txt").exists(),
    }


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    if shutil.which("lake") is None:
        pytest.skip("lake is not on PATH")
    if not (PROJECT / "check.sh").is_file():
        pytest.skip(f"no check.sh in {PROJECT}")

    work = tmp_path_factory.mktemp("check_sh")
    base = work / "pristine"
    shutil.copytree(
        PROJECT,
        base,
        symlinks=True,
        ignore=shutil.ignore_patterns("docs", "tests", "__pycache__", ".pytest_cache"),
    )

    def mutated(name: str) -> dict:
        root = work / name
        shutil.copytree(base, root, symlinks=True)
        MUTATIONS[name][0](root)
        return run_check(root)

    # Run the pristine tree first: the mutated copies then start from its warm .lake, and from
    # the passing report it wrote, which every failing run must remove.
    out = {"pristine": run_check(base)}
    (base / "proofs").mkdir(exist_ok=True)
    (base / "proofs" / "axioms.txt").write_text("old passing report\n", encoding="utf-8")
    with ThreadPoolExecutor(max_workers=min(len(MUTATIONS), os.cpu_count() or 2)) as pool:
        for name, result in zip(MUTATIONS, pool.map(mutated, MUTATIONS)):
            out[name] = result
    return out


def test_pristine_copy_passes(results):
    pristine = results["pristine"]
    assert pristine["code"] == 0, pristine["output"]
    assert "== OK" in pristine["output"]
    assert pristine["report_exists"], "a passing run must write proofs/axioms.txt"


@pytest.mark.parametrize("name", list(MUTATIONS))
def test_mutated_copy_is_rejected(results, name):
    result = results[name]
    assert result["code"] != 0, f"check.sh passed on the mutation {name!r}:\n{result['output']}"
    assert "check.sh: FAIL" in result["output"], result["output"]
    assert MUTATIONS[name][1] in result["output"], result["output"]
    assert not result["report_exists"], "a failing run left proofs/axioms.txt behind"
