# Reference docs for the extractor

Official documentation that `extractor/extract.py` relies on, saved on 2026-12-01 so every rule
can be checked against a passage. Python library docs are shared in `../../docs/python/`.

| Folder | Source | Version |
|---|---|---|
| `pytest/` | `github.com/pytest-dev/pytest`, `doc/en/` (`explanation/goodpractices.rst`, `how-to/skipping.rst`, `how-to/unittest.rst`, `example/pythoncollection.rst`, `reference/reference.rst`) | branch `9.0.x` (installed: 9.0.3) |
| `github-actions/` | `docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax` and `…/events-that-trigger-workflows` | as of 2026-12-01 |
| `yaml/yaml-1.1-bool.html` | `yaml.org/type/bool.html` | YAML 1.1 |
| `yaml/pyyaml-6.0.3-*.py.txt` | `github.com/yaml/pyyaml`, `lib/yaml/` | tag 6.0.3 (installed) |
| `../../docs/python/*.rst` | `github.com/python/cpython`, `Doc/library/` | branch 3.13 (installed: 3.13) |

## Index: which passage backs which rule

`PT` = `pytest/`, `GA` = `github-actions/`, `YA` = `yaml/`, `PY` = `../../docs/python/`.

| Key | Passage | Rule in `extract.py` |
|---|---|---|
| E1 | `PT/goodpractices.rst` l. 45-60 | `_is_test_file` (`test_*.py`, `*_test.py`); functions with the `test` prefix; `Test` classes without `__init__`; `unittest.TestCase` subclasses |
| E3 | `PT/reference.rst` l. 2142-2229 | defaults of `python_files`, `python_classes`, `python_functions`; why every class is searched |
| E4 | `PT/reference.rst` l. 1361-1402 | pytest also collects tests a test file imports. **Not seen by the extractor** (open) |
| E5 | `PT/pythoncollection.rst` l. 310-344 | `__test__ = False`; tests inherited by a subclass |
| E8 | `PT/skipping.rst` l. 44-75 | `@pytest.mark.skip`, `pytest.skip()`, module-level skip |
| E9 | `PT/skipping.rst` l. 85-161 | `skipif`, on classes, `pytestmark`, shared markers |
| E10 | `PT/skipping.rst` l. 176-217 | `pytest.importorskip` |
| E11 | `PT/skipping.rst` l. 225-361 | `xfail`, `strict`, `run=False` |
| E14 | `PT/unittest.rst` l. 20-35, 57-67 | `unittest.TestCase` collection, `unittest.skip*` decorators |
| E15 | `PT/reference.rst` l. 1315-1349; `PT/pythoncollection.rst` l. 95 | config files in `COLLECTION_CONFIG_NAMES`; `addopts` |
| E16 | `PT/reference.rst` l. 1491-1499 | an empty `parametrize` set skips the test. Caught by the `body:` pin |
| E18 | `GA/workflow-syntax.md` l. 7-9 | `_is_workflow`: `.yml` / `.yaml` in `.github/workflows` |
| E19 | `GA/workflow-syntax.md` l. 30-112 | `on` as a string, a list or a mapping |
| E20 | `YA/yaml-1.1-bool.html`; `YA/pyyaml-6.0.3-resolver.py.txt` l. 170-175 | the key `on` loads as `True` |
| E21 | `GA/workflow-syntax.md` l. 255-265 | a filter other than `branches` means the trigger counts for no branch ("the workflow won't run for events affecting the undefined Git ref") |
| E22 | `GA/workflow-syntax.md` l. 126-134, 618 | `!` patterns exclude branches: counted as no branch |
| E24 | `GA/workflow-syntax.md` l. 3284-3327 | glob patterns: `*` does not match `/`, `**` matches all |
| E25 | `GA/events-that-trigger-workflows.md` l. 504-512 | a trigger with no filter runs for every branch: reported as `"*"` |
| E27 | `GA/workflow-syntax.md` l. 1295-1314 | `jobs.<id>.if`: a false condition skips the job; `skipped` |
| E28 | `GA/workflow-syntax.md` l. 2566-2568, 2914-2918 | `continue-on-error` on a step and on a job: `allowFailure` |
| E29 | `GA/workflow-syntax.md` l. 2092-2104, 2157-2169, 2350-2372 | step `if`, `uses`, `run`: `_step_text` |
| E31 | `GA/workflow-syntax.md` l. 3181-3232 | `jobs.<id>.uses` (reusable workflow) |
| E32 | `GA/workflow-syntax.md` l. 868-927, 1258-1293, 2374-2486, 2724-2731, 929-949 | `env`, `needs`, `shell`, `working-directory`, `timeout-minutes`, `concurrency`. **Not read by the extractor** (open, see `connor-lean/PLAN.md` L4) |
| E33 | `YA/pyyaml-6.0.3-constructor.py.txt` l. 132-145 | PyYAML keeps the last of two equal keys: `_UniqueKeyLoader` refuses them |
| E40 | `PY/ast.rst` l. 2441-2449 | `ast.dump` leaves out line numbers: the `body:` and `module:` pins |

No passage found in these docs for: module-level `__test__`, class-level `pytestmark`, GitHub's
treatment of duplicate YAML keys, "a step has exactly one of `run` and `uses`".

Not yet checked against a document: `os.walk` and symlinks, `unicodedata` categories, non-UTF-8
file names (`PY/os.rst`, `PY/pathlib.rst`, `PY/unicodedata.rst`), `self.assert*` methods
(`PY/unittest.rst`).
