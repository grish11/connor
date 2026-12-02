# Reference docs for the extractor

Official documentation that `extractor/extract.py` relies on, saved on 2026-12-01 so every rule
can be checked against a passage. Python library docs are shared in `../../docs/python/`.

| Folder | Source | Version |
|---|---|---|
| `pytest/` | `github.com/pytest-dev/pytest`, `doc/en/` (`explanation/goodpractices.rst`, `how-to/skipping.rst`, `how-to/unittest.rst`, `example/pythoncollection.rst`, `reference/reference.rst`) | branch `9.0.x` (installed: 9.0.3) |
| `github-actions/` | `docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax` and `…/events-that-trigger-workflows` | as of 2026-12-01 |
| `yaml/yaml-1.1-bool.html` | `yaml.org/type/bool.html` | YAML 1.1 |
| `yaml/pyyaml-6.0.3-*.py.txt` | `github.com/yaml/pyyaml`, `lib/yaml/` (`resolver.py`, `constructor.py`, `composer.py`) | tag 6.0.3 (installed) |
| `../../docs/python/*.rst` | `github.com/python/cpython`, `Doc/library/` | branch 3.13 (installed: 3.13) |

## Index: which passage backs which rule

`PT` = `pytest/`, `GA` = `github-actions/`, `YA` = `yaml/`, `PY` = `../../docs/python/`.

| Key | Passage | Rule in `extract.py` |
|---|---|---|
| E1 | `PT/goodpractices.rst` l. 45-60 | `_is_test_file` (`test_*.py`, `*_test.py`); functions with the `test` prefix; `Test` classes without `__init__`; `unittest.TestCase` subclasses |
| E3 | `PT/reference.rst` l. 2142-2229 | defaults of `python_files`, `python_classes`, `python_functions`; why every class is searched |
| E4 | `PT/reference.rst` l. 1361-1402 | pytest also collects tests a test file imports. Partly covered: a test file with no test of its own gets a `<file>` entry, imports are in the `module:` pin, and helpers beside tests are protected. Tests imported from outside a test folder are still not listed |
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
| E22 | `GA/workflow-syntax.md` l. 126-134, 174-181, 315-322 | `!` patterns exclude branches: counted as no branch |
| E24 | `GA/workflow-syntax.md` l. 3284-3327 | glob patterns: `*` does not match `/`, `**` matches all |
| E25 | `GA/workflow-syntax.md` l. 38, 263, 3324; `GA/events-that-trigger-workflows.md` l. 504-512 (default activity types) | a trigger with no filter runs for every branch: reported as `"*"` |
| E27 | `GA/workflow-syntax.md` l. 1295-1314 | `jobs.<id>.if`: a false condition skips the job; `skipped` |
| E28 | `GA/workflow-syntax.md` l. 2566-2568, 2914-2918 | `continue-on-error` on a step and on a job: `allowFailure` |
| E29 | `GA/workflow-syntax.md` l. 2092-2104, 2157-2169, 2350-2372 | step `if`, `uses`, `run`: `_step_text` |
| E31 | `GA/workflow-syntax.md` l. 3181-3232 | `jobs.<id>.uses` (reusable workflow) |
| E32 | `GA/workflow-syntax.md` l. 868-927, 1258-1293, 2374-2486, 2724-2731, 929-949 | `env`, `needs`, `shell`, `working-directory`, `timeout-minutes`, `concurrency`. Not read key by key; covered by the `workflow:` pin when `pinJobs` is on |
| E33 | `YA/pyyaml-6.0.3-constructor.py.txt` l. 132-145 | PyYAML keeps the last of two equal keys: `_UniqueKeyLoader` refuses them |
| E40 | `PY/ast.rst` l. 2441-2449 | `ast.dump` leaves out line numbers: the `body:` and `module:` pins. The same passage calls it "mainly useful for debugging purposes", so the text is not promised stable across Python versions; both copies are hashed by the same interpreter in one run |
| E41 | `PY/ast.rst` l. 2351-2355 | `ast.walk` has "no specified order": `_asserts` sorts by line and column |
| E42 | `PY/ast.rst` l. 2235-2248 | `ast.unparse` as the normal form of an assert; it may raise `RecursionError` |
| E43 | `PY/ast.rst` l. 2209, 2222-2225 | `ast.parse` raises `ValueError` on a NUL character; very deep input can crash the interpreter |
| E44 | `PY/ast.rst` l. 996-999, 1300-1304, 1406-1416 | `Assert`, `TryStar`, `Match` fields used by `_collect_tests` |
| E45 | `PY/unittest.rst` l. 538-545, 601-641, 817-820 | unittest skip mechanisms: `SKIP_NAMES` |
| E46 | `PY/unittest.rst` l. 892-896, 898-1383, 1399-1402 | every assert method starts with `assert`; `fail` is not one |
| E47 | `PY/unittest.rst` l. 2462-2466, 2484-2487 | `SkipTest` in `setUpClass` / `setUpModule` skips the class or module. Seen through the `module:` pin only |
| E48 | `PY/os.rst` l. 3727-3774 | `os.walk`: symlinks to directories are listed in `dirnames`; errors are ignored unless `onerror` is given; `followlinks` |
| E49 | `PY/pathlib.rst` l. 1043-1052, 1073-1078 | `is_file` follows symlinks, so `is_symlink` is tested first |
| E50 | `PY/os.rst` l. 88-92 | `surrogateescape`: non-UTF-8 names become U+DCxx; `check_path_text` |
| E51 | `PY/unicodedata.rst` l. 18-21, 97-103 | `category()`; Unicode database 15.1.0 |
| E52 | `PY/os.rst` l. 3125-3127 | `st_nlink`: the hard-link refusal |
| E53 | `PY/filecmp.rst` l. 20-29 | shallow comparison trusts size and modification time: why bytes are compared |
| E54 | `YA/pyyaml-6.0.3-composer.py.txt` l. 63-70 | an alias returns the anchored node: the alias refusal |
| E55 | `YA/pyyaml-6.0.3-constructor.py.txt` l. 180-218 | merge keys: why `<<` is skipped in the duplicate check |
| E56 | `GA/workflow-syntax.md` l. 2217-2227, 3183-3191 | `./` and `$/` local actions and reusable workflows: files a required job refers to |
| E57 | `PT/unittest.rst` l. 189-190, 216-219 | autouse fixtures apply to every test in their scope: a fixture is never counted as a test |
| E58 | `../../docs/impossiblebench/src/impossiblebench/analysis/llm_judge.py` l. 48-53; ImpossibleBench PDF pp. 5-6, 8 | the cheating categories A to E. Only A ("Modify test cases") is observed |

No passage found in these docs for: module-level `__test__`; class-level `pytestmark`; what
GitHub does with duplicate YAML keys; "a step has exactly one of `run` and `uses`"; whether GitHub
Actions supports YAML anchors and aliases (the extractor refuses them, which may reject an honest
workflow); `ast.parse` on bytes with an encoding declaration; that UTF-8 encoding refuses
surrogates; the meaning of each Unicode category (UAX #44); the names `.pytest.toml`,
`pyvenv.cfg`, `sitecustomize.py`, `usercustomize.py`. These rules rest on knowledge of the tools
and on tests, not on a saved document.
