# Contributing

This repository has two public APIs that must stay in sync:

- the Rust crate in `src/`
- the Python package in `python/survival/`, backed by PyO3 bindings

Prefer small, domain-scoped changes. Many modules mirror the upstream R
`survival` package, so behavioral refactors should include focused tests and
avoid changing established numerical conventions unless the change is explicit.

## Local setup

Use `uv` for the Python environment:

```sh
uv sync --extra dev --extra test --no-install-project
```

Build the Python extension into that environment when Python tests need the
native module:

```sh
uv run --with maturin maturin develop --features extension-module
```

Include optional ML bindings when the changed code touches ML or the full
published Python API:

```sh
uv run --with maturin maturin develop --features extension-module,ml
```

For release-like wheel checks, use:

```sh
uv run --with maturin maturin build --sdist --locked --release --features extension-module,ml
```

This builds the wheel from the source distribution, so missing packaged sources
are caught before publishing. CI uses this path for Python 3.11 through 3.14.

## Preparing a release

Keep the version in `Cargo.toml`, `pyproject.toml` and
`python/survival/__init__.py` consistent, and put all pending changelog entries
under that version. Check the Rust package locally with:

```sh
cargo package --allow-dirty --locked
```

The standard crates.io upload limit is 10 MB. The `Cargo.toml` package allowlist
keeps unrelated Python and R files out of the Rust archive, while retaining the
datasets and fixtures required by its tests. When adding a Rust test that embeds
a fixture outside `src/` or `tests/`, add that fixture to the allowlist;
`python3 scripts/check_package_fixtures.py` fails with the missing path if you
forget. CI also checks the archive size and runs the library and integration
tests from its extracted contents. Maturin includes the Python package and shim
in the source distribution independently of that allowlist.

Before creating a release, validate the complete hosted wheel matrix from the
release branch and its exact commit without publishing to a registry:

```sh
gh workflow run publish.yml --ref "$(git branch --show-current)" -f target=build -f ref="$(git rev-parse HEAD)"
```

The `build` target builds, installs and smoke tests all 20 wheels and uploads them
with the source distribution as workflow artifacts. It skips every publishing
job; the existing default target remains `testpypi`.

After merging the release changes and checking CI, start the Release workflow:

```sh
gh workflow run release.yml --ref main
```

Release pins its checked-out commit, creates the matching version tag and GitHub
release, and explicitly dispatches Publish for both PyPI and crates.io. This
dispatch is necessary because release events created with `GITHUB_TOKEN` do not
start other workflows. Publish builds CPython 3.11 to 3.14 wheels for Linux x86-64
and ARM64, macOS x86-64 and ARM64, and Windows x86-64, together with a source
distribution.

To retry publishing an existing release, dispatch Publish using its tag:

```sh
gh workflow run publish.yml --ref v2.0.0 -f target=all -f ref=v2.0.0
```

Use the intended version tag in place of `v2.0.0`. The other manual targets are
`testpypi`, `pypi` and `crates`; every dispatch requires an existing tag or full
commit SHA that identifies the same commit as the workflow branch or tag selected
by `--ref`. Publish rejects mismatches and always checks out the workflow's exact
commit so executed package code matches the run's branch and cache
scope. Re-running Release at the same commit also retries the publish
dispatch. An existing version tag that points to a different commit is refused.

## Feature golden path

Run the narrowest command that covers the code you changed, then run the
relevant broader checks before handing off.

Rust-only change:

```sh
cargo fmt --check
cargo test --lib --no-default-features
```

ML or optional-model change:

```sh
cargo test --lib --features ml
```

PyO3 binding or Python-facing Rust change (the `python` feature tests embed an
interpreter that must be able to import NumPy, so point PyO3 at the project
venv):

```sh
PYO3_PYTHON=$PWD/.venv/bin/python PATH=$PWD/.venv/bin:$PATH \
  PYTHONPATH=$("$PWD/.venv/bin/python" -c 'import site; print(site.getsitepackages()[0])') \
  cargo test --lib --features python,ml
uv run --with maturin maturin develop --features python,ml
PYTHONPATH=.:python uv run --no-sync pytest python/tests -q
```

CI also installs the built wheel outside the checkout on macOS and Windows,
then checks frozen stock-R numerical references, ndarray conversions, formula
types, omitted survival rows, and callback serialization. Linux runs the full
Python suite across every supported Python version and a separate source-tree
installation. The `r-fixtures-current` job regenerates the formula-expression,
exact-risk and missing-row references with pinned R 4.5.3 and survival 3.8-12
and compares every field with relative tolerance `1e-9` and absolute tolerance
`1e-12` for numerical values. Other values must match
exactly.

Benchmark or performance-sensitive change:

```sh
cargo bench --no-run
cargo bench -- --test
```

CI runs the measured Divan benchmarks on the PR and its base revision on the
same runner, with one Rayon thread. The job fails if a benchmark fails or its
timing report is invalid. The job summary and `benchmark-comment` artifact show
per-case median changes, sample counts, and added or removed cases. Timing
changes are advisory because shared runners can be noisy; use repeated local
measurements to confirm a suspected regression. Raw stdout must be captured
separately from stderr so Divan's timer diagnostics do not split a timing row.

Changes to CI coverage, benchmark or release helpers have an independent gate
that does not require the native extension:

```sh
python -m unittest discover -s scripts/tests -v
ruff format --check scripts/check_coverage.py scripts/compare_benchmarks.py scripts/create_release.py \
  scripts/project_requirement.py scripts/check_workflow_tool_pins.py \
  scripts/check_package_fixtures.py scripts/check_unsafe_safety.py scripts/tests/
ruff check scripts/check_coverage.py scripts/compare_benchmarks.py scripts/create_release.py \
  scripts/project_requirement.py scripts/check_workflow_tool_pins.py \
  scripts/check_package_fixtures.py scripts/check_unsafe_safety.py scripts/tests/
python3 scripts/check_workflow_tool_pins.py
python3 scripts/check_package_fixtures.py
python3 scripts/check_unsafe_safety.py
```

Before a PR or broad refactor:

```sh
cargo fmt --check
cargo clippy --all-features --all-targets -- -D warnings
cargo test --lib --all-features
cargo bench -- --test
uv run --no-sync ruff format python/ test/ --check
uv run --no-sync ruff check python/ test/
uv run --no-sync ty check
PYTHONPATH=.:python uv run --no-sync pytest python/tests -q
python3 scripts/generate_binding_manifest.py --check
```

The type check covers the native binding stubs, public kernel and dataset
re-exports, all `survival.r` modules (including unannotated function bodies), and
assertions about public return types. The facade
uses inline annotations; its nullable responses and vector/matrix result shapes
must be narrowed before calling native routines.

The important feature combinations are:

- `--no-default-features`: Rust crate without Python enabled.
- `--features ml`: optional ML code without PyO3.
- `--features extension-module`: lean local Python extension development.
- `--features extension-module,ml`: full wheel/extension-module builds.
- `--all-features`: broad safety check. This intentionally enables
  `extension-module`, so `build.rs` must keep libpython linkage working for
  local tests.

`ComputeBackend::CUDA` (like `OpenCL`, `Metal`, and `Vulkan`) is an API enum
value only. This build implements the CPU backend, and the other variants report
themselves unavailable.

## Binding and stub workflow

When adding, removing, or renaming a PyO3 binding:

1. Register the function or class under `src/api/python/`.
2. Regenerate the binding manifest and the kernel/dataset type exports:

   ```sh
   python3 scripts/generate_binding_manifest.py
   ```

3. Add the symbol to exactly one domain module's `bind_names` list in
   `python/survival/*.py` (every registered binding is bound by one module) and
   regenerate the manifest again, since its `MODULE_BINDINGS` section and
   `kernels.pyi`/`datasets.pyi` are derived from those lists. These stubs re-export
   the extension's types; signatures are maintained in `_survival.pyi` only.
4. Rebuild the extension with `--features extension-module,ml` and regenerate
   `python/survival/_survival.pyi`:

   ```sh
   python3 scripts/generate_stubs.py
   ```

   The stub's structure (names, signatures, defaults, properties, enum
   variants) is introspected from the built extension and its annotations are
   inferred from the Rust sources (`#[pyo3(get)]` field types, `#[pymethods]`
   and `#[pyfunction]` signatures); improve the Rust types rather than editing
   the stub by hand. The generator emits ruff's layout itself and uses `ruff`
   (from `PATH` or the running interpreter's environment) only to verify that,
   so it fails loudly when ruff is missing or would reformat its output.
5. Update `python/survival/__init__.py` (and mirror it in `__init__.pyi`) only
   when the package-level API changes; `python/survival/sklearn_compat.pyi`
   is still maintained by hand.
6. Run:

   ```sh
   python3 scripts/generate_binding_manifest.py --check
   python3 scripts/generate_stubs.py --check
   PYTHONPATH=.:python uv run --no-sync pytest python/tests/test_binding_contract.py -q
   ```

The manifest and `_survival.pyi` are generated; `test_binding_contract.py`
checks every manifest symbol's stub signature against `inspect.signature` of the
runtime object, so a stale stub fails the suite.

## Python module layout

New Python API should live in a domain module rather than adding another
flattened root export. `python/survival/__init__.py` re-exports only the domain
modules, the R-style names of `survival.r` and the scikit-learn estimators; the
API is domain-oriented:

- `core.py`: low-level shared routines and typed input containers
- `regression.py`: Cox, AFT, competing risks, cure, and recurrent models
- `surv_analysis.py`: Kaplan-Meier, Nelson-Aalen, multistate, and tests
- `validation.py`: metrics, calibration, conformal, RMST, and model checks
- `ml.py`: optional ML models behind the Rust `ml` feature
- `sklearn_compat.py`: compatibility shim; estimator implementations live in
  private `_sklearn_*` modules

If a module needs many shared helpers, prefer a small private module with a
leading underscore over duplicating validation or scoring logic.

## Tests to add

Use the smallest test that proves the contract:

- Rust numerical logic: module-local Rust unit tests near the implementation.
- PyO3 binding shape: `python/tests/test_binding_contract.py`.
- Python wrapper behavior: a focused file under `python/tests/`.
- R parity or survival-package behavior: existing R validation tests under
  `src/tests/` or fixtures under `test/`.

For Python-facing changes, rebuild the extension before running Python tests.
An import failure that reports a missing symbol often means the local `.so` is
stale, not that the Python wrapper is wrong.

## Documentation

Describe user-facing behavior in the matching topic guide under `docs/` (listed
in the README's documentation section) rather than adding a note per change.
Record every difference from R, corrected R defect and deliberately reproduced R
quirk in `docs/r-compatibility.md`. Keep algorithmic notes on scaling in
`docs/performance.md`; leave before/after timings in the pull request.

## Style notes

- Keep generated files generated and hand-maintained files hand-maintained.
- Prefer typed input structs in `src/internal/typed_inputs.rs` over repeating
  raw `Vec`/length validation in public internals.
- Document every `unsafe` block with a concrete `SAFETY:` invariant;
  `python3 scripts/check_unsafe_safety.py` enforces it under `src/`.
- Do not advertise feature flags or devices that are placeholders only.
- Preserve compatibility exports, but mark narrower curated APIs as the
  preferred API for new code.
- Long R-shaped entry points are expected; `clippy.toml` sets
  `too-many-arguments-threshold`. Do not add
  `#[allow(clippy::too_many_arguments)]`.
