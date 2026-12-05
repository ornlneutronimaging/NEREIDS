# Contributing

## Development Setup

```bash
git clone https://github.com/ornlneutronimaging/NEREIDS.git
cd NEREIDS
cargo build --workspace
```

For Python binding development, use [pixi](https://pixi.sh):

```bash
pixi run build        # maturin release build
pixi run test-python  # pytest
```

## Pre-Commit Checklist

Run these three commands before every commit:

```bash
cargo fmt --all
cargo clippy --workspace --exclude nereids-python --all-targets -- -D warnings
cargo test --workspace --exclude nereids-python
```

- `cargo fmt` applies formatting (not just `--check`)
- `cargo clippy` treats all warnings as errors
- `nereids-python` is excluded because it requires PyO3/maturin build setup

## Branch and PR Workflow

1. Create a feature branch from `main`
2. Make changes, commit with GPG signatures (`git commit -S`)
3. Push and open a PR against `main`
4. All PRs go through the review pipeline before merge

The repository uses a single remote (`origin` = `ornlneutronimaging/NEREIDS`).
All branches and PRs are pushed directly.

## Code Guidelines

### Physics Modules

- Implement exact SAMMY physics -- no ad-hoc approximations
- Reference SAMMY source files and equation numbers in doc comments
- Validate against SAMMY's own test cases as ground truth

### General

- Validate configuration up-front in public entry points
- Guard NaN with `.is_finite()` (NaN bypasses comparison guards)
- Guard empty collections explicitly (`.is_empty()`)
- Use named constants instead of magic numbers
- Prefer `return Err(...)` for input validation, not `debug_assert!`

### Testing

PR CI runs Rust unit tests and small independent count-likelihood oracles,
plus the Python and MCP adapter suites. Full Rust regressions and slow
statistical tests run on demand and before releases.

```bash
# Rust PR checks
cargo test --workspace --exclude nereids-python --lib --bins
cargo test -p nereids-fitting --test first_hit --test poisson_oracle
cargo test -p nereids-pipeline --test first_hit

# Full Rust regression suite
cargo test --workspace --exclude nereids-python

# Slow scientific validation on a development machine or analysis server
cargo test --workspace --exclude nereids-python --no-fail-fast -- --ignored --test-threads=1 --nocapture

# Python tests (requires pixi)
pixi run test-python
pixi run -e mcp test-mcp

# Build docs locally
cd docs/guide && mdbook build && mdbook serve
```

The **Scientific validation** workflow (`nightly.yml`) is manual. Its `full`
option runs ordinary and slow Rust tests on Linux, macOS and Windows. Use
`regression` or `slow` to run one group. The separate `coverage` option runs
the instrumented regression suite. Coverage is not a scientific acceptance
criterion.

## Documentation and Release Checklist

Before a release or a documentation-focused PR, verify:

- `pixi run doc-guide` builds the mdBook guide.
- `pixi run doc-build` builds mdBook, builds Rustdoc, and copies Rustdoc to
  `target/book/api`.
- The [Python API reference](./python-api.md) matches the shipped
  `bindings/python/python/nereids/__init__.pyi` stubs for public functions,
  arguments, array shapes, and result objects.
- The [Data I/O and NeXus/TOF](./data-io.md) page matches current TIFF,
  NeXus, and `tof_to_energy_centers(...)` behavior.
- PyPI metadata in `pyproject.toml` lists current optional extras, including
  `mcp` and `gui`.
- GUI installation docs cover both `pip install "nereids[gui]"` and the
  direct `nereids-gui` package, plus Homebrew/source options.
- GUI screenshots still match the current landing, guided workflow, studio,
  and tools screens.
- Notebook release notes state whether notebooks were smoke-run, which subset
  was run, and which require ENDF network access or external PLEIADES/Git LFS
  data.
- Rust quickstart snippets have been checked against current public APIs.

Before tagging a release candidate or release, also run all ordinary and
ignored Rust tests, Python tests and MCP tests on the exact candidate
commit. Record the commit, platforms and results. Timeouts and skipped
tests are incomplete validation. A release promoted from an accepted
candidate can reuse those results only when the code commit is unchanged.

## Project Structure

```text
NEREIDS/
  crates/
    endf-mat/          # Element/MAT lookup tables
    nereids-core/      # Core types and constants
    nereids-endf/      # ENDF retrieval and parsing
    nereids-physics/   # Cross-section physics
    nereids-fitting/   # Optimization engines
    nereids-io/        # Data I/O (TIFF, NeXus)
    nereids-pipeline/  # Orchestration
    nereids-workflow/  # Raw-run workflows
  bindings/python/     # PyO3 Python bindings
  apps/gui/            # egui desktop application
  docs/
    guide/             # mdBook user guide (this site)
    adr/               # Architecture decision records
    references/        # Reference materials
```

## Useful Commands

| Task | Command |
|------|---------|
| Build all | `cargo build --workspace` |
| Run tests | `cargo test --workspace --exclude nereids-python` |
| Format | `cargo fmt --all` |
| Lint | `cargo clippy --workspace --exclude nereids-python --all-targets -- -D warnings` |
| Build Python | `pixi run build` |
| Test Python | `pixi run test-python` |
| Build docs | `cd docs/guide && mdbook build` |
| Build full docs site | `pixi run doc-build` |
| Serve docs | `cd docs/guide && mdbook serve` |
| Build rustdoc | `cargo doc --workspace --no-deps --exclude nereids-python` |
