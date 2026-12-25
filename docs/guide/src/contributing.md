# Contributing

## Development Setup

```bash
git clone https://github.com/ornlneutronimaging/NEREIDS.git
cd NEREIDS
cargo build --workspace
```

For Python binding development, use [pixi](https://pixi.sh):

```bash
pixi run build        # maturin develop --release --manifest-path bindings/python/Cargo.toml
pixi run test-python  # pytest
```

## Pre-Commit Checklist

Run these commands before every commit:

```bash
cargo fmt --all
scripts/check.sh
cargo clippy --workspace --exclude nereids-python --all-targets -- -D warnings
cargo test --workspace --exclude nereids-python
```

- `cargo fmt` applies formatting (not just `--check`)
- `cargo clippy` treats all warnings as errors
- `nereids-python` is excluded because it requires PyO3/maturin build setup

## Branch and PR Workflow

1. Create a feature branch from `next`
2. Make changes, commit with GPG signatures (`git commit -S`)
3. Push and open a PR against `next`
4. All PRs go through the review pipeline before merge

The repository uses a single remote (`origin` = `ornlneutronimaging/NEREIDS`).
All branches and PRs are pushed directly.

The release owner creates or fast-forwards `qa` to `next` with a lightweight
candidate tag. After acceptance, the owner performs the
[one-time transition](./releases.md#one-time-transition-for-040) for 0.4.0
and publishes the same commit on `main` with a lightweight stable tag.
Thereafter `qa` and `main` only fast-forward. See [Releases](./releases.md).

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

```bash
# Rust tests
cargo test --workspace --exclude nereids-python

# Python tests (requires pixi)
pixi run test-python

# Build docs locally
cd docs/guide && mdbook build && mdbook serve
```

Pytest excludes server tests by default, even with a test ID or keyword.
From the repository root, run
`pixi run python -m pytest -m server tests/test_counts.py::test_joint_density_temperature_coverage`
or `pixi run python -m pytest -m server -k joint_density_temperature_coverage`.
Use `pixi run python -m pytest -m ''` to include all tiers, including open comparisons
that require external fixtures.

## Documentation and Release Checklist

Before a release or a documentation-focused PR, verify:

- `pixi run doc-guide` builds the mdBook guide.
- `pixi run doc-build` builds mdBook, builds Rustdoc, and copies Rustdoc to
  `target/book/api`.
- The [Python API reference](./python-api.md) matches the shipped
  `bindings/python/python/nereids/__init__.pyi` stubs for public functions,
  arguments, array shapes, and result objects.
- The [Data I/O and NeXus/TOF](./data-io.md) page matches current TIFF,
  NeXus, normalization, and `tof_to_energy_centers(...)` behavior.
- PyPI metadata in `pyproject.toml` lists current optional extras, including
  `mcp` and `gui`.
- GUI installation docs cover both `pip install "nereids[gui]"` and the
  direct `nereids-gui` package, plus Homebrew/source options.
- Regenerate the [GUI walkthrough](gui-walkthrough.md#regenerate-the-figures)
  from the physical fixture and check the image list.
- Notebook release notes state whether notebooks were smoke-run, which subset
  was run, and which ENDF downloads were available. See the
  [server commands](notebooks.md#server-commands).

## Project Structure

```text
NEREIDS/
  crates/
    endf-mat/          # Element/MAT lookup tables
    nereids-core/      # Core types and constants
    nereids-endf/      # ENDF File 2 resonance parameters and File 3 cross sections
    nereids-physics/   # Cross-section physics
    nereids-transmission/    Transmission fitting, calibration and mapping
    nereids-io/        # ENDF retrieval and caching, Data I/O (TIFF, NeXus)
    nereids-counts/          Joint sample and open-beam counts fitting, calibration and mapping
    nereids-analysis/  Shared datasets, selections, fits, calibrations, maps and reports
    nereids-testref/   # Unpublished SAMMY readers and fixtures for tests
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
