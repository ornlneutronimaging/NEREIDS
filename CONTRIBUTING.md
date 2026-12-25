# Contributing to NEREIDS

Thank you for your interest in contributing to NEREIDS! This document covers
the development setup, coding standards, and pull request process.

## Rebuild milestones

Branch each milestone from `next` and target `next` for review.
Use Python 3.11 or later and cargo-nextest. Install pytest and pytest-timeout
in the Python environment used for new tests. On the full-suite server, install
the Python MCP extra in the pixi environment.

```sh
scripts/check.sh
python3 scripts/branch_tests.py lean
scripts/test_all.sh
```

Run the first command before each commit and at milestone review. Keep
source files at 800 lines or fewer.
Use at most three comment lines per 100 code lines and two per comment. State
only units, invariants, reasons, or publication equations. Use one summary
sentence, one optional paragraph of up to 40 words, and standard doc sections.

Keep counts and transmission independent. Both may use endf-mat, core, endf
and physics. Keep IO, network and UI out of the core. Pass plain values,
arrays and simple callbacks across boundaries. Use dot decimals and ISO dates.
Each public library item needs a production caller in another crate or a
`## item` entry with a runnable Rust example in the crate's `PUBLIC_API`.
Keep test-only modules private and omit test-support features.

Give every new test an independent source in `tests/references.toml`. The
lean run allows 475 cases and two seconds per case. Mark a required server test with a reason starting with `slow` and an unresolved
comparison with `open:` followed by its specific limitation. In Python use
`@pytest.mark.server(tier="slow", reason="...")` or the `open` tier. Record its tier in
`tests/references.toml` so the server can gate ordinary and slow tests.
Use `pixi run python -m pytest -m server` with a server test ID or keyword filter.
Without the marker override, pytest deselects server tests even by ID.
Use `pixi run python -m pytest -m ''` to include every tier.

Before each milestone merge and release candidate, attach the open-comparison table
printed by `scripts/test_all.sh` to the milestone pull request. Implement and test the readable version
first. Retain it as the oracle for any later optimization. Use a model from
a different family to review each change written by another model. Include
comments and docs in the review. If review takes eight to ten rounds, preserve
the worktree and redesign the step.

## Reporting Bugs

Open an issue on [GitHub Issues](https://github.com/ornlneutronimaging/NEREIDS/issues)
with:
- A clear description of the problem
- Steps to reproduce
- Expected vs actual behavior
- Version information (`pip show nereids` or `cargo pkgid nereids-core`)

## Suggesting Features

Open a GitHub issue with the `enhancement` label. Include:
- The use case or problem it solves
- Any relevant physics references or SAMMY documentation

## Development Setup

### Prerequisites

- [Rust](https://www.rust-lang.org/tools/install) (stable toolchain)
- [pixi](https://pixi.sh/) (Python environment manager)
- cmake (for HDF5 builds)

### Building

```bash
git clone https://github.com/ornlneutronimaging/NEREIDS.git
cd NEREIDS

# Rust library
cargo build --workspace

# Build and install bindings/python/Cargo.toml in the Pixi environment
pixi run build
```

### Running Tests

```bash
# Rust tests (excludes Python bindings crate)
cargo test --workspace --exclude nereids-python

# Python tests (builds first, then runs pytest)
pixi run test-python
```

## Code Style

### Rust

All code must pass these checks before committing:

```bash
cargo fmt --all
scripts/check.sh
cargo clippy --workspace --exclude nereids-python --all-targets -- -D warnings
cargo test --workspace --exclude nereids-python
```

- Run `cargo fmt` (not `--check`) so formatting is applied automatically
- Do not suppress clippy warnings with `#[allow(...)]` -- fix the underlying issue
- Use `Result` for error handling in public APIs, not `unwrap()`/`expect()`/`assert!()`

### Python

- Follow PEP 8
- Type stubs are maintained in `bindings/python/python/nereids/__init__.pyi`
- Tests live in `tests/` and use pytest

### Physics Code

- **No approximations**: implement exact SAMMY physics
- Document physics in-code with references to SAMMY source files and equation numbers
- Validate against SAMMY's own test cases (see `tests/data/samtry/`)

## Pull Request Process

1. Create a feature branch from `next`
2. Make your changes with atomic, well-described commits
3. Run the pre-commit checklist above, including `scripts/check.sh`
4. Open a PR against `next`
5. PRs go through automated CI and code review before merge

Only `next` receives feature merges. Create or fast-forward `qa` to `next`
and push a lightweight RC tag. Hold `next` at that commit through acceptance.
Just before the stable 0.4.0 release, the owner performs the
[one-time transition](docs/guide/src/releases.md#one-time-transition-for-040).
Publish the accepted commit on `main` with a lightweight stable tag.
Thereafter `qa` and `main` only fast-forward.
All three branches point to the released commit. The manifests already say
0.4.0, so the bump script leaves the notes and citation unchanged. Set both
dates in the [release preparation PR](docs/guide/src/releases.md#prepare-the-release).

### Branch Naming

- `feature/description` -- new functionality
- `fix/description` -- bug fixes
- `docs/description` -- documentation changes

### Commit Messages

- Use imperative mood ("Add feature" not "Added feature")
- First line: concise summary (< 72 chars)
- Body: explain *why*, not just *what*

## Project Structure

```
crates/
  endf-mat/           ENDF MAT lookup tables (standalone)
  nereids-core/       Shared types, constants, isotope registry
  nereids-endf/       ENDF File 2 resonance parameters and File 3 cross sections
  nereids-physics/    Cross-section calculation and broadening
  nereids-transmission/    Transmission fitting, calibration and mapping
  nereids-io/         ENDF retrieval and caching, TIFF/NeXus I/O, normalization
  nereids-counts/          Joint sample and open-beam counts fitting, calibration and mapping
  nereids-analysis/   Shared datasets, selections, fits, calibrations, maps and reports
  nereids-testref/    Unpublished SAMMY readers and fixtures for tests
bindings/python/      PyO3 Python bindings (excluded from workspace clippy/test)
apps/gui/             egui desktop application
examples/notebooks/   Jupyter tutorials (4 tiers)
tests/                Integration tests and SAMMY validation data
```

## License

By contributing, you agree that your contributions will be licensed under the
MIT license (see [LICENSE](LICENSE)).
