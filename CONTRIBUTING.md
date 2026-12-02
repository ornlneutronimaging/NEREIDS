# Contributing to NEREIDS

Thank you for your interest in contributing to NEREIDS! This document covers
the development setup, coding standards, and pull request process.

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

- [Rust](https://www.rust-lang.org/tools/install) (rustup; the exact version is pinned by rust-toolchain.toml)
- [pixi](https://pixi.sh/) (Python environment manager)
- cmake (for HDF5 builds)

### Building

```bash
git clone https://github.com/ornlneutronimaging/NEREIDS.git
cd NEREIDS

# Rust library
cargo build --workspace

# Python bindings (uses pixi for environment management)
pixi run build
```

### Running Tests

Every retained test runs on Ubuntu for pull requests to `main` and pushes to
`main`. This includes independent physics references, defect regressions,
public input/output contracts, statistical ensembles, and documentation tests.
The same complete command runs on local machines and ORNL hosts:

```bash
bash scripts/test_all.sh
```

The command builds the Python bindings in the `mcp` environment, collects both
suites, checks the budget, and runs each suite once. It runs Rust with
`--include-ignored`; an `#[ignore]` annotation does not remove a test from CI.
Python and MCP tests run together in one environment. Reports are written to
`target/test-reports/` and uploaded by CI.

The repository must contain fewer than 1,000 test functions, including Rust
documentation tests and Python functions. A CI run must execute at most 1,000
test cases. Python parameterized cases count separately. The gate charges
external-service skips against the limit too. It fails if a report is absent,
if a Rust test is ignored, or if results do not cover the collected suite.
The collection gate checks the limit before tests execute. The final gate
counts the actual Rust harness results and Python JUnit cases.

Merge related input variants into one labelled case table. Keep one test for
each independent physics reference and each defect that can corrupt results.
Keep distinct assertions and their original tolerances. Do not hide cases by
changing test discovery or move tests out of the complete command.

For ordinary Rust checks before a commit, use:

```bash
cargo test --workspace --exclude nereids-python
```

PRs do not build wheels or run macOS/Windows jobs. Release tags and manual
dispatch can run **Release platform checks**, **Wheel policy**, and **Publish**.
The platform checks compile and lint the target-specific code without running
a second copy of the test suite. There are no scheduled GitHub test runs.
All jobs have a timeout. Obsolete runs of the same PR or branch cancel.
Tag publication runs serialize so a dispatch cannot interrupt a release.

Before a release, run the complete command on the exact candidate commit.
Record its test count, skipped cases, platform, and result. A timeout or skipped
case is incomplete validation. Results can be reused only if the code commit
is unchanged.

## Code Style

### Rust

All code must pass these checks before committing:

```bash
cargo fmt --all
cargo clippy --workspace --exclude nereids-python --all-targets -- -D warnings
cargo test --workspace --exclude nereids-python
```

- Run `cargo fmt` (not `--check`) so formatting is applied automatically
- Do not suppress clippy warnings with `#[allow(...)]` -- fix the underlying issue
- Use `Result` for error handling in public APIs, not `unwrap()`/`expect()`/`assert!()`

### Comments

A comment says what the code does and why it has this shape, in the fewest
words that do it. No history narration ("used to", "previously", "no longer"),
no PR/issue/review references, no self-promotion or process talk, no meta
comments, no restating the next line. Keep SAMMY/equation references, units,
invariants and `# Safety`/`# Errors`/`# Panics`. See `AGENTS.md`.

### Python

- Follow PEP 8
- Type stubs are maintained in `bindings/python/python/nereids/__init__.pyi`
- Tests live in `tests/` and use pytest

### Physics Code

- **No approximations**: implement exact SAMMY physics
- Document physics in-code with references to SAMMY source files and equation numbers
- Validate against SAMMY's own test cases (see `tests/data/samtry/`)

## Pull Request Process

1. Create a feature branch from `main`
2. Make your changes with atomic, well-described commits
3. Ensure all three pre-commit checks pass (fmt, clippy, test)
4. Open a PR against `main`
5. CI runs, and CodeRabbit reviews the PR. The maintainers add
   a Claude and a Codex review and answer all findings in one round of fixes
6. A maintainer asks for a second round with `@coderabbitai review` when one
   is necessary; CodeRabbit does not review new commits automatically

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
  nereids-endf/       ENDF file retrieval and resonance parsing
  nereids-physics/    Cross-section calculation and broadening
  nereids-fitting/    Poisson/KL counts optimizer
  nereids-io/         TIFF/NeXus I/O, pixel masks
  nereids-pipeline/   Counts-domain fitting (one region or a map)
bindings/python/      PyO3 Python bindings (excluded from workspace clippy/test)
apps/gui/             egui desktop application
examples/notebooks/   Jupyter tutorials (4 tiers)
tests/                Integration tests and SAMMY validation data
```

## License

By contributing, you agree that your contributions will be licensed under the
MIT license (see [LICENSE](LICENSE)).
