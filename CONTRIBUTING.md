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

PR CI runs Rust unit tests and small independent likelihood oracles. The
Python and MCP adapter suites also run on each PR. Large Rust regression
and statistical suites run on demand and before a release candidate or
release. All numerical acceptance criteria remain in the tests.

```bash
# Rust PR checks
cargo test --workspace --exclude nereids-python --lib --bins
cargo test -p nereids-fitting --test first_hit --test poisson_oracle
cargo test -p nereids-pipeline --test first_hit

# Full Rust regression suite (also required before a code commit)
cargo test --workspace --exclude nereids-python

# Slow scientific validation on a development machine or analysis server
cargo test --workspace --exclude nereids-python --no-fail-fast -- --ignored --test-threads=1 --nocapture

# Python tests (builds first, then runs pytest)
pixi run test-python
pixi run -e mcp test-mcp
```

For hosted cross-platform validation, run **Scientific validation**
(`nightly.yml`) on the candidate branch. It has no automatic schedule.
Select `full` for ordinary and slow Rust tests, `regression` for ordinary
tests, or `slow` for ignored tests. Select `coverage` separately when a
coverage report is needed; instrumentation makes the regression suite much
slower. The existing slow-test shards cover Linux, macOS and Windows.

Before tagging a release candidate or release, run the full Rust suite
(ordinary and ignored tests), Python and MCP tests on the exact candidate
commit. Record the commit, platforms and results. A timeout or skipped test
is incomplete validation. A release promoted from an accepted candidate
can reuse its results only when the code commit is unchanged.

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
  nereids-workflow/   Raw-run workflows (file reading, then the pipeline's steps)
bindings/python/      PyO3 Python bindings (excluded from workspace clippy/test)
apps/gui/             egui desktop application
examples/notebooks/   Jupyter tutorials (4 tiers)
tests/                Integration tests and SAMMY validation data
```

## License

By contributing, you agree that your contributions will be licensed under the
MIT license (see [LICENSE](LICENSE)).
