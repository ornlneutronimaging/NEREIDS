#!/usr/bin/env bash
# Run the server-only validation that GitHub CI never runs: every ignored Rust
# test (statistical ensembles, long fits, the large-memory fold check) and the
# thermometry closure, which needs the `nereids` wheel in the active Python.
# Usage: scripts/test_all.sh [extra libtest args]
#
# Example on hype: nx-run -c 64 -m 160 -t 8:00:00 -J slow -- scripts/test_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."

# One test at a time: each statistical test gets the whole rayon pool.
cargo test --workspace --exclude nereids-python --no-fail-fast \
  -- --ignored --test-threads=1 "$@"

# Synthetic closure of the thermometry workflow (needs the built `nereids`).
NEREIDS_VALIDATION=1 python -m pytest tests/test_thermometry_closure.py -p no:cacheprovider -v
