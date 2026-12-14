#!/usr/bin/env bash
set -euo pipefail
if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
    echo "Python 3.11 or later is required." >&2
    exit 1
fi
cd "$(dirname "$0")/.."
export RUST_TEST_THREADS=2
python3 scripts/check_python_api_drift.py
python3 scripts/check_sources.py
python3 scripts/check_comments.py
cargo test --workspace --all-targets --no-run -j 2
python3 scripts/check_reachability.py
python3 scripts/branch_tests.py references
python3 scripts/check_graph.py
python3 scripts/check_python_stub.py
python3 scripts/check_gui.py
