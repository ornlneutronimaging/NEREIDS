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
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
if [[ $# == 0 ]]; then
    python3 -m maturin build -j 2 -i python3 --out "$stage/wheels"
    wheel=("$stage"/wheels/nereids-*.whl)
elif [[ $# == 2 && $1 == --wheel ]]; then
    wheel=("$2")
else
    echo "Usage: scripts/check.sh [--wheel PATH]" >&2
    exit 1
fi
python3 -m zipfile -e "${wheel[@]}" "$stage/site"
export PYTHONPATH="$stage/site${PYTHONPATH:+:$PYTHONPATH}"
python3 scripts/branch_tests.py references
python3 scripts/check_graph.py
python3 scripts/check_python_stub.py --wheel "${wheel[@]}"
python3 scripts/check_gui.py
