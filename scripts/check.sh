#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export RUST_TEST_THREADS=2
python3 scripts/check_sources.py
python3 scripts/check_comments.py
python3 scripts/check_reachability.py
python3 scripts/branch_tests.py references
python3 scripts/check_graph.py
