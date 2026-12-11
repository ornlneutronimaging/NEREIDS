#!/usr/bin/env bash
set -eu
if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
    echo "Python 3.11 or later is required." >&2
    exit 1
fi
cd "$(dirname "$0")/.." || exit 1
export RUST_TEST_THREADS=2 CARGO_BUILD_JOBS=2
exec python3 scripts/server_tests.py "$@"
