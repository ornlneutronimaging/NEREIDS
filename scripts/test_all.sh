#!/usr/bin/env bash
set -u
if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
    echo "Python 3.11 or later is required." >&2
    exit 1
fi
cd "$(dirname "$0")/.." || exit 1
export RUST_TEST_THREADS=2 CARGO_BUILD_JOBS=2
cargo test --workspace --exclude nereids-python -j 2 --no-fail-fast -- --include-ignored
rust_status=$?
pixi run python -c "import fastmcp" && pixi run test-python
python_status=$?
if ((rust_status)); then
    exit "$rust_status"
fi
exit "$python_status"
