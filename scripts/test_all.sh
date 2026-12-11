#!/usr/bin/env bash
set -u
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
