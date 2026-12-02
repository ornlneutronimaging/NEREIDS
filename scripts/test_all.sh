#!/usr/bin/env bash
# Run the complete suite on a development machine, an ORNL host, or Ubuntu CI.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p target/test-reports
# A failed collection or build must not reuse a previous run's result files.
for report in rust-list.log python-list.log rust-tests.log python-tests.log python.xml; do
  : > "target/test-reports/$report"
done
cargo test --workspace --exclude nereids-python -- --list \
  2>&1 | tee target/test-reports/rust-list.log
pixi run -e mcp build
pixi run -e mcp python -m pytest tests/ --collect-only -q \
  2>&1 | tee target/test-reports/python-list.log
python3 scripts/check_test_budget.py collected \
  --rust-list target/test-reports/rust-list.log \
  --python-list target/test-reports/python-list.log
# Run both languages even if one fails, so the final report covers both.
result=0
cargo test --workspace --exclude nereids-python --no-fail-fast -- \
  --include-ignored --test-threads=1 \
  2>&1 | tee target/test-reports/rust-tests.log || result=1
pixi run -e mcp python -m pytest tests/ \
  --junitxml=target/test-reports/python.xml \
  2>&1 | tee target/test-reports/python-tests.log || result=1
python3 scripts/check_test_budget.py executed \
  --rust-list target/test-reports/rust-list.log \
  --python-list target/test-reports/python-list.log \
  --rust-log target/test-reports/rust-tests.log \
  --python-xml target/test-reports/python.xml || result=1
exit "$result"
