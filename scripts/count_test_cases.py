#!/usr/bin/env python3
"""Sum executed test cases in libtest and pytest logs and enforce a ceiling.

A case is executed when it passed or failed (pytest: also xfailed/xpassed).
Ignored, skipped and deselected cases do not count.

Usage: count_test_cases.py --max N LOG [LOG ...]
"""

import argparse
import re
import sys

LIBTEST = re.compile(r"test result: \w+\. (\d+) passed; (\d+) failed;")
PYTEST = re.compile(r"^=+ (.*\d+ (?:passed|failed|xfailed|xpassed).*) in [\d.]+s")
PYTEST_COUNT = re.compile(r"(\d+) (passed|failed|xfailed|xpassed|errors?)\b")


def count(text):
    """Return (libtest, pytest) executed-case counts found in one log."""
    rust = sum(int(p) + int(f) for p, f in LIBTEST.findall(text))
    py = 0
    for line in text.splitlines():
        line = re.sub(r"\x1b\[[0-9;]*m", "", line)
        line = re.sub(r"^\S+Z ", "", line)
        m = PYTEST.match(line)
        if m:
            py += sum(int(n) for n, _ in PYTEST_COUNT.findall(m.group(1)))
    return rust, py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, required=True)
    ap.add_argument("logs", nargs="+")
    args = ap.parse_args()
    total = 0
    for path in args.logs:
        with open(path, encoding="utf-8", errors="replace") as fh:
            rust, py = count(fh.read())
        print(f"{path}: libtest {rust}, pytest {py}")
        total += rust + py
    print(f"executed test cases: {total} (ceiling {args.max})")
    if total == 0:
        print("::error::no test results found in the logs")
        return 1
    if total > args.max:
        print(f"::error::{total} executed test cases exceed the ceiling of {args.max}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
