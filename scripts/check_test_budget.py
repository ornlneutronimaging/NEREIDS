#!/usr/bin/env python3
"""Enforce the repository and executed-case limits from compiler/pytest reports."""

import argparse
import ast
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

LIMIT = 1000


def collected(rust_text, python_text):
    rust = re.findall(r"(?m)^(.+): test$", rust_text)
    python = re.findall(r"(?m)^(\d+) tests? collected(?: .*)?$", python_text)
    if not rust or len(python) != 1:
        raise ValueError("Missing or ambiguous Rust/pytest collection report")
    docs = sum(" (line " in name for name in rust)
    return len(rust), int(python[0]), docs


def source_functions(root):
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "*.rs", "*.py"], cwd=root
    ).decode().split("\0")
    rust = python = 0
    for name in filter(None, paths):
        path = root / name
        if not path.exists():
            continue
        source = path.read_text()
        if path.suffix == ".rs":
            rust += len(re.findall(r"(?m)^\s*#\[test\]\s*$", source))
        else:
            python += sum(
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name.startswith("test_")
                for node in ast.walk(ast.parse(source))
            )
    return rust, python


def enforce(functions, cases):
    if functions >= LIMIT:
        raise ValueError(f"Repository has {functions} test functions; must be below {LIMIT}")
    if cases > LIMIT:
        raise ValueError(f"Suite has {cases} test cases; limit is {LIMIT}")


def executed(rust_text, python_xml, expected_rust, expected_python):
    summaries = re.findall(
        r"test result: (?:ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored;",
        rust_text,
    )
    if not summaries:
        raise ValueError("No Rust test results found")
    passed, failed, ignored = map(sum, zip(*(map(int, row) for row in summaries)))
    if passed + failed + ignored != expected_rust:
        raise ValueError("Rust results do not cover the collected suite")
    if ignored:
        raise ValueError("Rust tests were ignored; use --include-ignored")
    cases = ET.fromstring(python_xml).findall(".//testcase")
    if len(cases) != expected_python:
        raise ValueError("Python results do not cover the collected suite")
    skipped = sum(case.find("skipped") is not None for case in cases)
    errors = sum(
        case.find("failure") is not None or case.find("error") is not None
        for case in cases
    )
    total = passed + failed + len(cases)
    # Charge skipped Python cases too. External-service skips must not create budget space.
    if total > LIMIT:
        raise ValueError(f"Executed/attempted {total} test cases; limit is {LIMIT}")
    if failed or errors:
        raise ValueError(f"Failed tests: Rust {failed}, Python {errors}")
    return passed + failed + len(cases) - skipped, skipped, total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["collected", "executed"])
    parser.add_argument("--rust-list", type=Path, required=True)
    parser.add_argument("--python-list", type=Path, required=True)
    parser.add_argument("--rust-log", type=Path)
    parser.add_argument("--python-xml", type=Path)
    args = parser.parse_args()
    rust, python, docs = collected(args.rust_list.read_text(), args.python_list.read_text())
    root = Path(__file__).resolve().parents[1]
    source_rust, source_python = source_functions(root)
    functions = source_rust + source_python + docs
    enforce(functions, rust + python)
    print(f"Repository test functions: {functions} (Rust {source_rust}, Python {source_python}, doctests {docs}); must be < {LIMIT}")
    print(f"Collected test cases: {rust + python} (Rust including doctests {rust}, Python {python}); limit {LIMIT}")
    if args.mode == "executed":
        if not args.rust_log or not args.python_xml:
            parser.error("executed mode requires --rust-log and --python-xml")
        count, skipped, charged = executed(
            args.rust_log.read_text(), args.python_xml.read_text(), rust, python
        )
        print(f"Executed test cases: {count}; skipped Python cases: {skipped}; charged cases: {charged}; limit {LIMIT}")


if __name__ == "__main__":
    main()
