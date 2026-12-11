import argparse
import json
import os
import re
import subprocess
import tempfile
import tomllib
from pathlib import Path

from branch_tests import MANIFEST, owner, suite_target
from check_graph import metadata
from test_tiers import rust_annotations, tier, workspace_files


def run(command, **kwargs):
    return subprocess.run(command, text=True, **kwargs)


def rust_tests(packages, pattern):
    scope = [arg for p in packages for arg in ("-p", p)] if packages else ["--workspace", "--exclude", "nereids-python"]
    listing = subprocess.check_output(["cargo", "nextest", "list", "--build-jobs", "2", *scope,
                                       "--message-format", "json"], text=True)
    targets = {p["id"]: p["targets"] for p in metadata()}
    annotations = rust_annotations(workspace_files())
    manifest = tomllib.loads(MANIFEST.read_text())
    groups = []
    for binary, suite in json.loads(listing)["rust-suites"].items():
        kind = suite["kind"]
        name, entry = suite_target(targets[suite["package-id"]], suite)
        slow = []
        opened = {}
        for case, data in suite["testcases"].items():
            if not data["ignored"] or pattern not in case:
                continue
            reason = annotations.get((owner(entry, case), case.split("::")[-1]))
            key = f"{binary}::{case}"
            if tier(reason) != manifest.get(key, {}).get("tier"):
                raise SystemExit(f"{key}: source and reference tiers disagree")
            if tier(reason) == "slow":
                slow.append(case)
            else:
                opened[case] = reason
        if slow or opened:
            selector = ["--lib"] if kind == "lib" else [f"--{kind}", name]
            command = ["cargo", "test", "-j", "2", "-p", suite["package-name"], *selector]
            groups.append((binary, command, slow, opened))

    print("Required Rust tests", flush=True)
    gate = run(["cargo", "test", "-j", "2", *scope, "--no-fail-fast", "--", *([pattern] if pattern else [])]).returncode
    for binary, command, slow, _ in groups:
        if slow:
            print(f"{binary}: {len(slow)} required slow tests", flush=True)
            status = run([*command, "--", "--ignored", "--exact", *slow]).returncode
            gate = gate or status
    return gate, groups


def open_rust(groups, report):
    for binary, command, _, opened in groups:
        for name, reason in opened.items():
            result = run([*command, "--", "--ignored", "--exact", name, "--show-output"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         env={**os.environ, "NEREIDS_COMPARISON_REPORT": "1"})
            passed = result.returncode == 0 and "test result: ok. 1 passed;" in result.stdout
            metrics = re.search(r"^curve-relative (\d+) (\S+) (\S+)$", result.stdout, re.MULTILINE)
            summary = metrics.groups() if metrics else ("0", "—", "—")
            report.append((f"{binary}::{name}", reason, "pass" if passed else "fail", *summary))
            if not passed and "test result: FAILED. 0 passed; 1 failed;" not in result.stdout:
                print(result.stdout, flush=True)


def python_pass(phase, output):
    cmd = ["pixi", "run", "python", "-m", "pytest", "-p", "scripts.pytest_tiers",
           f"--tier-pass={phase}", f"--tier-json={output}", "tests/"]
    return run(cmd).returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--package", action="append", default=[],
                        help="limit both passes to these Rust packages")
    parser.add_argument("--filter", default="", help="limit a package run to matching Rust test names")
    args = parser.parse_args()
    if args.filter and not args.package:
        parser.error("--filter requires --package")
    report = []
    gate, groups = rust_tests(args.package, args.filter)
    with tempfile.TemporaryDirectory() as tmp:
        json_file = Path(tmp) / "pytest.json"
        if not args.package:
            setup = run(["pixi", "run", "build"]).returncode
            if not setup:
                setup = run(["pixi", "run", "python", "-c", "import fastmcp, h5py, tifffile"]).returncode
            python_gate = setup or python_pass("gate", json_file)
            gate = gate or python_gate
        print("Open comparisons", flush=True)
        open_rust(groups, report)
        if not args.package and not setup:
            json_file.unlink(missing_ok=True)
            status = python_pass("open", json_file)
            if json_file.exists():
                for name, (reason, passed) in json.loads(json_file.read_text()).items():
                    report.append((name, reason, "pass" if passed else "fail", "—", "—", "—"))
            if status not in (0, 1, 5) or not json_file.exists():
                print(f"Open Python comparisons could not complete (pytest exit {status}).")
    print("| Test | Ignore reason | Result | Paired rows | Largest relative difference | Mean relative difference |")
    print("|---|---|---|---:|---:|---:|")
    for row in sorted(report):
        print("| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |")
    return gate


if __name__ == "__main__":
    raise SystemExit(main())
