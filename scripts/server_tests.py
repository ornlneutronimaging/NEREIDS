import argparse
import json
import sys
import os
import re
import subprocess
import tempfile
import tomllib
from pathlib import Path

from branch_tests import MANIFEST, WORKSPACE, rust_cases, tier
from check_gui import check_gui


def run(command, **kwargs):
    return subprocess.run(command, text=True, **kwargs)


def rust_suites(packages, pattern):
    if not packages or "nereids-gui" in packages:
        check_gui()
    scope = [arg for p in packages for arg in ("-p", p)] if packages else WORKSPACE
    manifest = tomllib.loads(MANIFEST.read_text())
    groups = {}
    for binary, suite, target, name, reason in rust_cases(scope):
        if not reason or pattern not in name:
            continue
        key = f"{binary}::{name}"
        if tier(reason) != manifest.get(key, {}).get("tier"):
            raise SystemExit(f"{key}: source and reference tiers disagree")
        kind = suite["kind"]
        selector = ["--lib"] if kind == "lib" else [f"--{kind}", target]
        command = ["cargo", "test", "-j", "2", "-p", suite["package-name"], *selector]
        _, _, slow, opened = groups.setdefault(binary, (binary, command, [], {}))
        if tier(reason) == "slow":
            slow.append(name)
        else:
            opened[name] = reason
    return scope, list(groups.values())


def rust_tests(scope, pattern, groups):
    print("Required Rust tests", flush=True)
    gate = run(["cargo", "test", "-j", "2", *scope, "--no-fail-fast", "--", *([pattern] if pattern else [])]).returncode
    foil = []
    for binary, command, slow, _ in groups:
        if "imperfect_foil_solver_recovery" in slow:
            foil.append([*command, "--", "--ignored", "--exact", "imperfect_foil_solver_recovery"])
            slow = [case for case in slow if case != "imperfect_foil_solver_recovery"]
        if slow:
            print(f"{binary}: {len(slow)} required slow tests", flush=True)
            status = run([*command, "--", "--ignored", "--exact", *slow]).returncode
            gate = gate or status
    return gate, foil


def open_rust(groups, report):
    for binary, command, _, opened in groups:
        for name, reason in opened.items():
            result = run([*command, "--", "--ignored", "--exact", name, "--show-output"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         env={**os.environ, "NEREIDS_COMPARISON_REPORT": "1"})
            passed = result.returncode == 0 and "test result: ok. 1 passed;" in result.stdout
            metrics = re.search(r"^curve-relative (\d+) (\S+) (\S+)$", result.stdout, re.MULTILINE)
            summary = metrics.groups() if metrics else ("0", "—", "—")
            failed = "test result: FAILED. 0 passed; 1 failed;" in result.stdout
            outcome = "pass" if passed else "fail" if failed else "not run"
            report.append((f"{binary}::{name}", reason, outcome, *summary))
            if outcome == "not run":
                print(result.stdout, flush=True)


def open_python(output):
    import pytest

    sys.path.insert(0, str(Path.cwd()))
    results = {}
    passed_calls = set()

    class Comparisons:
        def pytest_collection_finish(self, session):
            for item in session.items:
                marker = item.get_closest_marker("server")
                results[item.nodeid] = [marker.kwargs["reason"], "not run"]

        def pytest_runtest_logreport(self, report):
            if report.when == "call" and report.passed:
                passed_calls.add(report.nodeid)
            elif report.when == "call" and report.failed:
                results[report.nodeid][1] = "fail"
            elif report.when == "teardown" and report.nodeid in passed_calls:
                results[report.nodeid][1] = "pass" if report.passed else "fail"

    status = pytest.main(["-m", "server(tier='open')", "tests/", "crates/"], plugins=[Comparisons()])
    output.write_text(json.dumps(results))
    return status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--package", action="append", default=[],
                        help="limit both passes to these Rust packages")
    parser.add_argument("--filter", default="", help="limit a package run to matching Rust test names")
    args = parser.parse_args()
    if args.filter and not args.package:
        parser.error("--filter requires --package")
    report = []
    with tempfile.TemporaryDirectory() as tmp:
        if not args.package:
            os.environ["NEREIDS_GUI_REPORTS"] = str(Path(tmp) / "gui-reports.json")
        scope, groups = rust_suites(args.package, args.filter)
        gate, foil = rust_tests(scope, args.filter, groups)
        if not args.package or foil:
            setup = run(["pixi", "run", "build"]).returncode
            if setup:
                return gate or setup
            foil_python = subprocess.check_output(
                ["pixi", "run", "python", "-c", "import nereids, scipy, sys; print(sys.executable)"], text=True
            ).strip()
            for command in foil:
                status = run(command, env={**os.environ, "PYTHON": foil_python}).returncode
                gate = gate or status
        pytest = ["pixi", "run", "python", "-m", "pytest"]
        if not args.package:
            setup = run(["pixi", "run", "python", "-c", "import fastmcp, h5py, tifffile"]).returncode
            required = run([*pytest, "-m", "not server(tier='open')", "tests/", "crates/"]).returncode
            gate = gate or setup or required
        print("Open comparisons", flush=True)
        open_rust(groups, report)
        if not args.package:
            output = Path(tmp) / "open.json"
            status = run(["pixi", "run", "python", __file__, "--open-python", str(output)])
            results = json.loads(output.read_text()) if output.exists() else {}
            for name, ref in tomllib.loads(MANIFEST.read_text()).items():
                if ".py::" in name and ref.get("tier") == "open":
                    reason, outcome = results.get(name, ("marker unavailable", "not run"))
                    report.append((name, reason, outcome, "—", "—", "—"))
            if status.returncode not in (0, 1) or not output.exists():
                print(f"Open Python comparisons incomplete (pytest exit {status.returncode}).")
    print("| Test | Ignore reason | Result | Paired rows | Largest relative difference | Mean relative difference |")
    print("|---|---|---|---:|---:|---:|")
    for row in sorted(report):
        print("| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |")
    return gate


if __name__ == "__main__":
    if sys.argv[1:2] == ["--open-python"]:
        raise SystemExit(open_python(Path(sys.argv[2])))
    raise SystemExit(main())
