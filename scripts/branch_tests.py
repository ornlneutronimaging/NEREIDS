import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib

from check_graph import metadata
from check_sources import sources

MANIFEST = Path("tests/references.toml")
WORKSPACE = ["--workspace", "--exclude", "nereids-python"]
BUILD_JOBS = "4" if os.environ.get("GITHUB_JOB") == "check" else "2"
PROFILE = ["--profile", "lean", "--build-jobs", BUILD_JOBS, *WORKSPACE]


def tier(reason):
    if isinstance(reason, str):
        if reason.startswith("slow"):
            return "slow"
        if reason.startswith("open:") and reason[5:].strip():
            return "open"
    raise ValueError(f"expected slow or open: <reason>, got {reason!r}")


def rust_annotations(files):
    result = {}
    start = re.compile(r"#\s*\[\s*ignore\b")
    attribute = re.compile(r'\s*=\s*("(?:[^"\\]|\\.)*")\s*\]\s*'
                           r'(?:#\s*\[[^\]]*\]\s*|//[^\n]*\n\s*)*(?:async\s+)?fn\s+(\w+)')
    for path in files:
        if path.suffix != ".rs":
            continue
        source = path.read_text()
        for match in start.finditer(source):
            tail = attribute.match(source, match.end())
            if not tail:
                raise SystemExit(f"{path}:{source.count(chr(10), 0, match.end()) + 1}: "
                                 "expected an ignore reason on a test function")
            reason = json.loads(tail[1])
            try:
                tier(reason)
            except ValueError as error:
                raise SystemExit(f"{path}::{tail[2]}: {error}") from error
            result[path, tail[2]] = reason
    return result


def owner(entry, name):
    entry = Path(os.path.normpath(entry))
    base = entry.parent
    source = entry
    for part in name.split("::")[:-1]:
        base /= part
        candidates = [p for p in (base.with_suffix(".rs"), base / "mod.rs") if p.is_file()]
        if candidates:
            source, = candidates
    return source


def suite_target(targets, suite):
    name = suite["binary-name"].replace("-", "_")
    kind = suite["kind"]
    target, = [t for t in targets if t["name"].replace("-", "_") == name and
               (kind in t["kind"] or kind == "lib" and "lib" in t["crate_types"][0])]
    return target["name"], Path(target["src_path"]).relative_to(Path.cwd())


def suites(args):
    listing = subprocess.check_output(["cargo", "nextest", "list", *args, "--message-format", "json"])
    return json.loads(listing)["rust-suites"]


def rust_cases(args):
    targets = {p["id"]: p["targets"] for p in metadata()}
    annotations = rust_annotations(sources())
    for binary, suite in suites(args).items():
        target, entry = suite_target(targets[suite["package-id"]], suite)
        for name, case in suite["testcases"].items():
            reason = None
            if case["ignored"]:
                key = owner(entry, name), name.split("::")[-1]
                reason = annotations.pop(key, None)
                if not reason:
                    raise SystemExit(f"{binary}::{name}: missing ignore reason")
            yield binary, suite, target, name, reason
    if annotations and "--workspace" in args:
        raise SystemExit(f"Uncollected ignored tests: {list(annotations)}")


def python_cases():
    import pytest

    sys.path.insert(0, str(Path.cwd()))
    files = [str(p) for p in sources() if p.suffix == ".py" and
             (p.name.startswith("test_") or p.name.endswith("_test.py"))]
    for file in files:
        for node in ast.walk(ast.parse(Path(file).read_text())):
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "pytest.skip":
                raise SystemExit(f"{file}:{node.lineno}: use a server marker")
    cases = {}

    class Collector:
        def pytest_collection_finish(self, session):
            for item in session.items:
                marks = list(item.iter_markers("server"))
                if len(marks) > 1 or any(item.iter_markers("skip")) or any(item.iter_markers("skipif")):
                    raise pytest.UsageError(f"{item.nodeid}: use a single server marker")
                reason = None
                if marks:
                    options = marks[0].kwargs
                    if options.get("tier") not in ("slow", "open") or not options.get("reason", "").strip():
                        raise pytest.UsageError(f"{item.nodeid}: invalid server marker")
                    reason = "{tier}: {reason}".format(**options)
                cases[item.nodeid] = reason

    if pytest.main(["--collect-only", "-qq", "-m", "", *files], plugins=[Collector()]):
        raise SystemExit("Python test collection failed")
    return cases


def references(names, reasons):
    manifest = tomllib.loads(MANIFEST.read_text())
    names = names | reasons.keys()
    for name in sorted(set(manifest) ^ names):
        raise SystemExit(f"{name}: {'stale' if name in manifest else 'missing'} reference")
    for name, entry in manifest.items():
        expected = tier(reasons[name]) if name in reasons else None
        if entry.get("tier") != expected:
            raise SystemExit(f"{name}: expected tier {expected!r}, got {entry.get('tier')!r}")
        if not isinstance(entry, dict) or entry.get("kind") not in {"closed-form", "published", "other-implementation", "consistency"}:
            raise SystemExit(f"{name}: invalid reference kind")
        if isinstance(entry.get("source"), str) and entry["source"].strip():
            continue
        if not all(isinstance(entry.get(key), str) and entry[key].strip() for key in ("fixture", "generator", "version")):
            raise SystemExit(f"{name}: expected source or fixture, generator and version")
        fixture = Path(entry["fixture"])
        if fixture.is_absolute() or ".." in fixture.parts or not fixture.is_file():
            raise SystemExit(f"{name}: missing repository fixture")


if __name__ == "__main__":
    python = python_cases()
    if sys.argv[1:] == ["references"]:
        cases = {f"{binary}::{name}": reason for binary, _, _, name, reason in rust_cases(WORKSPACE)}
        cases.update(python)
        references(set(cases), {name: reason for name, reason in cases.items() if reason})
    elif sys.argv[1:] == ["lean"]:
        count = sum(case["filter-match"]["status"] == "matches"
                    for suite in suites(PROFILE).values() for case in suite["testcases"].values())
        selected = [name for name, reason in python.items() if not reason]
        count += len(selected)
        if count > 475:
            raise SystemExit(f"{count} lean cases exceed the 475-case budget")
        print(f"{count} lean cases", flush=True)
        subprocess.run(["cargo", "nextest", "run", *PROFILE], check=True)
        if selected:
            subprocess.run([sys.executable, "-m", "pytest", "--timeout=2", *selected], check=True)
    else:
        raise SystemExit("expected references or lean")
