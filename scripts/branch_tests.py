import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

from check_graph import metadata
from check_sources import sources
from test_tiers import python_tier_files, rust_annotations, tier, workspace_files

MANIFEST = Path("tests/references.toml")


def python_files(files):
    return [str(f) for f in files if f.suffix == ".py" and
            (f.name.startswith("test_") or f.name.endswith("_test.py"))]


def python_cases(files, reasons):
    if not files:
        return []
    cmd = [sys.executable, "-m", "pytest", "--collect-only", "--rootdir=.", "-q", *files]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tiers.json"
        cmd.extend(["-p", "scripts.pytest_tiers", "--tier-pass=collect", f"--tier-json={path}"])
        result = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
        if path.exists():
            reasons.update(json.loads(path.read_text()))
    if result.returncode not in (0, 5):
        raise SystemExit(result.stdout or f"pytest collection failed ({result.returncode})")
    cases = [s for s in result.stdout.splitlines() if "::" in s and s.split("::")[0] in files]
    if result.returncode == 0 and not cases:
        raise SystemExit("pytest returned no usable node IDs")
    return cases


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


def package_args(names):
    args = [arg for name in names for arg in ("-p", name)]
    for name in ("nereids-io", "nereids-analysis"):
        if name in names:
            args.extend(["--features", f"{name}/hdf5"])
    return args


def suite_target(targets, suite):
    name = suite["binary-name"].replace("-", "_")
    kind = suite["kind"]
    target, = [t for t in targets if t["name"].replace("-", "_") == name and
               (kind in t["kind"] or kind == "lib" and "lib" in t["crate_types"][0])]
    return target["name"], Path(target["src_path"]).relative_to(Path.cwd())


def rust_cases(files, annotations, reasons):
    marked_files = {path for path, _ in annotations}
    packages = {}
    for p in metadata():
        root = Path(p["manifest_path"]).parent.relative_to(Path.cwd())
        if any(f.suffix == ".rs" and f.is_relative_to(root) for f in files | marked_files):
            packages[p["id"]] = p
    if not packages:
        return {}
    args = package_args([p["name"] for p in packages.values()])
    listing = subprocess.check_output(["cargo", "nextest", "list", "--build-jobs", "2", *args,
                                       "--message-format", "json"], text=True)
    cases = {}
    seen = set()
    for binary, suite in json.loads(listing)["rust-suites"].items():
        targets = packages[suite["package-id"]]["targets"]
        _, entry = suite_target(targets, suite)
        for name, case in suite["testcases"].items():
            source = owner(entry, name)
            key = source, name.split("::")[-1]
            case_id = f"{binary}::{name}"
            if case["ignored"]:
                if key not in annotations:
                    raise SystemExit(f"{case_id}: cannot locate ignore reason in {source}")
                reasons[case_id] = annotations[key]
                seen.add(key)
            if source in files:
                cases[case_id] = (binary, name, suite["kind"] in ("lib", "bin") and not case["ignored"])
    for path, name in annotations.keys() - seen:
        raise SystemExit(f"{path}::{name}: ignored test was not collected")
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


def run(rust, python):
    selected = [(b, n) for b, n, lean in rust.values() if lean]
    count = len(selected) + len(python)
    if count > 475:
        raise SystemExit(f"{count} lean cases exceed the 475-case budget")
    print(f"{count} lean cases", flush=True)
    if selected:
        filters = []
        for binary, name in selected:
            pattern = re.escape(name).replace("/", r"\/")
            filters.append(f"(binary_id(={binary}) & test(/^{pattern}$/))")
        packages = sorted({binary.split(":")[0] for binary, _ in selected})
        args = package_args(packages)
        subprocess.run(["cargo", "nextest", "run", "--profile", "lean", "--build-jobs", "2", "-j", "2",
                        *args, "-E", " | ".join(filters)], check=True)
    if python:
        subprocess.run([sys.executable, "-m", "pytest", "--rootdir=.", "--timeout=2", "-v", *python], check=True)


if __name__ == "__main__":
    files = set(sources())
    workspace = workspace_files()
    python = python_files(workspace)
    if sys.argv[1:] == ["needs-python"]:
        print("true" if python else "false")
    else:
        reasons = {}
        rust = rust_cases(files, rust_annotations(workspace), reasons)
        python_tier_files(workspace)
        cases = python_cases(python, reasons)
        if sys.argv[1:] == ["references"]:
            registered = set(python_files(files))
            references(rust.keys() | {c for c in cases if c.split("::")[0] in registered}, reasons)
        elif sys.argv[1:] == ["lean"]:
            run(rust, [c for c in cases if c not in reasons])
        else:
            raise SystemExit("expected references, lean or needs-python")
