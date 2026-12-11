import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

from check_graph import metadata
from check_sources import sources

MANIFEST = Path("tests/references.toml")


def python_files(files):
    return [str(f) for f in files if f.suffix == ".py" and
            (f.name.startswith("test_") or f.name.endswith("_test.py"))]


def python_cases(files):
    if not files:
        return []
    cmd = [sys.executable, "-m", "pytest", "--collect-only", "--rootdir=.", "-q", *files]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
    if result.returncode not in (0, 5):
        raise SystemExit(result.stdout or f"pytest collection failed ({result.returncode})")
    cases = [s for s in result.stdout.splitlines() if "::" in s and s.split("::")[0] in files]
    if result.returncode == 0 and not cases:
        raise SystemExit("pytest returned no usable node IDs")
    return cases


def owner(entry, name):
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
    if "nereids-io" in names:
        args.extend(["--features", "nereids-io/hdf5"])
    return args


def rust_cases(files):
    packages = {}
    for p in metadata():
        root = Path(p["manifest_path"]).parent.relative_to(Path.cwd())
        if any(f.suffix == ".rs" and f.is_relative_to(root) for f in files):
            packages[p["id"]] = p
    if not packages:
        return {}
    args = package_args([p["name"] for p in packages.values()])
    listing = subprocess.check_output(["cargo", "nextest", "list", "--build-jobs", "2", *args,
                                       "--message-format", "json"], text=True)
    cases = {}
    for binary, suite in json.loads(listing)["rust-suites"].items():
        targets = packages[suite["package-id"]]["targets"]
        target, = [t for t in targets if t["name"].replace("-", "_") == suite["binary-name"].replace("-", "_")
                   and (suite["kind"] in t["kind"] or (suite["kind"] == "lib" and "lib" in t["crate_types"][0]))]
        entry = Path(target["src_path"]).relative_to(Path.cwd())
        for name, case in suite["testcases"].items():
            if owner(entry, name) in files:
                cases[f"{binary}::{name}"] = (binary, name, suite["kind"] in ("lib", "bin") and not case["ignored"])
    return cases


def references(names):
    manifest = tomllib.loads(MANIFEST.read_text())
    for name in sorted(set(manifest) ^ names):
        raise SystemExit(f"{name}: {'stale' if name in manifest else 'missing'} reference")
    for name, entry in manifest.items():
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
    if count > 400:
        raise SystemExit(f"{count} lean cases exceed the 400-case budget")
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
        subprocess.run([sys.executable, "-m", "pytest", "--rootdir=.", "--timeout=2", *python], check=True)


if __name__ == "__main__":
    files = set(sources())
    python = python_files(sorted(files))
    if sys.argv[1:] == ["needs-python"]:
        print("true" if python else "false")
    else:
        rust = rust_cases(files)
        cases = python_cases(python)
        if sys.argv[1:] == ["references"]:
            references(rust.keys() | set(cases))
        elif sys.argv[1:] == ["lean"]:
            run(rust, cases)
        else:
            raise SystemExit("expected references, lean or needs-python")
