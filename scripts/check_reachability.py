import json
import os
import re
import subprocess
from pathlib import Path

from check_comments import masked_rust
from check_graph import metadata
from check_sources import legacy, sources
from rust_paths import external_paths, module_path

TEST_ITEM = re.compile(r"#\s*\[\s*(?:cfg\s*\(\s*test\s*\)|test)\s*\]")
PUBLIC = re.compile(r"\bpub\s+(?:(?:async|unsafe|const(?=\s+fn)|extern)\s+)*"
                    r"(?:(?:fn|struct|union|enum|trait|type|mod|const|static)\s+([\w]+)|([\w]+)\s*:)")


def production(text):
    code = masked_rust(text)
    for match in reversed(list(TEST_ITEM.finditer(code))):
        end = re.search(r"[;{]", code[match.end():])
        if not end:
            continue
        stop = match.end() + end.end()
        if end[0] == "{":
            depth = 1
            for brace in re.finditer("[{}]", code[stop:]):
                depth += 1 if brace[0] == "{" else -1
                if not depth:
                    stop += brace.end()
                    break
        code = code[:match.start()] + " " * (stop - match.start()) + code[stop:]
    return code


def check_api(root, package, crate):
    path = root / "PUBLIC_API"
    if not path.exists():
        return set()
    names = set()
    for entry in re.split(r"^## ", path.read_text(), flags=re.M)[1:]:
        name, _, body = entry.partition("\n")
        example = re.search(r"^```(?:rust)?\n(.+?)^```$", body, re.M | re.S)
        if not example or not re.search(rf"\b{re.escape(name.strip())}\b", example[1]):
            raise SystemExit(f"{path}: {name} needs a Rust doctest")
        names.add(name.strip())
    artifacts = subprocess.check_output(["cargo", "build", "-j", "2", "-p", package, "--lib",
                                         "--message-format=json"], text=True)
    rows = [json.loads(line) for line in artifacts.splitlines()]
    dependencies = sorted({Path(f).parent for row in rows for f in row.get("filenames", [])})
    libs = [Path(f) for row in rows if row.get("target", {}).get("name") == crate
            for f in row.get("filenames", []) if f.endswith(".rlib")]
    lib, = libs
    subprocess.run(["rustdoc", "--test", "-", "--edition=2024", "--extern", f"{crate}={lib}",
                    *[arg for folder in dependencies for arg in ("-L", f"dependency={folder}")]], check=True, text=True,
                   input=f"#![doc = include_str!({json.dumps(str(path.resolve()), ensure_ascii=False)})]")
    return names


def compiler_checks(package, exempt):
    flags = ["-p", package["name"], "-j", "2", "--message-format=json"]
    level = "-W" if exempt else "-D"
    checks = (
        (["cargo", "clippy", *flags, "--", level + "dead_code", level + "unreachable_pub"], {}),
        (["cargo", "doc", *flags, "--no-deps"], {"RUSTDOCFLAGS": level + "warnings"}),
    )
    for cmd, env in checks:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, env={**os.environ, **env})
        for line in result.stdout.splitlines():
            row = json.loads(line)
            if row["reason"] != "compiler-message":
                continue
            msg = row["message"]
            if msg["level"] == "error":
                print(msg["rendered"])
            if msg["level"] != "warning" or row["package_id"] != package["id"]:
                continue
            lint = (msg["code"] or {}).get("code")
            if cmd[1] == "clippy" and lint not in {"dead_code", "unreachable_pub"}:
                continue
            paths = {Path(s["file_name"]) for s in msg["spans"] if s["is_primary"]}
            if not paths or paths - exempt:
                raise SystemExit(msg["rendered"])
        result.check_returncode()


def check():
    changed = set(sources())
    packages = metadata()
    libraries = {}
    for p in packages:
        root = Path(p["manifest_path"]).parent.relative_to(Path.cwd())
        if "test-support" in p["features"] and not (
            p["name"] in {"nereids-physics", "nereids-endf"} and root / "src/lib.rs" in legacy()
        ):
            raise SystemExit(f"{root}: test-support feature")
        if any(x.is_relative_to(root) and x.suffix == ".rs" for x in changed):
            libraries[root] = p
    if not libraries:
        return
    clients = {}
    files = {}
    definitions = {}
    for p in packages:
        if p["name"] == "nereids-testref":
            continue
        root = Path(p["manifest_path"]).parent.relative_to(Path.cwd())
        lib = next((t for t in p["targets"] if "lib" in t["kind"] or "rlib" in t["kind"]), None)
        crate = (lib["name"] if lib else p["name"]).replace("-", "_")
        sources_by_file = []
        entries = {Path(t["src_path"]).relative_to(Path.cwd()) for t in p["targets"]
                   if set(t["kind"]) & {"bin", "lib", "rlib", "cdylib"}}
        pending = list(entries)
        visited = set()
        while pending:
            file = pending.pop()
            if file in visited:
                continue
            visited.add(file)
            source = production(file.read_text())
            folder = file.parent if file in entries or file.stem == "mod" else file.with_suffix("")
            for mod in re.findall(r"\bmod\s+(\w+)\s*;", source):
                pending.extend(f for f in [folder / (mod + ".rs"), folder / mod / "mod.rs"] if f.is_file())
            path = (crate,) if file in entries else module_path(crate, root, file)
            files[path] = files.get(path, "") + "\n" + source
            sources_by_file.append(source)
            for match in PUBLIC.finditer(source):
                if match[1] and "fn " in match[0]:
                    prefix = source[:match.start()]
                    if prefix.count("{") == prefix.count("}"):
                        definitions[path + (match[1],)] = (file, match[1])
        api_path = root / "PUBLIC_API"
        if api_path.exists():
            for section in re.split(r"^## ", api_path.read_text(), flags=re.M)[1:]:
                name, _, doc = section.partition("\n")
                example = re.search(r"^```(?:rust)?\n(.+?)^```$", doc, re.M | re.S)
                if example:
                    files[("doctest_" + crate, name.strip())] = production(example[1])
        clients[root] = "\n".join(sources_by_file)
    callers_by_path = external_paths(files, definitions)
    used_functions = {item: path in callers_by_path for path, item in definitions.items()}
    for root, p in libraries.items():
        lib = next((t for t in p["targets"] if "lib" in t["kind"] or "rlib" in t["kind"]), None)
        if lib:
            crate = lib["name"].replace("-", "_")
            api = check_api(root, p["name"], crate)
            callers = "\n".join(code for folder, code in clients.items() if folder != root
                                and re.search(rf"\b{crate}\s*::", code))
            for file in sorted(changed):
                if not file.is_relative_to(root / "src") or file.suffix != ".rs":
                    continue
                text = file.read_text()
                if re.search(r'#\s*\[cfg\s*\(\s*(?:test|feature\s*=\s*"test-support")\s*\)\s*\]\s*pub\s+mod\b', text):
                    raise SystemExit(f"{file}: test-only public module")
                for match in PUBLIC.finditer(production(text)):
                    name = match[1] or match[2]
                    if (file, name) in used_functions:
                        used = used_functions[file, name]
                    else:
                        used = name in api or re.search(rf"\b{re.escape(name)}\b", callers)
                    if not used:
                        raise SystemExit(f"{file}: {name} needs an external caller or PUBLIC_API doctest")
        compiler_checks(p, {f for f in legacy() if f.is_relative_to(root)})


if __name__ == "__main__":
    check()
