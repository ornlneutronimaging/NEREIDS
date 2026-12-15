"""Compare the built wheel's Python interface with the source type stub."""

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import dataclasses
import inspect
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile


def summary(obj):
    doc = getattr(obj, "__doc__", None)
    return " ".join(inspect.cleandoc(doc).split("\n\n", 1)[0].split()) if doc else ""


def signature(obj):
    try:
        sig = inspect.signature(obj)
    except (ValueError, TypeError):
        return None
    return sig.replace(parameters=[p.replace(annotation=p.empty) for p in sig.parameters.values()],
                       return_annotation=sig.empty)


def compare(stub_path, module):
    source = stub_path.read_text()
    tree = ast.parse(source)
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            path = stub_path.with_name(f"{node.module}.pyi")
            definitions = ast.parse(path.read_text(), filename=str(path)).body
            classes = {d.name: d for d in definitions if isinstance(d, ast.ClassDef)}
            for item in node.names:
                if item.asname != item.name or item.name not in classes:
                    raise ValueError(f"Expected a class re-export for {item.name}")
                nodes.append(classes[item.name])
        else:
            nodes.append(node)
    tree.body = nodes
    declared = {n.name for n in nodes if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    aliases = {node.targets[0].id: node.value.id for node in nodes if isinstance(node, ast.Assign)
               and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Name)
               and node.value.id in declared}
    declared.update(aliases)
    scope = {}
    exec(compile(tree, str(stub_path), "exec"), scope)
    errors = []

    def same(name, field, actual, expected):
        if actual != expected:
            errors.append(f"{name} {field}: wheel {actual!s}, stub {expected!s}")

    for name, target in aliases.items():
        same(name, "alias", getattr(module, name), getattr(module, target))
    same(module.__name__, "exports", sorted(module.__all__), sorted(declared))
    for name in sorted(set(module.__all__) & declared):
        live, stub = getattr(module, name), scope[name]
        same(name, "docstring summary", summary(live), summary(stub))
        if not isinstance(live, type):
            same(name, "signature", signature(live), signature(stub))
            continue
        if "__init__" in vars(stub) or getattr(live, "__text_signature__", None) or dataclasses.is_dataclass(live):
            same(name, "constructor", signature(live), signature(stub))
        fields = {f.name for f in dataclasses.fields(live)} if dataclasses.is_dataclass(live) else set()
        public = {s for s in vars(live) if not s.startswith("_")} | fields
        typed = {s for s in vars(stub) if not s.startswith("_")} | set(stub.__annotations__)
        same(name, "members", sorted(public), sorted(typed))
        for member in sorted(public & typed):
            if member in fields:
                continue
            key = f"{name}.{member}"
            value = getattr(live, member)
            declaration = getattr(stub, member, None)
            same(key, "docstring summary", summary(value), summary(declaration) if declaration is not None else "")
            if isinstance(value, property) or inspect.isgetsetdescriptor(value):
                same(key, "property", True, isinstance(declaration, property))
            if callable(value):
                same(key, "signature", signature(value), signature(declaration))
                same(key, "static method", isinstance(vars(live)[member], staticmethod),
                     isinstance(vars(stub).get(member), staticmethod))
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Type stub matches {len(declared)} exports and their public members.")


def compare_wheel(folder, source):
    sys.path.insert(0, folder)
    import nereids

    if Path(nereids.__file__).resolve().parent != Path(folder).resolve() / "nereids":
        raise SystemExit("The imported module must come from the extracted wheel")
    compare(source, nereids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        if args.wheel is None:
            subprocess.run([sys.executable, "-m", "maturin", "build", "-j", "2", "-i", sys.executable,
                            "--out", folder], check=True)
            wheel, = Path(folder).glob("*.whl")
        else:
            wheel = args.wheel
        with ZipFile(wheel) as archive:
            archive.extractall(folder)
        source = Path("bindings/python/python/nereids/__init__.pyi")
        for stub in source.parent.glob("*.pyi"):
            packaged = Path(folder) / "nereids" / stub.name
            if not packaged.is_file() or packaged.read_bytes() != stub.read_bytes():
                raise SystemExit(f"The wheel must contain the current nereids/{stub.name}")
        # A network filesystem can retain the loaded extension until the importer exits.
        with ProcessPoolExecutor(max_workers=1) as worker:
            worker.submit(compare_wheel, folder, source).result()


if __name__ == "__main__":
    main()
