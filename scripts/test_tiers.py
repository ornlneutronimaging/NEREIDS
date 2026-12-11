import ast
import json
import re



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


def python_tier_files(files):
    marked = []
    for path in files:
        if path.suffix != ".py" or not (path.name.startswith("test_") or path.name.endswith("_test.py")):
            continue
        tree = ast.parse(path.read_text())
        calls = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in {"open", "slow", "skip", "skipif"}:
                if ast.unparse(node.value) == "pytest.mark" and id(node) not in calls:
                    raise SystemExit(f"{path}:{node.lineno}: tier marker requires a reason")
            if not isinstance(node, ast.Call):
                continue
            func = ast.unparse(node.func)
            if func == "pytest.skip":
                raise SystemExit(f"{path}:{node.lineno}: use a tier marker for a runnable comparison")
            if func not in {"pytest.mark.open", "pytest.mark.slow", "pytest.mark.skip", "pytest.mark.skipif"}:
                continue
            arg = next((kw.value for kw in node.keywords if kw.arg == "reason"), None)
            if arg is None and func != "pytest.mark.skipif" and node.args:
                arg = node.args[0]
            reason = arg.value if isinstance(arg, ast.Constant) else None
            if func == "pytest.mark.skipif" and isinstance(reason, str) and reason.endswith(" not installed"):
                continue
            try:
                level = tier(reason)
            except ValueError as error:
                raise SystemExit(f"{path}:{node.lineno}: {error}") from error
            if func in {"pytest.mark.open", "pytest.mark.slow"} and not func.endswith("." + level):
                raise SystemExit(f"{path}:{node.lineno}: marker and reason disagree")
            marked.append(str(path))
    return sorted(set(marked))


def workspace_files():
    from check_sources import ROOTS, git, source_paths

    return sorted(source_paths(git("ls-files", "-co", "--exclude-standard", "-z", "--", *ROOTS)))
