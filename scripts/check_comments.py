import ast
import io
import re
import tokenize

from check_sources import sources

DENY = re.compile(r"\b(previously|formerly|now|fixed|reviewer|review|ported|mirrors|"
                  r"no longer|coderabbit|claude|codex|pull request)\b|(?:\b(?:PR|issue)\s*)?#\d+|"
                  r"\b[\w/.-]+\.(?:rs|py|cpp|cc|f90)(?::\d+)?\b", re.I)
RUST_SECTIONS = {"Arguments", "Returns", "Errors", "Panics", "Safety", "Examples", "References"}
PY_SECTIONS = {"Parameters", "Returns", "Yields", "Raises", "Attributes", "Examples", "References"}
TOKEN = re.compile(r'''//[^\n]*|/\*|(?:b?r)(?P<hash>\#*)".*?"(?P=hash)|b?"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\\n])' ''',
                   re.S | re.X)


def rust_tokens(text):
    pos = 0
    while match := TOKEN.search(text, pos):
        pos = match.end()
        if match[0] == "/*":
            depth = 1
            for marker in re.finditer(r"/\*|\*/", text[pos:]):
                depth += 1 if marker[0] == "/*" else -1
                if not depth:
                    pos += marker.end()
                    break
            else:
                raise ValueError("unterminated block comment")
        yield match.start(), pos


def masked_rust(text):
    chars = list(text)
    for a, b in rust_tokens(text):
        chars[a:b] = re.sub(r"[^\n]", " ", text[a:b])
    return "".join(chars)


def docs(text, rust):
    blocks = re.split(r"\n\s*\n", text.strip())
    if not blocks or not blocks[0]:
        return "empty summary"
    lines = text.strip().splitlines()
    allowed = RUST_SECTIONS if rust else PY_SECTIONS
    body, section = [], None
    intro = []
    fence = ""
    for i, line in enumerate(lines):
        title = None
        if rust and (marker := re.match(r"^\s*(`{3,}|~{3,})", line)):
            if not fence:
                fence = marker[1]
            elif marker[1].startswith(fence):
                fence = ""
        elif rust and not fence and line.startswith("#"):
            title = line.removeprefix("# ").strip()
        elif not rust and i + 1 < len(lines) and re.fullmatch("-{3,}", lines[i + 1].strip()):
            title = line.strip()
        elif not rust and re.fullmatch("-{3,}", line.strip()):
            continue
        if title is not None:
            if title not in allowed:
                return f"unsupported doc section {title}"
            body.append((title, []))
            section = body[-1][1]
        else:
            (intro if section is None else section).append(line)
    parts = re.split(r"\n\s*\n", "\n".join(intro).strip())
    summary = parts[0]
    if len(summary.splitlines()) > 2 or len(re.findall(r"[.!?](?=\s|$)", summary)) != 1 or summary[-1:] not in ".!?":
        return "expected one summary sentence of at most two lines"
    if len(parts) > 2 or (len(parts) == 2 and len(parts[1].split()) > 40):
        return "expected at most one paragraph of up to 40 words"
    for title, content in body:
        if title != "Examples":
            for entry in re.split(r"\n\s*\n|\n(?=[*-] |\S+\s*:)", "\n".join(content)):
                if len(entry.split()) > 40:
                    return f"{title} entry exceeds 40 words"


def comments(path, text):
    if path.suffix == ".rs":
        for a, b in rust_tokens(text):
            token = text[a:b]
            if not token.startswith(("//", "/*")):
                continue
            doc = token[:3] in {"///", "//!", "/**", "/*!"} and not token.startswith("////")
            stripped = token[3 if doc else 2:]
            if token.startswith("/*"):
                stripped = re.sub(r"^\s*\* ?", "", stripped[:-2], flags=re.M)
            yield text.count("\n", 0, a) + 1, doc, stripped.strip(" ")
    else:
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                doc = ast.get_docstring(node)
                if doc is not None:
                    yield node.body[0].lineno, True, doc
        for t in tokenize.generate_tokens(io.StringIO(text).readline):
            if t.type == tokenize.COMMENT and not (t.start[0] == 1 and t.string.startswith("#!")):
                yield t.start[0], False, t.string[1:].strip()


def check(path):
    text = path.read_text()
    groups = []
    for line, doc, entry in sorted(comments(path, text)):
        if groups and groups[-1][0] == doc and groups[-1][1] + len(groups[-1][2]) == line:
            groups[-1][2].extend(entry.split("\n"))
        else:
            groups.append((doc, line, entry.split("\n")))
    count = 0
    occupied = set()
    for doc, line, entries in groups:
        block = "\n".join(entries)
        occupied.update(range(line, line + len(entries)))
        reason = None
        if DENY.search(block):
            reason = "comment contains a denied reference or history word"
        elif doc:
            reason = docs(block, path.suffix == ".rs")
        elif len(entries) > 2:
            reason = "comment exceeds two lines"
        if reason:
            raise SystemExit(f"{path}:{line}: {reason}")
        if not doc:
            count += len(entries)
    code = sum(bool(s.strip()) and n not in occupied for n, s in enumerate(text.splitlines(), 1))
    if count * 100 > 3 * code:
        raise SystemExit(f"{path}: {count} comment lines per {code} code lines")


if __name__ == "__main__":
    for file in sources():
        check(file)
