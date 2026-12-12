import re
from collections import defaultdict

USE = re.compile(r"\b(pub\s+)?use\s+([^;]+);")
TOKEN = re.compile(r"::|\w+|[{},*]")
PATH = re.compile(r"(?<![.\w])\b\w+(?:::\w+)*\b")


def imports(tree):
    tokens = iter(TOKEN.findall(tree))
    token = next(tokens, None)

    def walk(prefix):
        nonlocal token
        while token not in (None, ",", "}"):
            if token == "{":
                token = next(tokens, None)
                while token != "}":
                    yield from walk(prefix)
                    if token == ",":
                        token = next(tokens, None)
                    elif token != "}":
                        raise ValueError(tree)
                token = next(tokens, None)
                return
            if token == "as":
                alias = next(tokens)
                token = next(tokens, None)
                yield prefix, alias
                return
            if token not in ("::", "self") or (not prefix and token == "self"):
                prefix += (token,)
            token = next(tokens, None)
        if prefix:
            yield prefix, prefix[-1]

    yield from walk(())


def module_path(crate, root, file):
    path = file.relative_to(root / "src").with_suffix("").parts
    return (crate,) + (path[:-1] if path[-1] in ("lib", "mod", "main") else path)


def external_paths(files, definitions):
    modules = set(files)
    symbols = set(definitions) | modules
    crates = {m[0] for m in modules}
    aliases = defaultdict(set)
    globs = defaultdict(set)
    mentions = defaultdict(set)
    names = {p[-1] for p in definitions} | {alias for source in files.values() for match in USE.finditer(source) for _, alias in imports(match[2])}
    for module, source in files.items():
        for item in USE.finditer(source):
            for path, alias in imports(item[2]):
                if path[0] == "crate":
                    target = module[:1] + path[1:]
                elif path[0] == "self":
                    target = module + path[1:]
                elif path[0] == "super":
                    target = module
                    while path and path[0] == "super":
                        target = target[:-1]
                        path = path[1:]
                    target += path
                elif path[0] in crates:
                    target = path
                else:
                    target = module + path
                if alias == "*":
                    globs[module].add(target[:-1])
                else:
                    aliases[module + (alias,)].add(target)
        source = USE.sub("", source)
        for m in PATH.finditer(source):
            path = tuple(m[0].split("::"))
            if path[-1] in names or path[0] in crates:
                mentions[module].add(path)

    entries = defaultdict(lambda: defaultdict(set))
    for symbol in symbols:
        entries[symbol[:-1]][symbol[-1]].add(symbol)

    def resolve(path):
        matches = {path[:1]} if path[0] in crates else set()
        for part in path[1:]:
            matches = {target for m in matches for target in entries[m].get(part, ())}
            if not matches:
                break
        return matches

    while True:
        changed = False
        for alias, targets in aliases.items():
            slot = entries[alias[:-1]][alias[-1]]
            before = len(slot)
            for target in targets:
                slot.update(resolve(target))
            changed |= before != len(slot)
        for module, targets in globs.items():
            for target in targets:
                for resolved in resolve(target):
                    for name, members in list(entries[resolved].items()):
                        slot = entries[module][name]
                        before = len(slot)
                        slot.update(members)
                        changed |= before != len(slot)
        if not changed:
            break

    callers = defaultdict(set)
    for module, paths in mentions.items():
        for path in paths:
            if path[0] == "crate":
                path = module[:1] + path[1:]
            elif path[0] not in crates:
                path = module + path
            for target in resolve(path):
                if target[0] != module[0]:
                    callers[target].add(module)
    return callers
