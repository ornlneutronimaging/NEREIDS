import re
import subprocess
from pathlib import Path

SCOPE = re.compile(r"(?:crates/[^/]+/(?:src|tests)|apps/gui/src|bindings/python|tests)/.+\.(?:rs|pyi?)$")
ROOTS = ["crates", "apps/gui/src", "bindings/python", "tests"]
LEGACY = Path("ci/legacy.txt")
DATA_TABLES = {Path("crates/endf-mat/src/mat/tendl.rs")}


def git(*args):
    return subprocess.check_output(["git", *args], text=True)


def source_paths(names):
    return {Path(s) for s in names.split("\0") if SCOPE.fullmatch(s)}


def legacy():
    return set(map(Path, LEGACY.read_text().splitlines()))


def sources():
    paths = source_paths(git("ls-files", "-co", "--exclude-standard", "-z", "--", *ROOTS))
    return sorted(p for p in paths - legacy() if p.is_file())


def check():
    tagged = source_paths(git("ls-tree", "-rz", "--name-only", "v0.3.0", "--", *ROOTS))
    prior = tagged
    commits = git("rev-list", "--first-parent", "--reverse", "v0.3.0..HEAD", "--", str(LEGACY))
    for commit in commits.splitlines():
        record = git("show", f"{commit}:{LEGACY}").splitlines()
        current = set(map(Path, record))
        if not current <= prior:
            raise SystemExit(f"{commit}: legacy list grew: {sorted(current - prior)}")
        prior = current
    lines = LEGACY.read_text().splitlines()
    if sorted(set(lines)) != lines:
        raise SystemExit("ci/legacy.txt must contain sorted unique paths")
    for path in legacy():
        if path not in prior or not path.is_file():
            raise SystemExit(f"{path}: new or missing legacy path")
    for path in sources():
        if path not in DATA_TABLES and len(path.read_bytes().splitlines()) > 800:
            raise SystemExit(f"{path}: exceeds 800 lines")


if __name__ == "__main__":
    check()
