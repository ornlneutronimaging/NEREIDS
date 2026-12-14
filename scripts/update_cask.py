import re
import sys
from pathlib import Path


def update_cask(path, version, digest):
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("expected a stable version")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        raise ValueError("expected a SHA-256 digest")
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected a regular cask file")

    text = path.read_text()
    for key, pattern, value in (
        ("version", r'"[^"\n]+"', version),
        ("sha256", r'(?::no_check|"[0-9a-fA-F]{64}")', digest),
    ):
        expected = f'{key} "{value}"'
        text = re.sub(rf"^([ \t]*){key}[ \t]+{pattern}[ \t]*$", rf"\g<1>{expected}", text, flags=re.M)
        lines = re.findall(rf"^[ \t]*({key}\b.*)$", text, flags=re.M)
        if lines != [expected]:
            raise ValueError(f"expected exactly one {expected} line")
    path.write_text(text)


if __name__ == "__main__":
    update_cask(Path(sys.argv[1]), *sys.argv[2:])
