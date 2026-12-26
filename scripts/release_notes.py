import re
import sys
from pathlib import Path


def release_notes(root, tag):
    path = root / ".github/release-notes" / f"{tag}.md"
    if path.is_file():
        body = path.read_text()
    else:
        version = re.match(r"v(\d+\.\d+\.\d+)", tag)[1]
        path = root / "CHANGELOG.md"
        sections = re.split(r"(?m)^## |^\[(?:Unreleased|[0-9.]+)\]: ", path.read_text())
        body = next((s.partition("\n")[2] for s in sections[1:] if s.startswith(f"[{version}]")), "")
    if not body.strip():
        raise ValueError(f"Missing or empty release notes for {tag} in {path}")
    return body


if __name__ == "__main__":
    sys.stdout.write(release_notes(Path.cwd(), sys.argv[1]))
