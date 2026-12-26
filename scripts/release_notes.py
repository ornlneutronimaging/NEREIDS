import re
import sys
from datetime import date
from pathlib import Path


def release_notes(root, tag):
    path = root / ".github/release-notes" / f"{tag}.md"
    body = path.read_text() if path.exists() else ""
    version = tag.removeprefix("v")
    if re.fullmatch(r"\d+\.\d+\.\d+", version):
        log = (root / "CHANGELOG.md").read_text()
        headings = re.findall(r"^## \[" + re.escape(version) + r"\](.*)$", log, re.M)
        citation = re.findall(r"^date-released: (.*)$", (root / "CITATION.cff").read_text(), re.M)
        if (len(citation) != 1 or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", citation[0])
                or headings != [f" - {citation[0]}"]):
            raise ValueError(f"Expected one dated {version} heading matching date-released in CITATION.cff")
        date.fromisoformat(citation[0])
        if not path.exists():
            body = log.partition(f"## [{version}]{headings[0]}\n")[2]
            body = re.split(r"(?m)^## |^\[(?:Unreleased|[0-9.]+)\]: ", body)[0]
    if not body.strip():
        raise ValueError(f"Missing or empty release notes for {tag}")
    return body


if __name__ == "__main__":
    sys.stdout.write(release_notes(Path.cwd(), sys.argv[1]))
