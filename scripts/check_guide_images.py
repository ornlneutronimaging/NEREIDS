import re
from pathlib import Path
from struct import unpack

guide = Path("docs/guide/src")
images = Path("apps/gui/tests/guide-images.txt").read_text().splitlines()
expected = {f"images/{name}" for name in images}
chapter = (guide / "gui-walkthrough.md").read_text()
used = set(re.findall(r"!\[[^\]]*\]\(([^)]+)\)", chapter))
if not used or used != expected or len(images) != len(expected):
    raise SystemExit(f"GUI gallery and tutorial disagree on {sorted(used ^ expected)}")
walks = Path("apps/gui/src/walkthrough")
states = set()
for name in ("gallery", "failures"):
    source = (walks / f"{name}.rs").read_text()
    states.update(re.findall(r'visit\(\s*(?:&mut )?gui,\s*"([a-z-]+)"', source))
for url in used:
    match = re.fullmatch(r"images/counts-([a-z-]+)-light-1440\.png", url)
    if not match or match[1] not in states:
        raise SystemExit(f"Unexpected tutorial path {url}")
    with (guide / url).open("rb") as image:
        header = image.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or unpack(">II", header[16:]) != (1440, 900):
        raise SystemExit(f"Expected a 1440 by 900 PNG for {url}")
