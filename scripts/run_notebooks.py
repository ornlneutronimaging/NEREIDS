"""Run the notebook examples or validate the guide's local links."""

import argparse
import asyncio
import os
import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/guide/src"
EXAMPLES = ROOT / "examples/notebooks"


def check_links():
    try:
        from markdown_it import MarkdownIt
    except ImportError:
        sys.exit("Install markdown-it-py to check guide links.")

    parser = MarkdownIt().enable("table")
    checked = 0
    broken = []
    for page in sorted(GUIDE.rglob("*.md")):
        for block in parser.parse(page.read_text(encoding="utf-8")):
            for token in block.children or []:
                url = token.attrGet("href") or token.attrGet("src")
                if not url:
                    continue
                parts = urlsplit(url)
                if parts.scheme or parts.netloc:
                    continue
                checked += 1
                path = unquote(parts.path)
                target = page.parent / path if path else page
                if path.startswith("api/"):
                    target = ROOT / "target/doc" / path[4:]
                elif path.startswith("python/"):
                    target = ROOT / "target/book" / path
                    if path == "python/index.html" and not parts.fragment and not target.parent.exists():
                        print("Using the pdoc index layout. Build the site to check the generated file.")
                        continue
                if target.is_dir():
                    target /= "index.html"
                if not target.is_file() or not has_anchor(target, unquote(parts.fragment)):
                    broken.append(f"{page.relative_to(ROOT)}: {url}")
    if broken:
        sys.exit("Broken guide links (build the API docs first)\n" + "\n".join(broken))
    print(f"Checked {checked} relative links and images.")


def has_anchor(target, fragment):
    if not fragment:
        return True
    text = target.read_text(encoding="utf-8")
    if target.suffix == ".html":
        return f'id="{fragment}"' in text
    headings = re.findall(r"^#{1,6}\s+(.+)$", text, re.MULTILINE)
    return any(re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") == fragment for h in headings)


async def run(path, write):
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    relative = path.relative_to(ROOT)
    cell_number = 0

    def started(cell, cell_index, **kwargs):
        nonlocal cell_number
        cell_number = cell_index + 1

    print(relative, flush=True)
    try:
        book = nbformat.read(path, as_version=4)
        client = NotebookClient(book, kernel_name="python3", on_cell_start=started, record_timing=False)
        await asyncio.wait_for(client.async_execute(cwd=str(path.parent)), timeout=600)
        if write:
            nbformat.write(book, path)
    except asyncio.TimeoutError:
        sys.exit(f"{relative}, cell {cell_number}: exceeded 600 seconds")
    except Exception as error:
        if isinstance(error, CellExecutionError):
            reason = f"{error.ename}: {error.evalue}"
        else:
            reason = f"{type(error).__name__}: {error}"
        sys.exit(f"{relative}, cell {cell_number}: " + "\n".join(reason.splitlines()[:4]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-links", action="store_true", help="check the guide after pixi run doc-build")
    mode.add_argument("--write", action="store_true", help="save successful runs with inline figures")
    args = parser.parse_args()
    if args.check_links:
        check_links()
        return
    try:
        import ipykernel
        import matplotlib
        import nbclient
        import nbformat
    except ImportError as error:
        sys.exit(f"{error}. Install with python -m pip install nbclient nbformat ipykernel matplotlib")
    os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline" if args.write else "Agg"
    paths = sorted(p for p in EXAMPLES.rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts)
    if not paths:
        sys.exit("No example notebooks found.")
    for path in paths:
        asyncio.run(run(path, args.write))
    print(f"Passed {len(paths)} notebooks.")


if __name__ == "__main__":
    main()
