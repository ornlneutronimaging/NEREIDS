"""Publish each MCP fit as a complete directory."""

import errno
import json
import os
import re
import secrets
from contextlib import suppress
from itertools import count

from nereids import nereids as _native
from .manifest import _json_safe


_SUMMARY = "nereids_mcp_result.json"


def _publish(work, first):
    identity = work.stat()
    for number in count(first):
        target = work.parent / f"nereids_fit_{number}"
        if os.path.lexists(target):
            continue
        try:
            return work.rename(target)
        except OSError as exc:
            with suppress(OSError):
                if os.path.samestat(identity, target.lstat()):
                    return target
            collision = (exc.errno in (errno.EEXIST, errno.ENOTEMPTY, errno.ENOTDIR)
                         or isinstance(exc, FileExistsError)
                         or isinstance(exc, PermissionError) and os.path.lexists(target))
            if not collision or not work.is_dir():
                raise


def publish(manifest, directory, fit, messages):
    directory.mkdir(parents=True, exist_ok=True)
    numbers = (int(match[1]) for entry in directory.iterdir()
               if (match := re.fullmatch(r"nereids_fit_([0-9]{1,9})", entry.name)))
    first = max(numbers, default=0) + 1
    work = directory / f".nereids-{secrets.token_hex(16)}"
    work.mkdir()
    try:
        result = fit(work)
        archive = os.path.basename(result["output_npz"])
        result["output_npz"] = archive
        summary = _json_safe({
            "success": True,
            "message": "NEREIDS resonance workflow completed",
            "manifest_path": manifest["manifest_path"],
            "schema_version": _native._schema_version,
            "writer_version": _native._writer_version,
            "output_dir": str(directory),
            "warnings": messages,
            "validation_warnings": messages,
            "results": result,
        })
        text = json.dumps(summary, indent=2, allow_nan=False)
        with (work / _SUMMARY).open("x") as stream:
            if stream.write(text) != len(text):
                raise OSError("Incomplete summary write")
    except Exception as exc:
        with suppress(OSError):
            (work / _SUMMARY).unlink(missing_ok=True)
        try:
            work.rmdir()
        except OSError:
            raise OSError(f"{exc}. Check {work}.") from exc
        raise
    try:
        folder = _publish(work, first)
    except OSError as exc:
        raise OSError(f"{exc}. Look for the completed fit in {work} or the newest "
                      f"nereids_fit folder in {directory}.") from exc
    summary["results"]["output_npz"] = str(folder / archive)
    summary["summary_json"] = str(folder / _SUMMARY)
    summary["fit_dir"] = str(folder)
    return summary
