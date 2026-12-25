"""Publish each MCP fit as a complete directory."""

import errno
import json
import os
import re
import secrets
from contextlib import suppress
from itertools import count

from .manifest import _get_data_config, _json_safe, _normalise_kind, _workflow_config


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


def publish(manifest, directory, fit):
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
            "validation_warnings": result.get("provenance", {}).get("time_notes", []) + result.get("warnings", []),
            "results": result,
        })
        saved = summary | {"manifest_path": os.path.basename(summary["manifest_path"])}
        if path := result.get("data_path"):
            data = _get_data_config(_workflow_config(manifest))
            nexus = _normalise_kind(data.get("kind"), "").startswith("nexus")
            read = not nexus or path.endswith(".npz")
            name = os.path.basename(path) if read and os.path.isfile(path) else None
            saved["results"] = summary["results"] | {"data_path": name}
        text = json.dumps(saved, indent=2, allow_nan=False)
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
