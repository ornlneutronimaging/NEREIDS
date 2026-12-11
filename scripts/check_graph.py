import json
import re
import subprocess
from pathlib import Path

from check_sources import legacy

LAYERS = {"endf-mat", "nereids-core", "nereids-endf", "nereids-physics"}
PATHS = {"nereids-transmission", "nereids-counts"}
ADAPTER = re.compile(r"(?:nereids-(?:io|gui|python)|hdf5.*|reqwest|hyper.*|ureq|tokio|"
                     r"tiff|image|zip|dirs|eframe|egui.*|winit|rfd|pyo3|numpy)$")


def metadata():
    result = subprocess.check_output(["cargo", "metadata", "--locked", "--no-deps", "--format-version=1"])
    return json.loads(result)["packages"]


def check(packages):
    workspace = {p["name"] for p in packages}
    legacy_retrieval = Path("crates/nereids-endf/src/retrieval.rs") in legacy()
    for package in packages:
        name = package["name"]
        if name not in LAYERS | PATHS | {"nereids-fitting"}:
            continue
        for dep in package["dependencies"]:
            other = dep["name"]
            if dep["kind"] == "dev" and name not in PATHS:
                continue
            if name == "nereids-endf" and legacy_retrieval and other in {"dirs", "zip", "reqwest"}:
                continue
            if ADAPTER.fullmatch(other) or (other in workspace and other not in LAYERS):
                raise SystemExit(f"{name} cannot depend on {other}")


if __name__ == "__main__":
    check(metadata())
