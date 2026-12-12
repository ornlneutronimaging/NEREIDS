import json
import re
import subprocess

LAYERS = {"endf-mat", "nereids-core", "nereids-endf", "nereids-physics"}
PATHS = {"nereids-transmission", "nereids-counts"}
ADAPTER = re.compile(r"(?:nereids-(?:io|gui|python)|hdf5.*|reqwest|hyper.*|ureq|tokio|"
                     r"tiff|image|zip|dirs|eframe|egui.*|winit|rfd|pyo3|numpy)$")


def metadata():
    result = subprocess.check_output(["cargo", "metadata", "--locked", "--no-deps", "--format-version=1"])
    return json.loads(result)["packages"]


def check(packages):
    workspace = {p["name"] for p in packages}
    for package in packages:
        name = package["name"]
        for dep in package["dependencies"]:
            other = dep["name"]
            if name in LAYERS | PATHS | {"nereids-io"} and other == "nereids-analysis":
                raise SystemExit(f"{name} cannot depend on {other}")
            if name == "nereids-analysis" and other in workspace - LAYERS - PATHS - {"nereids-io"}:
                raise SystemExit(f"{name} cannot depend on {other}")
            if name == "nereids-core" and other in workspace - {"endf-mat"}:
                raise SystemExit(f"{name} cannot depend on {other}")
            if dep["kind"] == "dev" and name not in PATHS:
                continue
            if name in {"nereids-gui", "nereids-python"} and other in PATHS:
                raise SystemExit(f"{name} must use nereids-analysis for {other}")
            if other == "nereids-testref" and dep["kind"] != "dev":
                raise SystemExit(f"{name} may use {other} only for tests")
            if name not in LAYERS | PATHS:
                continue
            if ADAPTER.fullmatch(other) or (other in workspace and other not in LAYERS):
                raise SystemExit(f"{name} cannot depend on {other}")


if __name__ == "__main__":
    check(metadata())
