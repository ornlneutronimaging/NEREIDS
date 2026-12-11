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
            if dep["kind"] == "dev" and name not in PATHS:
                continue
            if other == "nereids-testref" and dep["kind"] != "dev":
                raise SystemExit(f"{name} may use {other} only for tests")
            if name not in LAYERS | PATHS | {"nereids-fitting"}:
                continue
            if ADAPTER.fullmatch(other) or (other in workspace and other not in LAYERS):
                raise SystemExit(f"{name} cannot depend on {other}")


if __name__ == "__main__":
    check(metadata())
