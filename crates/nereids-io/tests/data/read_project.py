"""Check the Rust project writer with h5py 3.16.0."""

import json
import sys

import h5py

with h5py.File(sys.argv[1], "r") as project:
    assert project["meta"].attrs["version"] == "2.0"
    transmission = json.loads(project["config/transmission"].attrs["settings"])
    counts = json.loads(project["config/counts"].attrs["settings"])
    calibration = json.loads(project["calibration"].attrs["settings"])
    assert transmission["spectrum"]["reference_ev"] == 4
    assert counts["beam_shape"] == [1, 2]
    assert calibration["covariance"] == [[0.125]]
    assert project["data/bin_edges_us"][:].tolist() == [1, 3, 7]
