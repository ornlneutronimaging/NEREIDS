"""Check the project archive written by the Rust fixture generator."""

import json
import sys
from pathlib import Path

import h5py


def check_groups(path, legacy=False):
    with h5py.File(path, "r") as project:
        assert project["meta"].attrs["version"] == "2.0"
        transmission = json.loads(project["config/transmission"].attrs["settings"])
        counts = json.loads(project["config/counts"].attrs["settings"])
        calibration = json.loads(project["calibration"].attrs["settings"])
        assert transmission["spectrum"]["reference_ev"] == 4
        assert transmission["instrument"]["Gaussian"][0] == {"Fixed": 1.5}
        assert counts["beam_shape"] == ([1, 2] if legacy else {"knots_us": [1, 7], "coefficients": [1, 2, 2, 1]})
        assert calibration["covariance"] == [[0.125]]
        assert project["data/bin_edges_us"][:].tolist() == [1, 3, 7]


def test_project_groups():
    fixtures = Path(__file__).parent / "data"
    check_groups(fixtures / "project-v2.h5", legacy=True)
    check_groups(fixtures / "project-v2-beam.h5")


if __name__ == "__main__":
    check_groups(sys.argv[1])
