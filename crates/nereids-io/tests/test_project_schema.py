"""Check the project archive written by the Rust fixture generator."""

import json
import math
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
    data = Path(__file__).parent / "data"
    check_groups(data / "project-v2.h5", legacy=True)
    check_groups(data / "project-v2-beam.h5")
    with h5py.File(data / "project-v21.h5", "r") as project:
        assert project["meta"].attrs["version"] == "2.1"
        assert "beamline" not in project["config"]
        assert "resolution" not in project["config"]
        assert "fit_energy_scale" not in project["config/analysis"].attrs
        fit = project["results/fit_report"]
        assert fit["predicted/values"].shape == (16,)
        assert all(math.isclose(v, 0.5, rel_tol=1e-5) for v in fit["predicted/values"][:])
        calibration = project["results/calibration_report"]
        assert calibration["statistic/ChiSquare"].attrs["value"] == 12
        assert calibration["standard_errors/values"][:].tolist() == [0.5]
        assert calibration["calibration/covariance/0/values"][:].tolist() == [0.25]
        assert calibration["calibration/covariance/0/present"][:].tolist() == [1]
        report = project["results/map_report"]
        assert report["status"].dtype.name == "uint8"
        assert report["status"][:].tolist() == [[1]]
        assert report["iterations"][0, 0] > 0
        assert report["statistic"][0, 0] == 0.0
        density = report["parameters/0"]
        assert density.attrs["name"] == "density of Fe-56"
        assert set(density) == {"value", "standard_error", "bound", "determined"}
        assert density["value"].dtype.name == "float64"
        assert math.isclose(density["value"][0, 0], math.log(2), rel_tol=1e-8)
        assert density["standard_error"][0, 0] > 0
        assert density["bound"][0, 0] == 0
        assert density["determined"][0, 0] == 1
        assert report["provenance/settings/path"].attrs["value"] == "Counts"
        assert report["provenance/geometry/flight_path_m"].attrs["value"] == 10
        assert report["provenance/axis/values/values"].shape == (17,)
        assert all(key not in report for key in ("pixels", "spectra", "predicted"))



if __name__ == "__main__":
    check_groups(sys.argv[1])
