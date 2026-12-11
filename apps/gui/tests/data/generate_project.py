"""Generate the single-pixel schema 2.0 fit fixture with h5py 3.16.0 and NumPy 2.5.5."""

import json
import shutil
from pathlib import Path

import h5py
import numpy as np


def generate():
    directory = Path(__file__).parent
    schema = directory.parents[3] / "crates/nereids-io/tests/data/project-v2.h5"
    project = directory / "single-pixel.h5"
    shutil.copyfile(schema, project)
    with h5py.File(project, "r+") as f:
        del f["calibration"]
        bins = 16
        edges = np.linspace(400.0, 560.0, bins + 1)
        del f["data/bin_edges_us"]
        f["data/bin_edges_us"] = edges
        f["data"].attrs.update(
            mode="embedded", spectrum_kind="bin_edges", spectrum_unit="tof_us", rebin_factor=np.uint32(1)
        )
        f["config"].attrs.update(input_mode="tiff_pair", analysis_mode="roi_single")
        f["meta"].attrs.update(fitting_type="single", data_type="pre_normalized")
        f["config/analysis"].attrs["fit_input"] = "normalized_transmission"
        f["config/beamline"].attrs.update(
            flight_path_m=10.0, proton_charge_ob=1.0, proton_charge_sample=1.0
        )
        data = f["data"].create_group("embedded")
        sample = np.full((bins, 1, 1), 50.)
        beam = np.full_like(sample, 100.)
        data["sample"], data["open_beam"], data["spectrum"] = sample, beam, edges
        f["intermediate/normalized"] = sample / beam
        f["intermediate/normalized_uncertainty"] = sample / beam * np.sqrt(1 / sample + 1 / beam)
        time_s = (edges[1:] + edges[:-1]) * 0.5e-6
        neutron_mass_kg = 1.67492749804e-27
        joules_per_ev = 1.602176634e-19
        f["intermediate/energies"] = 0.5 * neutron_mass_kg * (10 / time_s) ** 2 / joules_per_ev
        iso = f["config/isotopes"]
        iso["z"], iso["a"] = np.array([26], dtype="u4"), np.array([56], dtype="u4")
        iso["symbol"], iso["density"], iso["enabled"] = ["Fe-56"], [0.4], np.array([1], dtype="u1")
        isotope = {"z": 26, "a": 56}
        smooth = {"1": {"boundaries": [2], "interp_codes": [2], "points": [[1e-6, 1.], [1e6, 1.]]}}
        f["endf_cache"].create_group("Fe-56")["resonance_data"] = json.dumps(
            {"isotope": isotope, "za": 26056, "awr": 55.5, "ranges": [], "smooth": smooth}
        )
        for panel in ("counts", "transmission"):
            attrs = f["config/" + panel].attrs
            settings = json.loads(attrs["settings"])
            settings["spectrum"].update(
                groups=[{
                    "name": "Fe-56",
                    "members": [[26, 56, 1.0]],
                    "density": {"Free": {"start": 0.4, "lower": 0.0, "upper": 2.0}},
                }],
                temperature={"Fixed": 0.0},
                excluded=[],
                calibrate_time_zero=False,
                calibrate_flight_path=False,
            )
            if panel == "transmission":
                settings["instrument"] = None
            else:
                settings["beam_shape"] = [0.] * 4
            attrs["settings"] = json.dumps(settings)


if __name__ == "__main__":
    generate()
