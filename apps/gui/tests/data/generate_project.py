"""Generate synthetic detector inputs and a single-pixel schema 2.1 project."""

import json
from pathlib import Path

import h5py
import numpy as np


def generate():
    directory = Path(__file__).parent
    project = directory / "single-pixel.h5"
    with h5py.File(project, "w") as f:
        for group in ("meta", "config/beamline", "config/analysis", "config/isotopes",
                      "data/links", "endf_cache", "intermediate", "results", "provenance"):
            f.create_group(group)
        f["meta"].attrs.update(version="2.1", software_version="", created_utc="")
        f["config"].attrs.update(analysis_mode="roi_single", endf_library="")
        f["config/beamline"].attrs["delay_us"] = 0.
        f["config"].create_group("resolution").attrs.update(enabled=np.uint8(0), kind="")
        f["data"].attrs["rebin_applied"] = np.uint8(0)
        bins = 16
        edges = np.linspace(400.0, 560.0, bins + 1)
        f["data/bin_edges_us"] = edges
        f["data"].attrs.update(
            mode="embedded", spectrum_kind="bin_edges", spectrum_unit="tof_us", rebin_factor=np.uint32(1)
        )
        f["config"].attrs.update(input_mode="tiff_pair")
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
        panels = []
        for path, limit in [("Transmission", 500), ("Counts", 200)]:
            settings = dict(path=path, region_nuisance=None, spectrum={}, instrument=None,
                            time_zero_us=None, flight_path_m=None, background=[{"Fixed": 0.}] * 5,
                            background_shapes=[None, None], background_scales=[{"Fixed": 1.}] * 2,
                            uniform_flux=False, nodes_per_bin=4, max_iterations=limit, threads=None,
                            pre_origin_limit=1e-6)
            settings["spectrum"].update(
                groups=[{
                    "name": "Fe-56",
                    "members": [[26, 56, 1.0]],
                    "density": {"Free": {"start": 0.4, "lower": 0.0, "upper": 2.0}},
                }],
                temperature={"Fixed": 0.0},
                normalization=[{"Fixed": v} for v in (1., 0., 0.)],
                reference_ev=4. if path == "Transmission" else None, energy_range_ev=None,
                excluded=[],
                calibrate_time_zero=False,
                calibrate_flight_path=False,
            )
            panels.append(settings)
        f["config"].create_group("fit").attrs["settings"] = json.dumps(panels)


def generate_offset_histogram():
    with h5py.File(Path(__file__).with_name("offset-histogram.h5"), "w") as f:
        entry = f.create_group("entry")
        entry.attrs["tof_offset_ns"] = 250.
        histogram = entry.create_group("histogram")
        histogram.attrs["flight_path_m"] = 20.
        histogram["counts"] = np.array([[[[10., 15.]]]])
        histogram["time_of_flight"] = [1000., 3000., 9000.]
        histogram["time_of_flight"].attrs["units"] = "ns"


def generate_missing_flight_path():
    with h5py.File(Path(__file__).with_name("missing-flight-path.h5"), "w") as f:
        histogram = f.create_group("entry/histogram")
        histogram["counts"] = np.full((1, 1, 1, 16), 50.)
        histogram["time_of_flight"] = np.arange(400., 561., 10.)
        histogram["time_of_flight"].attrs["units"] = "us"
        events = f.create_group("entry/neutrons")
        events["event_time_offset"] = np.repeat(np.arange(405., 560., 10.), 50)
        events["event_time_offset"].attrs["units"] = "us"
        events["x"] = events["y"] = np.zeros(16 * 50)


if __name__ == "__main__":
    generate()
    generate_offset_histogram()
    generate_missing_flight_path()
