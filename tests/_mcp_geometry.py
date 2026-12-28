import json

import numpy as np
import pytest

from nereids.mcp import server, workflow


def check_lengths(tmp_path, path, mode, data, fit, iron, refuse):
    import h5py

    for key in ("flight_path_m", "tof_offset_ns"):
        for bad in ("25.1 m", [25., 26.], h5py.Empty("f8")):
            with h5py.File(tmp_path / "beam.h5", "r+") as f:
                f["entry"].attrs[key] = bad
            with pytest.raises((ValueError, OSError, RuntimeError), match=f"beam.h5.*{key}.*shape"):
                workflow.nereids.load_nexus_histogram(str(tmp_path / "beam.h5"))
            with h5py.File(tmp_path / "beam.h5", "r+") as f:
                del f["entry"].attrs[key]
    with h5py.File(tmp_path / "beam.h5", "r+") as f:
        f["entry"].attrs["flight_path_m"] = "25.1"
    with pytest.warns(UserWarning):
        arm = workflow.nereids.load_nexus_histogram(str(tmp_path / "beam.h5"))
    assert arm._flight_paths == [("/entry", 25.1)]
    with h5py.File(tmp_path / "beam.h5", "r+") as f:
        f["entry"].attrs["flight_path_m"] = np.array([10.1], dtype=">f4")
        f["entry"].attrs["tof_offset_ns"] = [0.]
    with pytest.warns(UserWarning):
        arm = workflow.nereids.load_nexus_histogram(str(tmp_path / "beam.h5"))
    assert arm._flight_paths == [("/entry", float(np.float32(10.1)))]
    options = workflow._resolution_kwargs(tmp_path, None, {"flight_path_m": 10.1}, files={"file": float(np.float32(10.1))})
    assert options["flight_path_m"] == 10.1
    with pytest.raises(ValueError, match="flight paths"):
        workflow._resolution_kwargs(tmp_path, None, options, 10.10002)

    disabled = dict(kind="none", flight_path_m=10.)
    assert workflow._resolution_kwargs(tmp_path, disabled, {}) == {"family": "none"}
    assert workflow._resolution_kwargs(tmp_path, disabled, {}, 11.)["flight_path_m"] == 11.
    with pytest.raises(ValueError, match="data.flight_path_m"):
        workflow._resolution_kwargs(tmp_path, None, dict(calibration={}, flight_path_m=11.), files={"file": 10.})
    workflow._components({}, [dict(iron, z=None, a=None)], tmp_path)
    with pytest.MonkeyPatch.context() as patch:
        data_fe = workflow._components({}, [dict(iron, z=26, a=56)], tmp_path)[0]["isotopes"][0][0]
        patch.setattr(workflow.nereids, "load_endf", lambda z, a, library: data_fe)
        workflow._components({}, [dict(isotope="Fe56", z=26, a=56)], tmp_path)
        with pytest.raises(ValueError, match="Fe57"):
            workflow._components({}, [dict(isotope="Fe57", z=26, a=56)], tmp_path)
    for key in ("z", "a"):
        with pytest.raises(ValueError, match=f"Declared {key}="):
            workflow._components({}, [dict(iron, **{key: 1})], tmp_path)

    def manifest(data, fit, resolution="none"):
        path.write_text(json.dumps(dict(mode=mode, isotopes=[iron], resolution=resolution, data=data, fit=fit)))

    for resolution in ("none", dict(kind="gaussian", flight_path_m=10., delta_t_us=1., delta_l_m=.01)):
        manifest(data, fit, resolution)
        with pytest.warns(UserWarning):
            refuse(path, "Conflicting flight paths")
    pulse = dict(kind="gaussian", flight_path_m=10.3, delta_t_us=.1, delta_l_m=.01)
    manifest(data | dict(flight_path_m=10.2), fit, pulse)
    with pytest.warns(UserWarning):
        refuse(path, "Conflicting flight paths")
    manifest(data, fit | dict(flight_path_m=[10., 9., 11.]))
    with pytest.warns(UserWarning):
        refuse(path, "Conflicting flight paths")
    fit = fit | dict(calibration=None)
    pulse["flight_path_m"] = 10.300005
    for source in ("data", "fit"):
        for response in ("none", pulse):
            override = dict(flight_path_m=10.3)
            manifest(data | override if source == "data" else data, fit | override if source == "fit" else fit, response)
            with pytest.warns(UserWarning):
                validation = server.validate_resonance_dataset(str(path))
                run = server.process_resonance_dataset(str(path))
            assert validation["valid"] and run["success"], (validation, run)
            warning = run["results"]["warnings"][0]
            assert warning in validation["warnings"] and warning in run["validation_warnings"]
            assert all(k in warning for k in (source, "sample", "open beam", "10.0", "10.1", "Using 10.3 m"))
            assert run["results"]["provenance"]["geometry"]["flight_path_m"] == 10.3
    for kind in ("gaussian", "tabulated"):
        pulse = dict(kind=kind, flight_path_m=10.2, delta_t_us=1., delta_l_m=.01)
        manifest(data | dict(flight_path_m=10.3), dict(flight_path_m=10.4), pulse)
        with pytest.warns(UserWarning):
            error = refuse(path, "Conflicting flight paths")["errors"][0]
            assert server.process_resonance_dataset(str(path))["error"] == error
        assert all(k in error for k in ("sample", "open beam", "10.0", "10.1", "10.2", "10.3", "10.4"))
    with h5py.File(tmp_path / "beam.h5", "r+") as f:
        f["entry"].attrs["flight_path_m"] = 10.
