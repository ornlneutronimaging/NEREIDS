import json

import numpy as np
import pytest

from nereids.mcp import server, workflow


def check_lengths(tmp_path, path, mode, data, fit, iron, refuse):
    import h5py

    with h5py.File(tmp_path / "beam.h5", "r+") as f:
        f["entry"].attrs["flight_path_m"] = np.float32(10.1)
    with pytest.warns(UserWarning):
        arm = workflow.nereids.load_nexus_histogram(str(tmp_path / "beam.h5"))
    assert arm._flight_paths == [("/entry", float(np.float32(10.1)), True)]
    options = workflow._resolution_kwargs(tmp_path, None, {"flight_path_m": 10.1}, files={"file": np.float32(10.1)})
    assert options["flight_path_m"] == 10.1
    with pytest.raises(ValueError, match="flight paths"):
        workflow._resolution_kwargs(tmp_path, None, options, np.nextafter(10.1, 11.))

    def manifest(data, fit, resolution="none"):
        path.write_text(json.dumps(dict(mode=mode, isotopes=[iron], resolution=resolution, data=data, fit=fit)))

    for resolution in ("none", dict(kind="gaussian", flight_path_m=10., delta_t_us=1., delta_l_m=.01)):
        manifest(data, fit, resolution)
        with pytest.warns(UserWarning):
            refuse(path, "Conflicting flight paths")
    manifest(data | dict(flight_path_m=10.), fit, dict(kind="gaussian", flight_path_m=10.))
    with pytest.warns(UserWarning):
        refuse(path, "Conflicting flight paths")
    manifest(data, fit | dict(flight_path_m=[10., 9., 11.]))
    with pytest.warns(UserWarning):
        refuse(path, "Conflicting flight paths")
    for source in ("data", "fit"):
        override = dict(flight_path_m=10.3)
        manifest(data | override if source == "data" else data, fit | override if source == "fit" else fit)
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
