import json

import numpy as np

from nereids.mcp import server


def check_validation(tmp_path, manifest, iron):
    np.savez(tmp_path / "crop.npz", sample_counts=np.full((4000, 1, 4), 50),
             open_beam_counts=np.full((4000, 1, 4), 100), tof_edges_us=np.arange(100., 4101.))
    brief = server.validate_resonance_dataset(str(manifest))
    assert brief["valid"] and len(json.dumps(brief)) < 16000
    full = server.process_resonance_dataset(str(manifest), dry_run=True, details=True)["validation"]
    assert full["valid"] and 4000 in brief["omitted_arrays"].values()
    for path, length in brief["omitted_arrays"].items():
        value = full
        for key in path.split("."):
            value = value[key]
        assert len(value) == length

    def process(mode, data, fit):
        config = dict(mode=mode, isotopes=[iron], fit=fit, data=data, resolution="none")
        manifest.write_text("---\n" + json.dumps({"tool": "nereids", "analysis": config}) + "\n---\n")
        run = server.process_resonance_dataset(str(manifest))
        assert run["success"], run
        return run

    np.savez(tmp_path / "single.npz", sample_counts=[500000000, 1500000016],
             open_beam_counts=[1000000000] * 2, tof_edges_us=[100., 101., 102.])
    data = dict(kind="counts", path="single.npz", flight_path_m=10., delay_us=0., pc_ratio=1.)
    run = process("single_spectrum", data, dict(fix_densities=True, temperature_k=293.6))
    assert any("round-off" in message for message in run["warnings"]), run["warnings"]

    values = np.full((3, 2, 2), .8)
    values[1] = .7
    fit = dict(fix_densities=True, temperature_k=0., normalization=[(1., .1, 2.), 0., 0.])
    data = dict(kind="transmission", path="values.npz", flight_path_m=10.)
    for mode in ("density_map", "single_spectrum"):
        np.savez(tmp_path / "values.npz", transmission=values, energies_ev=[52., 51., 50.],
                 uncertainty=np.full(values.shape, .01))
        if mode == "density_map":
            run = process(mode, data, dict(fit, region_mask=[[True, True], [True, True]]))
            assert any("averages pixel transmissions" in message for message in run["warnings"])
            values[0, 0, 1] = np.nan
        else:
            run = process(mode, dict(data, roi=dict(x=1, width=1)), fit)
            assert run["results"]["inputs_used"]["pixels_averaged"] == [1, 2, 2]
