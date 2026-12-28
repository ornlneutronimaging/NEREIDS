import json

import numpy as np
import pytest

from nereids.mcp import server


def check_values(root, iron):
    path = root / "analysis.json"
    data = dict(kind="counts", path="duplicate.npz", flight_path_m=10., delay_us=0., pc_ratio=1.)
    fit = dict(temperature_k=0., fix_densities=True)
    edges = [100., 101., 102., 103.]
    base = dict(data=data, fit=fit, isotopes=[iron], resolution="none", mode="single_spectrum")
    arrays = dict(sample_counts=[80]*3, open_beam_counts=[100]*3, tof_edges_us=edges)
    np.savez(root / data["path"], **arrays)

    def check(manifest, *conflicts):
        path.write_text(json.dumps(manifest))
        report = server.validate_resonance_dataset(str(path))
        dry = server.process_resonance_dataset(str(path), dry_run=True)
        run = server.process_resonance_dataset(str(path))
        assert report == dry["validation"]
        if conflicts:
            assert not report["valid"] and not run["success"], (report, run)
            assert all(key in run["error"] for key in conflicts), run["error"]
            return
        assert report["valid"] and run["success"], (report, run)
        assert report["termination"] == run["results"]["termination"]
        assert report["warnings"] == run["validation_warnings"]
        return report["warnings"]

    for value in (None, [], 3):
        (root / "scale.json").write_text(json.dumps(value))
        check(dict(base, fit=dict(fit, calibration="scale.json")), "scale.json", "object")
    same = dict(fit, isotopes=[iron], c=1., t0_us=0., bin_edges_us=edges)
    check(dict(base, input=data, fit=same, fitting=same))
    check(dict(base, fit=dict(fit, detect_pixels=None, calibration=None, t0_us=None), groups=None))
    assert not any("NPZ" in w for w in check(dict(base, fit=dict(fit, c=1.0000001))))
    unused = dict(base, memo="test", data=dict(data, dealy_us=.1), resolution=dict(kind="none", flight_pat_m=11.))
    notes = check(unused)
    assert [w for w in notes if w.startswith("Not used")] == ["Not used: data.dealy_us, memo, resolution.flight_pat_m"]
    check(dict(base, fit=dict(fit, t0_us=.5)), "delay_us", "t0_us", "0.5")
    check(dict(base, data=dict(data, delay_us=1000.), fit=dict(fit, t0_us=1000.0005)), "delay_us", "t0_us")
    check(dict(base, fit=dict(fit, c=2.)), "pc_ratio", "fit.c")
    check(dict(base, data=dict(data, detect_pixels=True), fit=dict(fit, detect_pixels=False)),
          "data.detect_pixels", "fit.detect_pixels")
    check(dict(base, data=dict(data, bin_edges_us=edges), fit=dict(fit, bin_edges_us=[1, 2, 3, 4])),
          "data.bin_edges_us", "fit.bin_edges_us")
    check(dict(base, fitting=dict(fit, temperature_k=300.)), "fit", "fitting")
    check(dict(base, isotopes=[dict(iron, density=.1)]), "initial_density", "density")
    check(dict(base, isotopes=[dict(iron, endf_file="ignored")]), "synthetic_resonance", "endf_file")

    np.savez(root / data["path"], **arrays, delay_us=.5, pc_ratio=2., dead_pixels=[[True]])
    recorded = dict(kind="counts", path=data["path"], flight_path_m=10., dead_pixels=[[False]])
    check(dict(base, data=recorded))
    corrected = dict(data, dead_pixels=[[False]], proton_charge_sample=6., proton_charge_ob=2.)
    notes = " ".join(check(dict(base, data=corrected)))
    assert all(k in notes for k in ("NPZ.delay_us", "NPZ.pc_ratio", "charge ratio", "archive mask"))
    np.savez(root / data["path"], transmission=[.8]*3, energies_ev=[51., 50., 49.])
    points = dict(kind="transmission", path=data["path"], unweighted=True)
    check(dict(base, data=points, fit=dict(fit, unweighted=False)), "data.unweighted", "fit.unweighted")
    np.savetxt(root / "grid.txt", [51., 50., 47.])
    check(dict(base, data=dict(points, energy_grid="grid.txt")), "energies_ev", "energy_grid.path")

    np.savez(root / data["path"], transmission=[.8]*3, energies_ev=[52., 51., 50.], uncertainty=[.01, .01, np.inf])
    check(dict(base, data=dict(points, unweighted=False)))
    result = server.process_resonance_dataset(str(path))["results"]
    assert result["energy_range_ev"] == [51., 52.]


def check_reference(tool, args, config, iron, expected):
    for value in (None, "0.001", False, np.inf):
        with pytest.raises(ValueError, match="initial_density.*density"):
            tool(*args, [dict(iron, initial_density=value)], config)
        group = dict(name="Fe", members=[dict(iron, fraction=1.)], density=value)
        with pytest.raises(ValueError, match="initial_density.*density"):
            tool(*args, [], dict(config, groups=[group]))
    alias = dict(iron, initial_density=None, density=.00015)
    assert tool(*args, [alias], config) == expected
    zero = dict(iron, isotope="Fe-57")
    mixture = tool(*args, [alias, zero], config)
    assert mixture == tool(*args, [alias, dict(zero, initial_density=None, density=0)], config)
