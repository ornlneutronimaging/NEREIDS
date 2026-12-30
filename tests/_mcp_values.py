import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from nereids.mcp import server, workflow


def check_values(root, iron):
    check_library(root, iron)
    check_axis(root, iron)
    check_arms(root, iron)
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

    path.write_text(json.dumps(base))
    hot = root / "analysis_hot.json"
    hot.write_text(json.dumps(dict(base, fit=dict(fit, temperature_k=900.))))
    markdown = root / "smcp_manifest.md"
    markdown.write_text("---\n" + hot.read_text() + "\n---\n")
    for requested, chosen, temperature in [(hot, hot, 900.), (root, markdown, 900.), (path, path, 0.)]:
        name = str(requested)
        assert server.extract_resonance_manifest(name)["manifest_path"] == str(chosen)
        assert server.validate_resonance_dataset(name)["manifest_path"] == str(chosen)
        assert server.process_resonance_dataset(name, dry_run=True)["validation"]["manifest_path"] == str(chosen)
        run = server.process_resonance_dataset(name)
        assert run["success"] and run["manifest_path"] == str(chosen)
        assert run["results"]["temperature_k"] == temperature
    for file, error in [(root / "missing.json", "missing.json"), (root / data["path"], "manifest file or")]:
        with pytest.raises((ValueError, FileNotFoundError), match=error):
            server.extract_resonance_manifest(str(file))
        assert error in server.validate_resonance_dataset(str(file))["errors"][0]
        assert error in server.process_resonance_dataset(str(file))["error"]

    other = root / "shared"
    other.mkdir()
    template = other / "template.json"
    template.write_text(json.dumps(base))
    path.unlink()
    try:
        path.symlink_to(template)
    except OSError:  # Windows may require privileges to create a link.
        path.write_text(template.read_text())
    markdown.unlink()
    discovered = server.extract_resonance_manifest(str(root))["manifest_path"]
    run = server.process_resonance_dataset(discovered)
    assert run["success"] and Path(run["manifest_path"]) == path and Path(run["fit_dir"]).parent == root / "output"
    path.unlink()
    for duplicate in ('{"fit":{"baseline":false,"baseline":true}}', 'baseline: false\nbaseline: true'):
        markdown.write_text("---\n" + duplicate + "\n---\n")
        with pytest.raises(ValueError, match="Duplicate.*baseline"):
            server.extract_resonance_manifest(str(markdown))
    for value in (None, [], 3):
        (root / "scale.json").write_text(json.dumps(value))
        check(dict(base, fit=dict(fit, calibration="scale.json")), "scale.json", "object")
    same = dict(fit, isotopes=[iron], c=1., t0_us=0., bin_edges_us=edges)
    assert not check(dict(base, input=data, fit=same, fitting=same))
    check(dict(base, fit=dict(fit, detect_pixels=None, calibration=None, t0_us=None), groups=None))
    for key in ("detect_pixels", "unweighted"):
        check(dict(base, data=dict(data, **{key: "false"})), key, "true or false")
    for key in ("fit_temperature", "fix_densities", "baseline", "fit_b0", "fit_b1", "fit_b2",
                "fit_energy_scale", "uniform_flux", "keep_map_spectra", "density_free"):
        check(dict(base, fit=dict(fit, **{key: ["false"] if key == "density_free" else "false"})),
              key, "true or false")
    assert "dry_run" in server.process_resonance_dataset(str(path), dry_run="false")["error"]
    check(dict(base, fit=dict(fit, fix_densities={"value": False})), "fix_densities", "true or false")
    check(dict(base, fit=dict(fit, fit_temperature={"bounds": [250, 280]})), "fit_temperature", "true or false")
    assert check(dict(base, data=dict(data, sample_path={"path": "missing.nxs"}))) == ["Not used: data.sample_path"]
    assert check(dict(base, isotopes=[dict(iron, densty=None, a=None)])) == ["Not used: isotopes[0].densty"]
    assert not check(dict(base, isotopes=[dict(iron, name="Fe-56")]))
    check(dict(base, fit=dict(fit, density_bounds=[{"lower": 0, "uper": 1}])), "density_bounds", "uper")
    assert not check(dict(base, data=dict(data, pc_ratio="1e0")))
    check(dict(base, data=dict(data, pc_ratio="bad")), "pc_ratio")
    for key, value in (("baseline", True), ("fit_b0", True), ("b1_init", .2), ("b2_bounds", [-1., 1.])):
        check(dict(base, fit=dict(fit, normalization=[1., 0., 0.], **{key: value})), key, "normalization")
    unused_bounds = dict(fit, density_bounds=[[0., 1.]], temperature_bounds=[0., 900.])
    assert check(dict(base, fit=unused_bounds)) == ["Not used: fit.density_bounds, fit.temperature_bounds"]
    assert check(dict(base, data=dict(data, energy_grid={"start_ev": 20.}, energies_ev=[3., 2., 1.]))) == [
        "Not used: data.energies_ev, data.energy_grid"]
    synthetic = dict(iron["synthetic_resonance"], z=26, a=56)
    for label in ("iron foil", "56Fe"):
        assert not check(dict(base, isotopes=[dict(name=label, synthetic_resonance=synthetic)]))
    for wrong in ("Fe-57", "57Fe", "Fe57"):
        check(dict(base, isotopes=[dict(iron, name=wrong)]), wrong, "Fe-56")
    synthetic["resonance"] = synthetic["resonances"][0]
    assert not check(dict(base, isotopes=[dict(iron, synthetic_resonance=synthetic)]))
    synthetic["resonance"] = [51., .5, .15, .8]
    check(dict(base, isotopes=[dict(iron, synthetic_resonance=synthetic)]), "resonance", "resonances")
    for axis in ("x", "y"):
        with pytest.raises(ValueError, match=axis + "0"):
            workflow.detector_selection((3, 2, 2), {axis: 1, axis + "0": 0}, None)
    assert not any("NPZ" in w for w in check(dict(base, fit=dict(fit, c=1.0000001))))
    unused = dict(base, memo="test", data=dict(data, dealy_us=.1), resolution=dict(kind="none", flight_pat_m=11.))
    notes = check(unused)
    assert [w for w in notes if w.startswith("Not used")] == ["Not used: data.dealy_us, memo, resolution.flight_pat_m"]
    spec = dict(iron["synthetic_resonance"], target_spn=2.5)
    entry = dict(isotope="Fe-56", densty=.0002, libary="jendl5", synthetic_resonance=spec)
    assert check(dict(base, isotopes=[entry])) == [
        "Not used: isotopes[0].densty, isotopes[0].libary, isotopes[0].synthetic_resonance.target_spn"]
    group = dict(name="Fe", members=[dict(iron, fraction=1.)], density=.0002, library="jendl5")
    assert check(dict(base, isotopes=[], groups=[group])) == [
        "Not used: groups[0].library, groups[0].members[0].initial_density"]
    scale = dict(t0_us=0., flight_path_m=10., gaussian=[0., 0., 0.], covariance_roles=[],
                 active_bounds=[], values=[], covariance=[], delay_us=1.)
    (root / "scale.json").write_text(json.dumps(scale))
    for record in (scale, "scale.json"):
        options = dict(fit, calibration=record, fit_energy_range=dict(min_ev=1., max_ev=200., emin=2.))
        assert check(dict(base, fit=options, resolution=None)) == [
            "Not used: fit.calibration.delay_us, fit.fit_energy_range.emin"]
    np.savetxt(root / "points.txt", [[52., .9, .01], [51., .2, .01], [50., .6, .01]])
    text = dict(path="points.txt", mask_key="missing", edges_key="missing", detect_pixels=True,
                energy_grid=dict(star_ev=52.))
    notes = check(dict(base, data=text, name="demo", physics="neutron-resonance"))
    assert notes == ["Not used: data.detect_pixels, data.edges_key, data.energy_grid.star_ev, data.mask_key"]
    assert check(dict(base, data=dict(path="points.txt", energy_grid=dict(start_ev=40.)))) == [
        "Not used: data.energy_grid.start_ev"]
    np.savez(root / "axis.npz", transmission=[.8]*3)
    check(dict(base, data=dict(kind="transmission", path="axis.npz", unweighted=True, energy_min_ev=40.,
                               energy_grid=dict(start_ev=45., stop_ev=55.))), "energy_min_ev", "start_ev")
    check(dict(base, fit=dict(fit, t0_us=.5)), "delay_us", "t0_us", "0.5")
    check(dict(base, data=dict(data, delay_us=1000.), fit=dict(fit, t0_us=1000.0005)), "delay_us", "t0_us")
    check(dict(base, fit=dict(fit, c=2.)), "pc_ratio", "fit.c")
    check(dict(base, fit=dict(fit, proton_charges="12")), "proton charges")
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
    np.savez(root / data["path"], **arrays, delay_us=[1., 2.], pc_ratio="bad", dead_pixels=[2])
    notes = check(dict(base, data=dict(data, dead_pixels=[[False]])))
    assert sum("Discarded" in w for w in notes) == 3
    check(base, "pixel mask")
    check(dict(base, data=dict(data, pc_ratio=None)), "pc_ratio")
    check(dict(base, data=dict(data, delay_us=None)), "delay_us")
    points = dict(kind="transmission", path=data["path"], unweighted=True)
    np.savez(root / data["path"], transmission=[.8]*3, energies_ev=[51., 50., 49.], unweighted=1)
    check(dict(base, data=dict(kind="transmission", path=data["path"])), "unweighted", "true or false")
    np.savez(root / data["path"], transmission=[.8]*3, energies_ev=[51., 50., 49.])
    check(dict(base, data=points, fit=dict(fit, unweighted=False)), "data.unweighted", "fit.unweighted")
    np.savetxt(root / "grid.txt", [51., 50., 47.])
    check(dict(base, data=dict(points, energy_grid="grid.txt")), "energies_ev", "energy_grid.path")

    np.savez(root / data["path"], **arrays, delay_us=[1., 2.], pc_ratio="bad", dead_pixels=[2])
    notes = check(dict(base, data=dict(data, dead_pixels=[[False]])))
    assert sum("Discarded" in w for w in notes) == 3
    check(base, "pixel mask")
    check(dict(base, data=dict(data, pc_ratio=None)), "pc_ratio")
    check(dict(base, data=dict(data, delay_us=None)), "delay_us")
    np.savez(root / data["path"], transmission=[.8]*3, energies_ev=[52., 51., 50.], uncertainty=[.01, .01, np.inf])
    check(dict(base, data=dict(points, unweighted=False)))
    result = server.process_resonance_dataset(str(path))["results"]
    assert result["energy_range_ev"] == [51., 52.]


def check_reference(tool, args, config, iron, expected):
    if tool is server.calibrate_counts:
        with pytest.raises(server.nereids.AnalysisError, match="proton charges"):
            tool(*args, [dict(iron, initial_density=.00015)], dict(config, proton_charges="12"))
    for value in (None, "0.001", False, np.inf):
        with pytest.raises(ValueError, match="initial_density.*density"):
            tool(*args, [dict(iron, initial_density=value)], config)
        group = dict(name="Fe", members=[dict(iron, fraction=1.)], density=value)
        with pytest.raises(ValueError, match="initial_density.*density"):
            tool(*args, [], dict(config, groups=[group]))
    with pytest.raises(server.nereids.AnalysisError, match="positive total density"):
        tool(*args, [iron], config)
    alias = dict(iron, initial_density=None, density=.00015)
    with pytest.raises(ValueError, match="fit_temperature.*true or false"):
        tool(*args, [alias], dict(config, fit_temperature="false"))
    with pytest.raises(ValueError, match="baseline.*true or false"):
        tool(*args, [alias], dict(config, baseline={"fit_b1": False}))
    with pytest.raises(ValueError, match="densty"):
        tool(*args, [dict(alias, densty=None)], config)
    assert tool(*args, [dict(alias, name="Fe-56")], config) == expected
    tool(*args, [alias], dict(config, selection={"Region": [[0, 1, 0, 1]]}))
    for time in (1., [1., 0., 2.]):
        with pytest.raises(ValueError, match="nominal_time.*t0_us"):
            tool(*args, [alias], dict(config, nominal_time=0., t0_us=time))
    assert tool(*args, [alias], dict(config, nominal_time=0.)) == expected
    assert tool(*args, [alias], config) == expected
    group = dict(name="Fe", members=[dict(alias, fraction=1.)], density=.00015)
    result = tool(*args, [], dict(config, groups=[group]))
    assert "Not used: config.groups[0].members[0].density" in result["fit_statistics"]["warnings"]
    with pytest.raises(ValueError, match=r"isotopes\[0\].densty"):
        tool(*args, [dict(alias, densty=1.)], config)
    with pytest.raises(ValueError, match="config.resolution.delta_e_usx"):
        tool(*args, [alias], dict(config, resolution=dict(kind="none", delta_e_usx=.5)))
    rect = dict(y_start=0, y_end=1, x_start=0, x_end=1, width=1)
    with pytest.raises(ValueError, match=r"config.selection.Region\[0\].width"):
        tool(*args, [alias], dict(config, selection={"Region": [rect]}))
    zero = dict(iron, isotope="Fe-57")
    mixture = tool(*args, [alias, zero], config)
    assert mixture == tool(*args, [alias, dict(zero, initial_density=None, density=0)], config)


def check_library(root, iron):
    with pytest.raises(ValueError, match=r"Ag-108 .*JENDL-5.*ENDF/B-VIII.1"):
        server.load_endf("Ag-108")
    with pytest.raises(ValueError, match=r"Ag-108 .*JENDL-5.*ENDF/B-VIII.1"):
        workflow._components({}, ["Ag-108"], root)
    fe = workflow._components({}, [iron], root)[0]["isotopes"][0][0]
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(server._registry, "Fe-56", fe)
        with pytest.raises(ValueError, match=r"isotopes\[0\].temperature_k"):
            server.forward_model([dict(isotope="Fe-56", thickness=.001, temperature_k=300.)], resolution="none")
        with pytest.raises(ValueError, match="resolution.delta_t_us"):
            server.compute_transmission("Fe-56", .001, resolution=dict(kind="none", delta_t_us=.1))
    loader = Mock(return_value=fe)
    np.savez(root / "point.npz", energies_ev=[52., 51., 50.], transmission=[.9, .2, .6])
    data = dict(kind="transmission", path="point.npz", unweighted=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(workflow.nereids, "load_endf", loader)
        for library, label in [(None, "jeff3.3"), ("endf8.1", None), ("endf8.1", "endf8.1"), ("endf8.1", "jeff3.3")]:
            config = dict(data=data, isotopes=["Fe-56"])
            if library:
                config["library"] = library
            if label:
                config["endf_library"] = label
            loader.reset_mock()
            workflow._inputs(root, {"frontmatter": config}, False)
            loader.assert_called_once_with(26, 56, library=library)


def check_axis(root, iron):
    data = dict(kind="transmission", path="axis.npz", unweighted=True, energy_min_ev=45., energy_max_ev=55.,
                flight_path_m=10., delay_us=0.)

    def read():
        config = dict(data=data, isotopes=[iron])
        notes = {"overrides": []}
        args, *_ = workflow._inputs(root, {"frontmatter": config}, False, notes=notes)
        if "energy_grid" in data or "energies_ev" in data:
            assert "file.energies_ev" in notes["overrides"][0]
        return list(zip(args[0].axis.values, args[0].values.ravel(), strict=True))

    np.savez(root / "axis.npz", transmission=[.9, .2, .6])
    assert read() == [(45., .9), (50., .2), (55., .6)]
    np.savez(root / "axis.npz", energies_ev=[52., 51., 50.], transmission=[.9, .2, .6])
    assert read() == [(52., .9), (51., .2), (50., .6)]
    for key, correction, reverse in [
        ("energy_grid", dict(start_ev=55., stop_ev=45.), dict(start_ev=45., stop_ev=55.)),
        ("energies_ev", [55., 50., 45.], [45., 50., 55.]),
    ]:
        data[key] = correction
        assert read() == [(55., .9), (50., .2), (45., .6)]
        data[key] = reverse
        with pytest.raises(ValueError, match="same order"):
            read()
        del data[key]
    np.savez(root / "axis.npz", tof_edges_us=[98., 99., 100., 101.], transmission=[.9, .2, .6])
    args, *_ = workflow._inputs(root, {"frontmatter": dict(data=data, isotopes=[iron])}, False)
    np.testing.assert_array_equal(args[0].axis.values, [98., 99., 100., 101.])
    raw = np.arange(4, dtype=np.float64) + 98.1
    np.savez(root / "axis.npz", raw_edges=raw, tof_edges_us=raw + 1, bin_edges_us=raw.astype(np.float32),
             transmission=[.9, .2, .6])
    config = {"frontmatter": dict(data=data, isotopes=[iron])}
    with pytest.raises(ValueError, match="tof_edges_us.*bin_edges_us"):
        workflow._inputs(root, config, False)
    data["edges_key"] = "raw_edges"
    args, *_ = workflow._inputs(root, config, False)
    np.testing.assert_array_equal(args[0].axis.values, raw)


def check_arms(root, iron):
    def load(path, **kwargs):
        edges = [98., 99., 100.] if Path(path).name == "sample" else [98., 99.5, 100.]
        return SimpleNamespace(counts=np.ones((2, 1, 1)), dead_pixels=None, tof_edges_us=edges,
                               flight_path_m=10., _flight_paths=[], time_note=None)

    data = dict(kind="nexus", sample_path="sample", open_beam_path="beam", flight_path_m=10.,
                delay_us=0., pc_ratio=1., bin_edges_us=[98., 99., 100.])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(workflow.nereids, "load_nexus_histogram", load)
        manifest = {"frontmatter": dict(data=data, isotopes=[iron])}
        with pytest.raises(ValueError, match="edges must match"):
            workflow._inputs(root, manifest, False)
        data.update(open_beam_path="sample", bin_edges_us=[98., 99.25, 100.])
        notes = {"overrides": [], "time": []}
        args, *_ = workflow._inputs(root, manifest, False, notes=notes)
        np.testing.assert_array_equal(args[0].axis.values, data["bin_edges_us"])
        assert "NeXus edges" in notes["overrides"][0]
