from pathlib import Path
import h5py
import numpy as np
import pytest

from nereids.mcp import workflow


def check_archive_names(tmp_path, iron):
    path = tmp_path / "paired.NPZ"
    with path.open("wb") as target:
        np.savez(target, sample_counts=np.full((4, 1, 1), 40), open_beam_counts=np.full((4, 1, 1), 100),
                 tof_edges_us=np.arange(100., 105.))
    data = dict(kind="counts", path=path.name, flight_path_m=10., delay_us=0., pc_ratio=1., detect_pixels=False)
    config = dict(data=data, resolution="none", isotopes=[iron], fit=dict(temperature_k=0.))
    manifest = {"frontmatter": {"analysis": config}}
    assert workflow._inputs(tmp_path, manifest, True)[3] == "counts"
    data["mask_path"] = "excluded.npy"
    with pytest.raises(ValueError, match="mask_path"):
        workflow._inputs(tmp_path, manifest, True)
    del data["mask_path"]
    spec = dict(iron["synthetic_resonance"], z=72, a=177, awr=176.)
    config["isotopes"] = [dict(iron, isotope=name, synthetic_resonance=spec) for name in ("Hf 177", "Hf-177")]
    with pytest.raises(ValueError, match="Hf_177"):
        workflow._inputs(tmp_path, manifest, True)


def check_nexus_masks(tmp_path, iron):
    check_archive_names(tmp_path, iron)
    meta = dict(kind="nexus", sample_path="s.h5", open_beam_path="o.h5", flight_path_m=10.,
                delay_us=0., pc_ratio=1., detect_pixels=False)
    fit = dict(fix_densities=True, temperature_k=0., normalization=[(1., .1, 2.), 0., 0.])
    config = dict(data=meta, fit=fit, resolution="none", isotopes=[iron])
    manifest = {"frontmatter": {"analysis": config}}
    for left, right in [(True, False), (False, True), (True, True)]:
        for name, counts, dead in [("s.h5", [40, 90], left), ("o.h5", [100, 100], right)]:
            with h5py.File(tmp_path / name, "w") as f:
                f["entry/histogram/counts"] = np.broadcast_to(np.array(counts)[None, None, :, None], (1, 1, 2, 4))
                axis = "entry/histogram/time_of_flight"
                sample = name == "s.h5"
                f[axis] = np.arange(102., 107.) * 1000 if sample else np.arange(100., 105.)
                f[axis].attrs["units"] = "ns" if sample else "us"
                if sample:
                    f["entry"].attrs["tof_offset_ns"] = 2000.
                f["entry/pixel_masks/dead"] = np.array([[0, dead]], dtype="uint8")
        if right and not left:
            meta["dead_pixels"] = [[False, "false"]]
            reject_mask(tmp_path, config, "data.dead_pixels", "[0][1]")
        meta["dead_pixels"] = None
        result = workflow._process_single_spectrum(tmp_path, manifest, tmp_path)
        assert result["normalization"][0] == pytest.approx(.4)
        used = result["inputs_used"]
        assert result["data_path"] is None and used["masked_pixels_on_detector"] == 1
        assert used["sample_tof_unit"] == "ns" and used["open_beam_tof_unit"] == "µs"
        assert used["sample_offset_us"] == 2. and used["open_beam_offset_us"] is None
        assert used["sample_tof_unit_override"] is None and used["open_beam_tof_unit_override"] is None
        meta["sample_tof_unit"] = "ns"
        assert workflow._inputs(tmp_path, manifest, False)[-1]["sample_tof_unit_override"] == "ns"
        del meta["sample_tof_unit"]
        meta["dead_pixels"] = [[False, False]]
        mapped = workflow._process_density_map(tmp_path, manifest, tmp_path, None)
        assert mapped["status_counts"]["masked"] == 1
        with np.load(mapped["output_npz"]) as archive:
            np.testing.assert_array_equal(archive["status"], [[1, 0]])


def check_roles(tmp_path, iron):
    fit = dict(fix_densities=True, temperature_k=0., normalization=[(1., .1, 2.), 0., 0.])
    meta = dict(kind="transmission_npz", path="input.txt")
    config = dict(data=meta, fit=fit, resolution="none", isotopes=[iron])
    manifest = {"frontmatter": {"analysis": config}}
    np.savetxt(tmp_path / "input.txt", [[52., .6, .01], [51., .75, .02], [50., 1., .01]])
    with pytest.warns(UserWarning, match="transmission_text"):
        result = workflow._process_single_spectrum(tmp_path, manifest, tmp_path)
    assert result["inputs_used"]["data_kind"] == "transmission_text"
    assert result["normalization"][0] == pytest.approx((4 * .6 + .75 + 4 * 1.) / 9)
    meta["kind"] = "transmission_text"
    for index, key in enumerate(("energy_column", "transmission_column", "uncertainty_column")):
        for value in (True, 1.9, -1, 3, "1.9", (index + 1) % 3):
            meta[key] = value
            with pytest.raises(ValueError, match="column"):
                workflow._inputs(tmp_path, manifest, False)
        meta[key] = str(index)
        parsed = workflow._inputs(tmp_path, manifest, False)
        assert parsed[-1][key] == index
        del meta[key]
    np.savez(tmp_path / "pair.npz", sample_counts=[40] * 4, open_beam_counts=[100] * 4,
             tof_edges_us=np.arange(100., 105.), pc_ratio=1.)
    meta.update(kind="counts", path="pair.npz", delay_us=0., flight_path_m=10., pc_ratio=1.)
    np.savez(tmp_path / "charges.npz", sample_counts=[40] * 4, open_beam_counts=[100] * 4,
             tof_edges_us=np.arange(100., 105.), proton_charge_sample=1., proton_charge_ob=3.)
    meta.update(path="charges.npz", proton_charge_sample=6.)
    del meta["pc_ratio"]
    args, *_, used = workflow._inputs(tmp_path, manifest, False)
    assert args[0].proton_charges == (6., 3.)
    assert used["proton_charge_sample_source"] == "data" and used["proton_charge_ob_source"] == "archive"
    for pair in ([2., 1.], (2., 1.)):
        fit["proton_charges"] = pair
        args, *_, used = workflow._inputs(tmp_path, manifest, False)
        assert args[0].proton_charges == (2., 1.)
        assert used["proton_charge_sample_source"] == used["proton_charge_ob_source"] == "fit"
    for pair in ([0., 1.], [True, 1.], [1., "2"], [1.], [1., 2., 3.], "12", [1., np.inf]):
        fit["proton_charges"] = pair
        with pytest.raises(ValueError, match="fit.proton_charges"):
            workflow._inputs(tmp_path, manifest, False)
    meta["path"] = "pair.npz"
    fit["proton_charges"] = [2., 1.]
    assert workflow._inputs(tmp_path, manifest, False)[0][0].proton_charges == (2., 1.)
    del fit["proton_charges"]
    del meta["proton_charge_sample"]
    meta.update(path="pair.npz", pc_ratio=1.)
    meta["open_beam_key"] = "sample_counts"
    with pytest.raises(ValueError, match="distinct"):
        workflow._inputs(tmp_path, manifest, False)
    del meta["open_beam_key"]
    for field, key in [(fit, "c"), (meta, "pc_ratio")]:
        field[key] = 2.
        with pytest.raises(ValueError, match="pc_ratio"):
            workflow._inputs(tmp_path, manifest, False)
        field[key] = 1.
    assert workflow._process_single_spectrum(tmp_path, manifest, tmp_path)["normalization"][0] == pytest.approx(.4)


def check_exclusions(tmp_path, iron):
    import json
    from pathlib import Path
    from nereids.mcp import server

    cube = np.broadcast_to(np.array([.2, .8, .8, .8])[:, None, None], (4, 1, 2))
    np.savez(tmp_path / "excluded.npz", transmission=cube, uncertainty=np.ones_like(cube),
             energies_ev=[53., 52., 51., 50.])
    fit = dict(fix_densities=True, temperature_k=0., normalization=[(1., .1, 2.), 0., 0.])
    config = dict(mode="density_map", fit=fit, isotopes=[iron], resolution="none",
                  data=dict(kind="transmission", path="excluded.npz"))
    path = tmp_path / "analysis.json"
    check_boolean_inputs(tmp_path, config, cube)
    fit["keep_map_spectra"] = "false"
    path.write_text(json.dumps(config))
    assert "Boolean" in server.process_resonance_dataset(str(path))["error"]
    fit["keep_map_spectra"] = True
    hashes = set()
    for col in [0, 1]:
        excluded = np.zeros_like(cube, dtype=bool)
        excluded[0, 0, col] = True
        fit["excluded"] = excluded.tolist()
        path.write_text(json.dumps(config))
        dry = server.validate_resonance_dataset(str(path))
        run = server.process_resonance_dataset(str(path))
        mapped = run["results"]
        used = mapped["inputs_used"]
        assert used["keep_map_spectra"] is False
        record = used["pixel_exclusions"]
        hashes.add(record["sha256"])
        saved = json.loads(Path(run["summary_json"]).read_text())["results"]
        assert record == dry["inputs_used"]["pixel_exclusions"] == saved["inputs_used"]["pixel_exclusions"]
        assert record["shape"] == [4, 1, 2] and record["count"] == 1
        with np.load(mapped["output_npz"]) as archive:
            np.testing.assert_array_equal(archive[record["npz_key"]], excluded)
            np.testing.assert_allclose(archive["normalization_map"][0, 0, [col, 1 - col]], [.8, .65])
            assert "expected_open" not in archive
    assert len(hashes) == 2
    check_failed_starts(tmp_path, iron)


def check_nexus_flight_path(tmp_path, monkeypatch, IRON):
    from types import SimpleNamespace
    from nereids.mcp import workflow
    data = SimpleNamespace(counts=np.ones((1, 1, 1)), tof_edges_us=[1., 2.], flight_path_m=None,
                           time_unit="ns", applied_offset_us=None)
    units = []
    def load(path, *, multi_angle_mode, tof_unit):
        units.append((Path(path).name, tof_unit))
        return data
    monkeypatch.setattr(workflow.nereids, "load_nexus_histogram", load)
    manifest = {"frontmatter": {"analysis": {"isotopes": [IRON], "data": {
        "sample_tof_unit": "ns", "open_beam_tof_unit": "us",
        "kind": "nexus", "sample_path": "sample.h5", "open_beam_path": "beam.h5"}}}}
    with pytest.raises(ValueError, match="flight_path_m"):
        workflow._process_density_map(tmp_path, manifest, None, None)
    assert units == [("sample.h5", "ns"), ("beam.h5", "us")]
    meta = manifest["frontmatter"]["analysis"]["data"]
    for key, value in [("beam_tof_unit", "ns"), ("sample_tof_unit", "ticks")]:
        meta[key] = value
        with pytest.raises(ValueError, match=key):
            workflow._process_density_map(tmp_path, manifest, None, None)
        del meta[key]
    assert len(units) == 2


def check_count_window(root, iron):
    edges = np.arange(100., 105.)
    sample, beam = [40, 12, 14, 10], [10, 9, 6, 5]
    np.savez(root / "window.npz", sample_counts=sample, open_beam_counts=beam,
             tof_edges_us=edges, proton_charge_sample=6., proton_charge_ob=3.)
    data = dict(path="window.npz", flight_path_m=10., delay_us=0.)
    fit = dict(fix_densities=True, temperature_k=0., normalization=[(1., .01, 3.), 0., 0.])
    manifest = {"frontmatter": {"analysis": dict(isotopes=[iron], resolution="none", fit=fit, data=data)}}
    for hole in (False, True):
        data["path"] = "window.npz"
        fit.update(fit_energy_range=[48., 51.], excluded=[False, False, hole, False])
        limited = workflow._process_single_spectrum(root, manifest, root / "limited")
        assert limited["normalization"][0] == pytest.approx(22 / 28 if hole else 36 / 40)
        with np.load(limited["output_npz"]) as saved:
            for key, values in [("tof_edges_us", edges), ("sample_counts", sample), ("open_beam_counts", beam),
                                ("fit_excluded", [True, False, hole, False])]:
                np.testing.assert_array_equal(saved[key], values)
            assert saved["transmission"][0] == 2. and saved["exposure_source"] == "charges"
            assert saved["proton_charge_sample"] == 6. and saved["proton_charge_ob"] == 3.
        del fit["excluded"], fit["fit_energy_range"]
        data["path"] = limited["output_npz"]
        wider = workflow._process_single_spectrum(root, manifest, root / "wider")
        assert wider["normalization"][0] == pytest.approx(76 / 60)

def reject_mask(root, config, key, index):
    import json
    from nereids.mcp import server
    path = root / "analysis.json"
    path.write_text(json.dumps({"mode": "single_spectrum", **config}))
    validation = server.validate_resonance_dataset(str(path))
    dry = server.process_resonance_dataset(str(path), dry_run=True)
    run = server.process_resonance_dataset(str(path))
    assert not validation["valid"] and not dry["success"] and not run["success"]
    assert validation["errors"] == dry["validation"]["errors"] == [run["error"]]
    assert key in run["error"] and index in run["error"], run["error"]


def check_boolean_inputs(root, config, cube):
    from nereids import analysis as a
    from nereids._adapters import prepare
    for mode in ("density_map", "single_spectrum"):
        config["mode"] = mode
        config["data"]["dead_pixels"] = [[False, "false"]]
        reject_mask(root, config, "data.dead_pixels", "[0][1]")
        del config["data"]["dead_pixels"]
        spatial = mode == "density_map"
        config["fit"]["excluded"] = [[["false", False]]] * 4 if spatial else ["false"] + [False] * 3
        reject_mask(root, config, "fit.excluded", "[0][0][0]" if spatial else "[0]")
        del config["fit"]["excluded"]
    config["mode"] = "density_map"
    manifest = {"frontmatter": {"analysis": config}}
    args = workflow._inputs(root, manifest, True)[0]
    data, _, isotopes, settings = args[:4]
    settings.spectrum.excluded = ["false", False, False, False]
    with pytest.raises(a.AnalysisError, match=r"excluded\[0\]"):
        a.fit(data, a.Selection.pixel(0, 0), isotopes, settings)
    axis = [53., 52., 51., 50.]
    for bad in ["false", 0, 1., None]:
        for field in ("pixel_mask", "detected_pixels"):
            with pytest.raises(a.AnalysisError, match=field + r"\[0\]\[1\]"):
                a.Dataset(cube, energies_ev=axis, unweighted=True, **{field: [[False, bad]]})
        for mode, mask in [("fit", [bad] * 4), ("map", [[[bad, False]]] * 4)]:
            with pytest.raises(a.AnalysisError, match=r"excluded\[0\]"):
                prepare(mode, "transmission", cube, None, None, excluded=mask)
    for mask in ([[False, np.bool_(True)]], np.array([[False, True]])):
        data = a.Dataset(cube, energies_ev=axis, unweighted=True, pixel_mask=mask)
        np.testing.assert_array_equal(data.pixel_mask, [[False, True]])

def check_failed_starts(root, iron):
    from nereids._adapters import legacy_map
    from nereids.analysis import map as fit_map
    fit = dict(fit_temperature=True, temperature_k=400., temperature_bounds=[100., 600.],
               normalization=[(1., .001, 4.), 0., 0.], max_iter=1)
    config = dict(mode="density_map", fit=fit, isotopes=[dict(iron, initial_density=.002)], resolution="none",
                  data=dict(kind="transmission", path="stops.npz"))
    manifest = {"frontmatter": {"analysis": config}}
    values = np.full((16, 1, 2), .65)
    sigma = np.full_like(values, .01)
    sigma[7, 0, 1] = 0.
    np.savez(root / "stops.npz", transmission=values, uncertainty=sigma, energies_ev=np.linspace(53., 47., 16))
    args = workflow._inputs(root, manifest, True)[0]
    mapped = legacy_map(fit_map(*args), False, args[0])
    result = workflow._process_density_map(root, manifest, root, None)
    with np.load(result["output_npz"]) as archive:
        assert mapped.errors[0, 1].count("bin 8") == 2, mapped.errors
        for col in [0, 1]:
            detail = mapped.error_details[0, col]
            assert "First start" in detail and "Second start" in detail
            assert archive["fit_errors"][0, col] == mapped.errors[0, col]
            assert archive["fit_error_details"][0, col] == detail
            assert result["fit_failures"][col] == dict(row=0, column=col, summary=mapped.errors[0, col], detail=detail)
        assert mapped.errors[0, 0] != mapped.error_details[0, 0]
