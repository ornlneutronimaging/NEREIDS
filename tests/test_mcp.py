import json
import warnings
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastmcp")
from nereids.mcp import server
from scripts.reference_flight import time_at


IRON = {"isotope": "Fe-56", "initial_density": 0., "synthetic_resonance": {
    "awr": 55., "scattering_radius": 1e-5, "formalism": "slbw", "resonances": [[50., .5, .15, .8]]}}


@pytest.mark.parametrize("cases, mode, failure", [
    pytest.param(("counts", "transmission", "counts_map", "transmission_map"),
                 "single_spectrum", "fit", id="accepted"),
    pytest.param(("missing_edges", "bad_edges", "mismatched_axis", "invalid_sigma",
                  "negative_counts", "no_counts"), "density_map", "archive", id="rejected_data"),
    pytest.param(("unknown_option", "missing_file", "bad_mode", "output_file"),
                 "single_spectrum", "summary", id="rejected_manifest"),
])
def test_manifest_validation_matches_execution(tmp_path, cases, mode, failure, monkeypatch):
    from _mcp_publication import check_publication
    check_publication(tmp_path / "results", mode, failure, monkeypatch, IRON)
    for case in cases:
        directory = tmp_path / case
        directory.mkdir()
        _check_manifest(directory, case, monkeypatch)

    if "bad_edges" in cases:
        _check_dry_choices(tmp_path)
    if "bad_mode" in cases:
        sections = Path(__file__).parent / "data/endf/sections"
        with pytest.warns(UserWarning, match="K-40 MF=2 MT=151"):
            server._components({}, [{"endf_file": "K-40.endf"}], sections)
        _check_source_kind(tmp_path)
        from _mcp_inputs import check_roles
        check_roles(tmp_path, IRON)
        from _mcp_inputs import check_exclusions
        check_exclusions(tmp_path, IRON)
        _check_input_kind(tmp_path)
        from _mcp_inputs import check_count_window
        check_count_window(tmp_path, IRON)
        with pytest.raises(ValueError, match=r"Be-10 .*JEFF-3.3.*JENDL-5"):
            server.load_endf("Be-10", library="jeff3.3")
    if "transmission" in cases:
        _check_cube_mean(tmp_path, monkeypatch)
        _check_tiff_frame_order(tmp_path, monkeypatch)
        from _mcp_inputs import check_nexus_masks, check_nexus_flight_path
        check_nexus_masks(tmp_path, IRON)
        check_nexus_flight_path(tmp_path, monkeypatch, IRON)
        _check_reference_density()
        _check_tool_warnings(monkeypatch, tmp_path)
        iron = server._components({}, [IRON], tmp_path)[0]["isotopes"][0][0]
        monkeypatch.setitem(server._registry, "Fe-56", iron)
        assert server.get_resonance_parameters("Fe-56")["endf_library"] == iron.endf_library
        with pytest.raises(ValueError, match="instrument response"):
            server.compute_transmission("Fe-56", .00015, n_points=3)
        _check_calibration_warnings()
        grid = dict(energy_min=45., energy_max=55., n_points=65)
        direct = server.compute_transmission("Fe-56", .00015, **grid, resolution={"kind": "none"})
        assert direct["provenance"]["instrument"] == "None"
        sample = [dict(isotope="Fe-56", thickness=.002)]
        assert server.compute_transmission("Fe-56", .002, temperature_k=317., **grid, resolution="none")["temperature_k"] == 317.
        assert server.forward_model(sample, temperature_k=319., **grid, resolution="none")["temperature_k"] == 319.
        assert direct["energy_grid"] == dict(start_ev=45., stop_ev=55., n_points=65, spacing="linear")
        xs = server.compute_cross_sections("Fe-56")
        assert xs["energy_grid"] == dict(start_ev=1., stop_ev=100., n_points=2000, spacing="linear")
        trace = server.detect_isotopes("Fe-56", .001, ["Fe-56"], resolution="none", **grid)
        assert len(trace["results"]) == 1
        assert trace["trace_ppm"] == 100. and trace["energy_grid"] == direct["energy_grid"]
        xs = server.compute_cross_sections("Fe-56", **grid)
        np.testing.assert_allclose(xs["energies"], np.linspace(45., 55., 65))
        tau = .001 * np.array(xs["total"])
        matrix = np.exp(-tau)
        for ppm, counts in ((5., 1600.), (25., 6400.)):
            contrast = matrix * -np.expm1(-tau * ppm * 1e-6)
            snr = np.max(contrast * np.sqrt(counts / np.maximum(matrix, 1e-15)))
            for threshold in (.5 * snr, 1.5 * snr):
                survey = server.detect_isotopes("Fe-56", .001, ["Fe-56"], ppm, i0=counts, temperature_k=0.,
                                                 snr_threshold=threshold, resolution="none", **grid)
                row, = survey["results"]
                assert survey["energy_grid"] == xs["energy_grid"]
                assert (survey["trace_ppm"], survey["i0"], survey["temperature_k"], survey["snr_threshold"]) == (
                    ppm, counts, 0., threshold)
                assert row["peak_snr"] == pytest.approx(snr, rel=1e-8)
                assert row["detectable"] == (snr > threshold)
        with pytest.raises(ValueError, match="matrix_density"):
            server.detect_isotopes("Fe-56", 0., [], **grid, resolution="none")
        with pytest.raises(ValueError, match="thickness"):
            server.forward_model([dict(isotope="Fe-56", thickness=-.002)], **grid, resolution="none")
        for key, value in (("temperature_k", np.inf), ("temperature_k", -5.), ("thickness", -.02), ("n_points", -1)):
            with pytest.raises(ValueError, match=key):
                server.compute_transmission("Fe-56", **(dict(grid, thickness=.02, resolution="none") | {key: value}))
        with pytest.raises(ValueError, match="delta_t_us"):
            server.compute_transmission("Fe-56", .02, **grid, resolution=dict(kind="gaussian", flight_path_m=10.))
        width = dict(kind="gaussian", flight_path_m=10., delta_t_us=.12, delta_l_m=.01)
        broad = server.compute_transmission("Fe-56", .00015, **grid, resolution=width)
        assert not np.allclose(direct["transmission"], broad["transmission"])


def _check_manifest(tmp_path, case, monkeypatch):
    is_transmission = case in {"transmission", "transmission_map", "invalid_sigma", "mismatched_axis"}
    mode = "density_map" if case.endswith("_map") else "single_spectrum"
    shape = (3, 1, 2) if mode == "density_map" else (3,)
    kind = "transmission_npz" if is_transmission else "counts_npz"
    flight_path_m, delay_us = 10., 0.
    energies = np.array([51., 50., 49.])
    edges_ev = np.append(energies + .5, energies[-1] - .5)
    edges_us = delay_us + time_at(edges_ev, flight_path_m)
    arrays = dict(energies_ev=energies, transmission=np.full(shape, .8),
                  uncertainty=np.full(shape, .01), sample_counts=np.full(shape, 80),
                  open_beam_counts=np.full(shape, 100), tof_edges_us=edges_us)
    fit = dict(fix_densities=True, normalization=[(1., .1, 2.), 0., 0.], temperature_k=0.)
    if is_transmission:
        del arrays["sample_counts"], arrays["open_beam_counts"]
    else:
        arrays["pc_ratio"] = 1.
    if case == "counts_map":
        fit["keep_map_spectra"] = True
    if case == "transmission_map":
        arrays["transmission"][0] -= .02
        arrays["transmission"][2] += .02
    if case == "missing_edges":
        del arrays["tof_edges_us"]
    if case == "mismatched_axis":
        arrays["energies_ev"] = energies + 5.
    if case == "bad_edges":
        arrays["tof_edges_us"][2] = edges_us[0]
    if case == "invalid_sigma":
        arrays["uncertainty"][0] = 0.
    if case == "negative_counts":
        arrays["sample_counts"][0] = -1
    if case == "no_counts":
        arrays["sample_counts"][:] = arrays["open_beam_counts"][:] = 0
    if case == "unknown_option":
        fit["unknown_option"] = True
    if case != "missing_file":
        np.savez(tmp_path / "measurement.npz", **arrays)
    config = dict(mode=("typo" if case == "bad_mode" else mode), isotopes=[IRON], fit=fit, resolution="none",
                  data=dict(kind=kind, path="measurement.npz", flight_path_m=flight_path_m, delay_us=delay_us))
    if is_transmission:
        config["library"] = "jeff3.3"
    if case == "output_file":
        config["output_dir"] = "measurement.npz"
    path = tmp_path / "manifest_intermediate.md"
    path.write_text("---\n" + json.dumps({"tool": "nereids", "analysis": config}) + "\n---\n")
    accepted = case in {"counts", "transmission", "counts_map", "transmission_map"}
    assert server.extract_resonance_manifest(str(path))["frontmatter"]["analysis"]["mode"] == config["mode"]
    validation = server.validate_resonance_dataset(str(path))
    dry = server.process_resonance_dataset(str(path), dry_run=True)
    assert not (tmp_path / "output").exists()
    run = server.process_resonance_dataset(str(path))
    assert validation["warnings"] == dry["warnings"] == dry["validation"]["warnings"] == run["warnings"]
    if accepted:
        assert json.loads(Path(run["summary_json"]).read_text())["warnings"] == run["warnings"]
    assert validation["valid"] == dry["success"] == run["success"] == accepted, (validation, run)
    if accepted:
        result = run["results"]
        assert set(result["result_notes"]) == {"cautions", "details"}
        assert validation["mode"] == mode
        for key in ("provenance", "crop", "data_kind", "n_energy", "energy_range_ev"):
            assert validation[key] == dry["validation"][key] == result[key]
        assert dry["validation"]["output_dir"] == run["output_dir"] == str(tmp_path / "output")
        assert result["inputs_used"]["detect_pixels"] == (case == "counts_map")
        assert result["default_bound_parameters"] == []
        assert result["provenance"]["settings"]["spectrum"]["normalization"][0]["Free"]["bound_source"] == "User"
        assert result["inputs_used"]["keep_map_spectra"] == (case == "counts_map")
        assert result["inputs_used"] == validation["inputs_used"] == dry["validation"]["inputs_used"]
        assert result["inputs_used"]["initial_densities"][0] == dict(component="Fe-56", atoms_per_barn=0., fixed=True)
        expected = "transmission" if is_transmission else "counts"
        assert validation["input_kind"] == result["input_kind"] == expected
        with np.load(result["output_npz"]) as archive:
            assert archive["input_kind"] == expected
            if not is_transmission:
                assert archive["exposure_source"] == "explicit" and archive["pc_ratio"] == 1.
        assert result["provenance"]["endf_library"] == ("JEFF-3.3" if is_transmission else None)
        assert json.loads(Path(run["summary_json"]).read_text())["results"]["provenance"] == result["provenance"]
        if case == "transmission":
            assert result["bin_averaged"]
            del fit["temperature_k"]
            path.write_text("---\n" + json.dumps({"tool": "nereids", "analysis": config}) + "\n---\n")
            assert "temperature" in server.validate_resonance_dataset(str(path))["errors"][0]
        if mode == "density_map":
            with np.load(result["output_npz"]) as archive:
                assert result["pixels_with_conditional_errors"] == 0
                assert not archive["errors_conditional"].any()
                assert result["complete"]
                if is_transmission:
                    assert "chi_squared_map" not in archive
                    np.testing.assert_allclose(archive["statistic_map"], [[8., 8.]])
                    np.testing.assert_array_equal(archive["degrees_of_freedom_map"], [[2, 2]])
                    np.testing.assert_array_equal(archive["dropped_infinite_sigma_map"], [[0, 0]])
                    assert json.loads(archive["undetermined_map"][0, 0]) == []
                else:
                    np.testing.assert_array_equal(archive["uniform_fallback_bins_map"], [[0, 0]])
                    assert archive["expected_open"].shape == archive["expected_sample"].shape == shape
                    assert np.all(archive["expected_open"] > 0.)
            assert (result["n_converged"], result["n_failed"]) == (2, 0)
            if is_transmission:
                from nereids.analysis import _policy
                from nereids.mcp import workflow
                fit_map = workflow.fit_map

                def retained(*args):
                    report = fit_map(*args)
                    report.termination[0, 0] = _policy["roundoff_code"]
                    return report

                with monkeypatch.context() as patch:
                    patch.setattr(workflow, "fit_map", retained)
                    saved = server.process_resonance_dataset(str(path))["results"]
                assert (saved["n_total"], saved["n_converged"], saved["n_failed"]) == (2, 1, 0)
                with np.load(saved["output_npz"]) as archive:
                    np.testing.assert_array_equal(archive["converged_map"], [[False, True]])
                    np.testing.assert_array_equal(archive["degrees_of_freedom_map"], [[2, 2]])
                    np.testing.assert_array_equal(archive["dropped_infinite_sigma_map"], [[0, 0]])
                    assert np.isfinite(archive["refinement_level_map"][0, 0])
                    assert json.loads(archive["undetermined_map"][0, 0]) == []
            if case == "transmission_map":
                del fit["normalization"]
                arrays["transmission"][:, 0, 0] = .25
                np.savez(tmp_path / "measurement.npz", **arrays)
                fit["region_mask"] = [[True, False]]
                path.write_text("---\n" + json.dumps({"tool": "nereids", "analysis": config}) + "\n---\n")
                regional = server.process_resonance_dataset(str(path))["results"]
                assert regional["held_default_bound_parameters"] == ["normalization coefficient 1"]
                assert regional["pixels_with_conditional_errors"] == 0 and not regional["default_bound_parameters"]
                with np.load(regional["output_npz"]) as archive:
                    assert archive["held_default_bound_parameters"].tolist() == ["normalization coefficient 1"]
                    assert "default_bound_normalization_coefficient_1" not in archive
                del fit["region_mask"]
                path.write_text("---\n" + json.dumps({"tool": "nereids", "analysis": config}) + "\n---\n")
                limited = server.process_resonance_dataset(str(path))["results"]
                assert limited["default_bound_parameters"] == ["normalization coefficient 1"]
                assert limited["pixels_with_conditional_errors"] == 0
                row = limited["error_summary"]["counts"]["normalization coefficient 1"]
                assert row["at limit"] == 1 and "in mean" not in row
                assert all("in mean" not in r for r in limited["error_summary"]["counts"].values())
                lines = limited["error_summary"]["lines"]
                assert any("limit on normalization coefficient 1 was reached" in line for line in lines)
                assert not any("The mean for normalization" in line for line in lines)
                with np.load(limited["output_npz"]) as archive:
                    assert not archive["errors_conditional"].any()
                    np.testing.assert_array_equal(archive["default_bound_normalization_coefficient_1"], [[True, False]])
        else:
            with np.load(result["output_npz"]) as archive:
                np.testing.assert_allclose(archive["fitted_densities"], [0.])
    else:
        assert validation["errors"] == dry["validation"]["errors"] == [run["error"]]


def _check_input_kind(root):
    path = root / "manifest_intermediate.md"
    source = root / "pair.npz"
    pair = dict(sample_counts=[6, 12, 14, 10], open_beam_counts=[0, 9, 6, 5],
                tof_edges_us=np.arange(100., 105.), pc_ratio=2.)
    supplied = dict(transmission=np.ones(4), uncertainty=np.ones(4))
    config = dict(mode="single_spectrum", isotopes=[IRON], resolution="none",
                  fit=dict(fix_densities=True, temperature_k=0., normalization=[(1., .1, 2.), 0., 0.]))

    def check(expected, filename=source, **meta):
        config["data"] = dict(path=str(filename), flight_path_m=10., delay_us=0., **meta)
        path.write_text("---\n" + json.dumps({"tool": "nereids", "analysis": config}) + "\n---\n")
        validation = server.validate_resonance_dataset(str(path))
        run = server.process_resonance_dataset(str(path))
        assert validation["valid"] == run["success"] == bool(expected), (run, validation)
        if not expected:
            assert validation["errors"] == [run["error"]]
            return
        result = run["results"]
        assert validation["input_kind"] == result["input_kind"] == expected
        if expected == "counts":
            assert result["normalization"][0] == pytest.approx(42 / 40)
        return result

    np.savez(source, **supplied, sample=[4, 3, 2, 1], open_beam=[9, 8, 7, 6], energies_ev=[52., 51., 50., 49.])
    check("transmission")
    assert any("Possible paired counts" in w for w in server.validate_resonance_dataset(str(path))["warnings"])
    np.savez(source, transmission=[40., 32., 21., 20.], energies_ev=[52., 51., 50., 49.])
    check("transmission", unweighted=True)
    assert any("raw counts" in w for w in server.process_resonance_dataset(str(path))["warnings"])
    np.savez(source, **pair, **supplied)
    check(None, kind="transmission")
    check(None, kind="counts", transmission_key="transmission")
    config["mode"] = "density_map"
    np.savez(source, **{k: np.asarray(v)[:, None, None] if k not in ("tof_edges_us", "pc_ratio") else v
                       for k, v in (pair | supplied).items()})
    check(None, kind="transmission_npz")
    config["mode"] = "single_spectrum"
    np.savez(source, **pair, **supplied)
    result = check("counts")
    assert result["error_summary"]["sensitivity"]["bins"] == 4
    field = (10 + np.outer((-1)**np.arange(128), [1, 1, -2, -2, 1, 1])[:, None, :]).tolist()
    view = server.count_correlations(field, field, list(range(1, 130)), [(0, 1, 0, 6)], [],
                                     detect_pixels=False)
    assert view["sample"][0]["value"] == pytest.approx(2 / 11)
    assert view["open"][1]["pairs"] == 1270
    assert view["windows"] == [[0, 128]]
    with np.load(result["output_npz"]) as saved:
        assert np.isnan(saved["transmission"][0]) and saved["open_beam_counts"][0] == 0
        for key, values in pair.items():
            np.testing.assert_array_equal(saved[key], values)
    check("counts", result["output_npz"])
    check(None, result["output_npz"], kind="transmission_npz")
    pair["S"] = pair.pop("sample_counts")
    np.savez(source, **pair, **supplied)
    check(None)
    check("counts", sample_key="S")
    pair["O"] = pair.pop("open_beam_counts")
    np.savez(source, **pair)
    check("counts", sample_key="S", open_beam_key="O")
    check(None, kind="transmission", transmission_key="S", sample_key="S", open_beam_key="O")
    check(None, sample_key="O", open_beam_key="O")
    text = root / "spectrum.txt"
    np.savetxt(text, [[52., .8, .1], [51., .8, .1], [50., .8, .1]])
    check(None, text, kind="counts")
    check("transmission", text)


def _check_cube_mean(tmp_path, monkeypatch):
    from nereids.mcp import workflow

    np.savez(tmp_path / "roi.npz", energies_ev=[52., 51., 50.],
             transmission=[[[2., 4.]], [[5., 99.]], [[99., 99.]]],
             uncertainty=[[[3., 4.]], [[7., np.inf]], [[np.inf, np.inf]]])
    manifest = {"frontmatter": {"analysis": {"isotopes": [IRON], "data": {
        "path": "roi.npz", "kind": "transmission", "flight_path_m": 10.}}}}
    args, *_ = workflow._inputs(tmp_path, manifest, False)
    observed = workflow.spectrum(*args[:2])
    np.savez(tmp_path / "scalar.npz", energies_ev=[52., 51., 50.], transmission=[.8, .8, .8])
    component = dict(IRON)
    del component["initial_density"]
    spec = {"frontmatter": {"analysis": {"isotopes": [component], "resolution": "none",
            "fit": {"temperature_k": 0., "fix_densities": True},
            "data": {"path": "scalar.npz", "kind": "transmission", "uncertainty": .02}}}}
    scalar, *_, used = workflow._inputs(tmp_path, spec, False)
    assert used["initial_densities"] == [dict(component="Fe-56", atoms_per_barn=.001, fixed=True)]
    assert used["uncertainty_per_pixel_per_bin"] == .02
    np.testing.assert_array_equal(workflow.spectrum(*scalar[:2]).uncertainty, [.02] * 3)
    config = spec["frontmatter"]["analysis"]
    config["fit"]["fix_densities"] = False
    config["fit"]["density_bounds"] = [[0., .02]]
    config["mode"] = "single_spectrum"
    spec["frontmatter"]["tool"] = "nereids"
    path = tmp_path / "nereids_manifest.md"

    def check():
        path.write_text("---\n" + json.dumps(spec["frontmatter"]) + "\n---\n")
        dry = server.process_resonance_dataset(str(path), dry_run=True)["validation"]
        run = server.process_resonance_dataset(str(path), str(tmp_path))
        assert dry["valid"] == run["success"], (dry, run)
        if not run["success"]:
            assert dry["errors"] == [run["error"]]
            return run["error"]
        assert dry["provenance"] == run["results"]["provenance"]
        bounds = dry["provenance"]["settings"]["spectrum"]["groups"][0]["density"]["Free"]
        assert bounds == dict(start=.001, lower=0., upper=.02, bound_source="User")
        info = run["results"]["inputs_used"]
        assert info == dry["inputs_used"]
        assert not info["initial_densities"][0]["fixed"]
        with np.load(run["results"]["output_npz"]) as out:
            np.testing.assert_allclose(info["spectrum_uncertainty"], out["uncertainty"])
        return info

    cube = dict(energies_ev=[52., 51., 50.], transmission=np.full((3, 2, 2), .8))
    np.savez(tmp_path / "scalar.npz", **cube)
    info = check()
    assert info["uncertainty_per_pixel_per_bin"] == .02
    assert info["pixels_averaged"] == [4] * 3
    np.testing.assert_allclose(info["spectrum_uncertainty"], [.01] * 3)
    mask = [[True, False], [True, False]]
    sigma = np.full((3, 2, 2), .2)
    sigma[0, 1, 1] = np.inf
    np.savez(tmp_path / "scalar.npz", **cube, sigma_alt=sigma, keep=mask, pixel_mask=np.zeros_like(mask))
    config["data"].update(uncertainty_key="sigma_alt", mask_key="keep")
    info = check()
    assert "uncertainty_per_pixel_per_bin" not in info
    assert info["uncertainty_key"] == "sigma_alt" and info["mask_key"] == "keep"
    assert info["pixels_averaged"] == [1, 2, 2]
    np.testing.assert_allclose(info["spectrum_uncertainty"], [.2, .2 / np.sqrt(2), .2 / np.sqrt(2)])
    for name in ("uncertainty_key", "mask_key"):
        key = config["data"][name]
        config["data"][name] = key + "x"
        error = check()
        assert key + "x" in error and "sigma_alt" in error and "pixel_mask" in error
        config["data"][name] = key
    data = config["data"]
    data.pop("mask_key")
    data.pop("uncertainty_key")
    data["dead_pixels"] = [[False]]
    assert "1 × 1" in check()
    data["dead_pixels"] = None
    np.savez(tmp_path / "scalar.npz", **cube, pixel_mask=mask)
    assert check()["pixels_averaged"] == [4] * 3
    for section, name in ((config["fit"], "dead_pixels"), (data, "pixel_mask")):
        section[name] = mask
        assert "Choose one" in check()
        del section[name]
    for kind, arrays in [
        ("transmission", dict(transmission=[.8] * 3)),
        ("counts", dict(sample_counts=[8.] * 3, open_beam_counts=[10.] * 3)),
    ]:
        np.savez(tmp_path / "edges.npz", bin_edges_us=[198., 199., 200., 201.],
                 my_edges=[98., 99., 100., 101.], **arrays)
        config["data"] = dict(kind=kind, path="edges.npz", edges_key="my_edgess", flight_path_m=10.)
        assert "my_edgess" in check()
    config["data"].update(edges_key="my_edges", pc_ratio=1.)
    args = workflow._inputs(tmp_path, spec, False)
    np.testing.assert_array_equal(args[4], [98., 99., 100., 101.])
    config["data"]["bin_edges_us"] = [98., 99., 100., 101.]
    assert "edges_key" in check()
    np.savetxt(tmp_path / "table.txt", [[e, .8, .02] for e in (52., 51., 50.)])
    config["data"] = dict(kind="transmission", path="table.txt", uncertainty_key="uncertainty")
    assert "uncertainty_column" in check()
    del config["data"]["uncertainty_key"]
    info = check()
    assert info["uncertainty_column"] == 2 and "uncertainty_key" not in info
    for column in (None, 4):
        config["data"]["uncertainty_column"] = column
        assert "uncertainty_column" in check()
    config["data"] = dict(path="raw.tif", energy_grid=[52., 51., 50.])
    (tmp_path / "raw.tif").touch()
    assert "transmission_tiff" in check()
    np.testing.assert_allclose(observed.values[:2], [3., 5.])
    np.testing.assert_allclose(observed.uncertainty[:2], [2.5, 7.])
    np.testing.assert_array_equal(observed.missing, [False, False, True])
    values = np.broadcast_to([[[.8, .1, .2]]], (3, 1, 3))
    np.savez(tmp_path / "roi.npz", energies_ev=[52., 51., 50.], transmission=values,
             dead_pixels=[[False, True, False]], detected_dead_pixels=[[False, False, True]])
    config = manifest["frontmatter"]["analysis"]
    config["fit"] = {"fix_densities": True, "temperature_k": 0.}
    with pytest.raises(ValueError, match="unweighted"):
        workflow._process_single_spectrum(tmp_path, manifest, None)
    config["data"]["unweighted"] = True
    with pytest.raises(ValueError, match="instrument response"):
        workflow._process_single_spectrum(tmp_path, manifest, None)
    config["resolution"] = {"kind": "none"}
    manifest_path = tmp_path / "manifest_intermediate.md"
    manifest["frontmatter"]["tool"] = "nereids"
    config["mode"] = "single_spectrum"
    manifest_path.write_text("---\n" + json.dumps(manifest["frontmatter"]) + "\n---\n")
    response = server.process_resonance_dataset(str(manifest_path), str(tmp_path))
    assert response["success"], response
    fit = response["results"]
    assert "region_warning" not in fit
    assert not any("low-count bias" in w for w in response["warnings"])
    assert "cannot be checked" in fit["weight_warning"]
    assert fit["provenance"]["settings"]["instrument"] == "None"
    assert fit["normalization"][0] == pytest.approx(.8)
    assert fit["errors_scaled_by_residual_variance"]
    with np.load(fit["output_npz"]) as archive:
        assert "scattering_warning" not in archive
    np.savez(tmp_path / "early.npz", tof_edges_us=[0., 98., 99., 100., 101.], transmission=[.8] * 4)
    config["data"].update(path="early.npz", delay_us=0.)
    early = workflow._process_single_spectrum(tmp_path, manifest, tmp_path)
    assert "1 detector bin" in early["provenance"]["light_time_note"]
    assert np.isfinite(early["energy_range_ev"]).all()
    del config["data"]["delay_us"]
    np.savez(tmp_path / "low.npz", energies_ev=[4., 3., 2.], transmission=[.8] * 3)
    config["data"]["path"] = "low.npz"
    with pytest.warns(UserWarning, match="below 5 eV"):
        low = workflow._process_single_spectrum(tmp_path, manifest, tmp_path)
    with np.load(low["output_npz"]) as archive:
        assert archive["scattering_warning"].item() == low["scattering_limit"]["warning"]
    np.savez(tmp_path / "low.npz", energies_ev=[4., 3., 2.], transmission=np.full((3, 1, 1), .8))
    with pytest.warns(UserWarning, match="below 5 eV"):
        low_map = workflow._process_density_map(tmp_path, manifest, tmp_path, None)
    with np.load(low_map["output_npz"]) as archive:
        assert archive["scattering_warning"].item() == low_map["scattering_limit"]["warning"]
    config["data"]["path"] = "roi.npz"
    mapped = workflow._process_density_map(tmp_path, manifest, tmp_path, None)
    assert mapped["status_counts"]["masked"] == 2
    assert mapped["n_converged"] == 1 and mapped["errors_scaled_by_residual_variance"]
    for process in (workflow._process_density_map, workflow._process_single_spectrum):
        with pytest.raises(ValueError, match="crop_to_max_pixels"):
            process(tmp_path, manifest, tmp_path, max_pixels=1)
    cropped = workflow._process_density_map(tmp_path, manifest, tmp_path, 1, crop_to_max_pixels=True)
    assert cropped["crop"]["original_shape"] == [3, 1, 3]
    assert cropped["density_maps"][0]["density_atoms_per_barn"]["shape"] == [1, 1]
    assert cropped["map_shape"] == [1, 1] and cropped["status_counts"]["masked"] == 0
    with np.load(cropped["output_npz"]) as out:
        np.testing.assert_array_equal(out["status"], [[1]])
    np.savez(tmp_path / "roi.npz", energies_ev=[52., 51., 50.], transmission=values)
    averaged = server.process_resonance_dataset(str(manifest_path), str(tmp_path))
    assert averaged["results"]["region_warning"] in averaged["warnings"]
    assert averaged["validation_warnings"] == averaged["warnings"]
    saved = json.loads(Path(averaged["summary_json"]).read_text())
    assert saved["validation_warnings"] == saved["warnings"] == averaged["warnings"]
    assert saved["schema_version"] == "2.2" and saved["writer_version"]
    summary = Path(averaged["summary_json"])
    for extra in ({"schema_version": "3.0"}, {"unknown_key": 0}, {"results": {"other": 1}}):
        prior = json.dumps(saved | extra)
        summary.write_text(prior)
        later = server.process_resonance_dataset(str(manifest_path), str(tmp_path))
        assert later["success"] and Path(later["summary_json"]) != summary
        assert summary.read_text() == prior
    summary.write_text(json.dumps(saved))
    from nereids.mcp.manifest import _get_fit_config
    for version in ("3.0", "damaged", "2.2", None):
        record = {} if version is None else {"schema_version": version}
        (tmp_path / "reference.json").write_text(json.dumps(record))
        for source in (record, "reference.json"):
            choice = {"fit": {"calibration": source}}
            if version in ("3.0", "damaged"):
                with pytest.raises(ValueError):
                    _get_fit_config(choice, tmp_path)
            else:
                assert _get_fit_config(choice, tmp_path)["calibration"] == record
    newer = tmp_path / "nereids_mcp.json"
    newer.write_text(json.dumps({"schema_version": "3.0"}))
    refusal = server.process_resonance_dataset(str(newer), dry_run=True)
    assert all(part in refusal["error"] for part in ("3.0", "2.2", "Open it"))
    blocked = tmp_path / "blocked"
    (blocked / "nereids_mcp_result.json").mkdir(parents=True)
    separate = server.process_resonance_dataset(dataset_path=str(manifest_path), output_dir=str(blocked))
    assert separate["success"] and separate["warnings"] == averaged["warnings"]
    assert Path(separate["summary_json"]).parent == blocked / "nereids_fit_1"
    assert (blocked / "nereids_mcp_result.json").is_dir()
    samples = np.broadcast_to([[[80, 0, 50]]], (3, 1, 3))
    np.savez(tmp_path / "counts.npz", sample_counts=samples, open_beam_counts=np.full_like(samples, 100),
             tof_edges_us=[98., 99., 100., 101.], dead_pixels=[[False, False, True]])
    config["data"] = dict(kind="counts", path="counts.npz", delay_us=0., flight_path_m=10.)
    with pytest.raises(ValueError, match="proton charges.*exposure ratio"):
        workflow._process_single_spectrum(tmp_path, manifest, None)
    config["data"].update(proton_charge_sample=2., proton_charge_ob=2.)
    config["mode"] = "single_spectrum"
    path = tmp_path / "nereids_mcp.json"
    for detect in (1, True):
        config["data"]["detect_pixels"] = detect
        path.write_text(json.dumps(dict(manifest["frontmatter"], tool="nereids")))
        for dry in (True, False):
            refused = server.process_resonance_dataset(str(path), dry_run=dry, max_pixels=1)
            assert not refused["success"]
            error = refused["validation"]["errors"][0] if dry else refused["error"]
            assert "crop_to_max_pixels" in error
            result = server.process_resonance_dataset(str(path), dry_run=dry, max_pixels=1,
                                                      crop_to_max_pixels=True)
            if detect is not True:
                assert not result["success"]
                error = result["validation"]["errors"][0] if dry else result["error"]
                assert "detect_pixels" in error and "Boolean" in error
                continue
            assert result["success"], result
            if not dry:
                crop = result["results"]["crop"]
                assert crop["original_shape"] == [3, 1, 3] and crop["cropped_shape"] == [3, 1, 1]
    del config["data"]["detect_pixels"]
    fit = workflow._process_single_spectrum(tmp_path, manifest, tmp_path)
    assert fit["exposure_source"] == "charges" and fit["detected_count"] == 1
    with np.load(fit["output_npz"]) as saved:
        assert saved["proton_charge_sample"] == saved["proton_charge_ob"] == 2.
        assert saved["exposure_source"] == "charges" and "pc_ratio" not in saved
        np.testing.assert_array_equal(saved["sample_counts"], [80]*3)
    assert fit["normalization"][0] == pytest.approx(.8)
    mapped = workflow._process_density_map(tmp_path, manifest, tmp_path, None)
    assert mapped["status_counts"]["masked"] == 2
    assert mapped["exposure_source"] == "charges" and mapped["detected_count"] == 1
    config["data"].update(detect_pixels=False, pc_ratio=1.)
    mapped = workflow._process_density_map(tmp_path, manifest, tmp_path, None)
    assert mapped["exposure_source"] == "explicit" and mapped["detected_count"] == 0

    samples = np.broadcast_to(np.array([500_000_000, 1_500_000_016])[:, None, None], (2, 5, 5)).copy()
    samples[:, 0, 0] *= 2
    opened = np.full_like(samples, 1_000_000_000)
    opened[:, 0, 0] *= 2
    np.savez(tmp_path / "counts.npz", sample_counts=samples, open_beam_counts=opened,
             tof_edges_us=[100., 101., 102.])
    config["fit"]["keep_map_spectra"] = True
    config["mode"] = "density_map"
    manifest_path.write_text("---\n" + json.dumps(manifest["frontmatter"]) + "\n---\n")
    response = server.process_resonance_dataset(str(manifest_path), str(tmp_path))
    assert response["success"], response
    dry = server.process_resonance_dataset(str(manifest_path), dry_run=True)
    assert dry["warnings"] == dry["validation"]["warnings"] == response["warnings"]
    message, = response["warnings"]
    assert "25 pixels stopped at deviance round-off" in message
    assert "Poisson round-off warnings: 25," in message
    expected = (samples + opened) / 2
    half_deviance = (samples * np.log(samples / expected) + opened * np.log(opened / expected)).sum(axis=0)
    bound = np.sqrt(128 * np.finfo(float).eps * half_deviance.max())
    assert float(message.split("maximum projected score bound ")[1].split()[0]) == pytest.approx(bound, rel=5e-4)
    assert json.loads(Path(response["summary_json"]).read_text())["warnings"] == response["warnings"]
    mapped = response["results"]
    assert mapped["status_counts"]["fitted"] == 25 and mapped["n_converged"] == 0
    density = mapped["density_maps"][0]["density_atoms_per_barn"]
    assert density["finite_count"] == 0 and "mean" not in density
    with np.load(mapped["output_npz"]) as out:
        for key in ("expected_sample", "expected_open"):
            np.testing.assert_allclose(out[key], (samples + opened) / 2, rtol=1e-14)


def _check_tiff_frame_order(tmp_path, monkeypatch):
    from nereids.mcp import workflow

    monkeypatch.setattr(workflow.nereids, "load_tiff_stack", lambda *a, **kw: np.ones((2, 1, 1)))
    data = dict(kind="tiff", path="data.tif", energy_grid=dict(start_ev=1., stop_ev=2.), unweighted=True)
    manifest = {"frontmatter": {"analysis": {"isotopes": [IRON], "data": data}}}
    with pytest.raises(ValueError, match="energy_grid.*descending"):
        workflow._inputs(tmp_path, manifest, True)
    data["energy_grid"] = dict(start_ev=2., stop_ev=1.)
    args, *_ = workflow._inputs(tmp_path, manifest, True)
    np.testing.assert_array_equal(args[0].energies_ev, [2., 1.])


def _check_reference_density():
    entry = dict(IRON)
    del entry["initial_density"]
    for tool, args in [(server.calibrate_transmission, ([1.], [1.], [1.])),
                       (server.calibrate_counts, ([100], [100], [1., 2.]))]:
        with pytest.raises(server.nereids.AnalysisError, match="reference temperature"):
            options = {"t0_us": 0., "flight_path_m": 10., "resolution": "none"}
            if tool is server.calibrate_counts:
                options["c"] = 1.
            tool(*args, [IRON], options)
        with pytest.raises(ValueError, match="initial_density.*density"):
            tool(*args, [entry], {})
        with pytest.raises(ValueError, match="initial_density.*density"):
            tool(*args, [], {"groups": [{"name": "Fe", "members": [entry | {"fraction": 1.}]}]})


def _check_tool_warnings(monkeypatch, tmp_path):
    nr = server.nereids
    source = Path(__file__).parent / "data/synthetic/mf3_mt91_decreasing.endf"

    def load(*args, **kwargs):
        return nr.load_endf_file(str(source))

    with monkeypatch.context() as patch:
        patch.setattr(server, "_registry", {})
        patch.setattr(nr, "load_endf", load)
        for _ in range(2):
            messages = server.load_endf("Hf-178")["warnings"]
            assert any("MF=3 MT=91" in warning for warning in messages)
        assert server.get_resonance_parameters("Hf-178")["warnings"] == []
        assert server.list_isotopes(26)["isotopes"]

        bad = tmp_path / "bad.endf"
        text = source.read_text()
        capture = [line.replace("7237 3 91", "7237 3102") for line in text.splitlines() if "7237 3 91" in line]
        bad.write_text(text.rstrip() + "\n" + "\n".join(capture) + "\n")
        patch.setattr(nr, "load_endf", lambda *a, **kw: nr.load_endf_file(str(bad)))
        with pytest.raises(ValueError, match="MT=102") as failure:
            server.load_endf("Hf-178")
        assert "MT=91" in str(failure.value)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError, match="MT=102"):
                nr.load_endf_file(str(bad))
            with pytest.raises(UserWarning, match="MT=91"):
                nr.load_endf_file(str(source))

        errors = []
        for entry in (IRON, {"isotope": "Hf-178", "endf_file": str(source)}):
            with pytest.raises(nr.AnalysisError) as failure:
                server.calibrate_transmission([1.], [1.], [1.], [dict(entry, initial_density=.02)],
                                              dict(t0_us=0., flight_path_m=10., resolution="none"))
            errors.append(failure.value)
        assert (errors[0].kind, errors[0].detail) == (errors[1].kind, errors[1].detail)
        assert "MT=91" in errors[1].warnings[0]

        first, attempted, entered, release = Event(), Event(), Event(), Event()

        def lookup(z):
            if z == 1:
                first.set()
                assert attempted.wait(1)
                entered.wait(.1)
            else:
                entered.set()
                assert release.wait(1)
            warnings.warn(str(z))
            return []

        def second():
            attempted.set()
            return server.list_isotopes(2)

        filters = warnings.filters.copy()
        patch.setattr(nr, "natural_isotopes", lookup)
        with ThreadPoolExecutor(2) as pool:
            a = pool.submit(server.list_isotopes, 1)
            assert first.wait(1)
            b = pool.submit(second)
            try:
                one = a.result()
            finally:
                release.set()
            two = b.result()
        assert one["warnings"] == ["1"] and two["warnings"] == ["2"]
        assert warnings.filters == filters


def _check_calibration_warnings():
    result = server.compute_transmission("Fe-56", .02, energy_min=45., energy_max=55., n_points=65,
                                         resolution="none", temperature_k=0.)
    times = 1e7 * np.sqrt(1.67492749804e-27 / (2 * 1.602176634e-19 * np.array(result["energies"])[::-1]))
    edges = np.r_[times[0] - np.diff(times)[0] / 2, (times[:-1] + times[1:]) / 2, times[-1] + np.diff(times)[-1] / 2]
    beam = np.full(len(times), 10**9)
    sample = np.rint(beam * result["transmission"][::-1]).astype(int)
    for density, stop in ((.03, "roundoff"), (.02, "stationary")):
        response = server.calibrate_counts(sample.tolist(), beam.tolist(), edges.tolist(),
                                           [dict(IRON, initial_density=density)],
                                           dict(t0_us=.02, flight_path_m=10.001, temperature_k=0., c=1., resolution="none"))
        notes = response["fit_statistics"]["result_notes"]
        assert notes["details"][0].startswith("Reference measured over")
        assert sum("Request reference sensitivities" in s for s in notes["details"]) == 1
        assert response["fit_statistics"]["termination"] == stop
        assert any("Calibration stopped" in w for w in response["warnings"]) == (stop == "roundoff")


def _check_source_kind(tmp_path):
    config = dict(mode="single_spectrum", isotopes=[IRON], resolution="none",
                  fit=dict(fix_densities=True, normalization=[(1., .1, 2.), 0., 0.], temperature_k=0.),
                  data=dict(path="input.txt"))
    path = tmp_path / "nereids_manifest.md"

    def check(error=None):
        path.write_text("---\n" + json.dumps({"tool": "nereids", "analysis": config}) + "\n---\n")
        dry = server.process_resonance_dataset(str(path), dry_run=True)["validation"]
        run = server.process_resonance_dataset(str(path))
        if error:
            assert not dry["valid"] and not run["success"], error
            assert error in run["error"] and dry["errors"] == [run["error"]]
            return
        assert dry["valid"] and run["success"], (dry, run)
        assert dry["data_kind"] == run["results"]["inputs_used"]["data_kind"]
        return dry["data_kind"], run["results"]["normalization"][0]

    np.savetxt(tmp_path / "input.txt", [[52., .6, .01], [51., .75, .02], [50., 1., .01]])
    kind, estimate = check()
    assert kind == "transmission_text"
    assert estimate == pytest.approx((4 * .6 + .75 + 4 * 1.) / 9)
    config["isotopes"] = [dict(IRON, initial_density=None)]
    check("initial_density")
    config["isotopes"] = [IRON]
    np.savetxt(tmp_path / "input.txt", [[52., .6], [51., .8], [50., .9]])
    for sigma in (None, 0., float("inf")):
        config["data"]["uncertainty"] = sigma
        check("uncertainty")
    del config["data"]["uncertainty"]
    config["data"]["kind"] = "counts"
    check("NPZ")
    np.savez(tmp_path / "counts.npz", sample_counts=[30, 40, 50], open_beam_counts=[100] * 3,
             tof_edges_us=[100., 101., 102., 103.])
    config["data"] = dict(kind="counts", path="counts.npz", pc_ratio=1., flight_path_m=10., delay_us=0.)
    kind, estimate = check()
    assert kind == "counts_npz"
    assert estimate == pytest.approx((30 + 40 + 50) / 300)
    for field in ("uncertainty", "unweighted"):
        for section in ("data", "fit"):
            config[section][field] = True if field == "unweighted" else .02
            check(field)
            with pytest.raises(ValueError, match=field):
                server.calibrate_counts([30], [100], [100., 101.], [IRON], {field: config[section].pop(field)})
    config["data"]["uncertainy"] = .5
    check("uncertainy")

def _check_dry_choices(tmp_path):
    manifest = tmp_path / "nereids_manifest.md"
    values = np.broadcast_to([[[.6, .8, .9, .7]]], (5, 1, 4))
    np.savez(tmp_path / "crop.npz", sample_counts=(100 * values).astype(int),
             open_beam_counts=np.full(values.shape, 100), tof_edges_us=np.arange(100., 106.))
    data = dict(kind="counts", path="crop.npz", flight_path_m=10., delay_us=1., pc_ratio=1.,
                detect_pixels=False, roi=dict(x=1, width=3))
    fit = dict(fix_densities=True, temperature_k=310., normalization=[(1., .01, 2.), 0., 0.],
               nodes_per_bin=8, threads=1, max_iter=50)
    config = dict(mode="single_spectrum", isotopes=[IRON], fit=fit, resolution="none", data=data)
    for limit, ratio, mean in ((1, 1., .8), (2, 2., .425)):
        data["pc_ratio"] = ratio
        manifest.write_text("---\n" + json.dumps({"tool": "nereids", "analysis": config}) + "\n---\n")
        kwargs = dict(max_pixels=limit, crop_to_max_pixels=True)
        dry = server.process_resonance_dataset(str(manifest), dry_run=True, **kwargs)["validation"]
        run = server.process_resonance_dataset(str(manifest), **kwargs)
        assert dry["valid"] and run["success"], (dry, run)
        result = run["results"]
        for key in ("inputs_used", "crop", "provenance"):
            assert dry[key] == result[key]
        assert dry["crop"]["cropped_shape"] == [5, 1, limit]
        assert dry["inputs_used"]["selection"]["Region"][0]["x_start"] == 1
        assert dry["inputs_used"]["max_pixels"] == limit
        assert not dry["inputs_used"]["detect_pixels"]
        record = dry["provenance"]
        assert record["geometry"] == dict(time_zero_us=1., flight_path_m=10.)
        assert record["exposure"] == {"Override": ratio}
        settings = record["settings"]
        assert settings["spectrum"]["temperature"] == {"Fixed": 310.}
        assert settings["spectrum"]["normalization"][0]["Free"]["lower"] == .01
        assert (settings["max_iterations"], settings["nodes_per_bin"], settings["threads"]) == (50, 8, 1)
        assert result["normalization"][0] == pytest.approx(mean)
    from _mcp_checks import check_validation
    check_validation(tmp_path, manifest, IRON)
