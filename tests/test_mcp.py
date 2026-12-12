import json

import numpy as np
import pytest

pytest.importorskip("fastmcp")
from nereids.mcp import server


IRON = {"isotope": "Fe-56", "initial_density": 0., "synthetic_resonance": {
    "awr": 55., "scattering_radius": 1e-5, "formalism": "slbw", "resonances": [[50., .5, .15, .8]]}}


@pytest.mark.parametrize("cases", [
    pytest.param(("counts", "transmission", "counts_map", "transmission_map"), id="accepted"),
    pytest.param(("missing_edges", "bad_edges", "mismatched_axis", "invalid_sigma",
                  "negative_counts", "no_counts"), id="rejected_data"),
    pytest.param(("unknown_option", "missing_file", "bad_mode", "output_file"), id="rejected_manifest"),
])
def test_manifest_validation_matches_execution(tmp_path, cases, monkeypatch):
    for case in cases:
        directory = tmp_path / case
        directory.mkdir()
        _check_manifest(directory, case)

    if "transmission" in cases:
        _check_cube_mean(tmp_path, monkeypatch)
        _check_tiff_frame_order()
        _check_nexus_flight_path(tmp_path, monkeypatch)
        _check_reference_density()


def _check_manifest(tmp_path, case):
    is_transmission = case in {"transmission", "transmission_map", "invalid_sigma", "mismatched_axis"}
    mode = "density_map" if case.endswith("_map") else "single_spectrum"
    shape = (3, 1, 2) if mode == "density_map" else (3,)
    kind = "transmission_npz" if is_transmission else "counts_npz"
    flight_path_m, delay_us = 10., 0.
    energies = np.array([51., 50., 49.])
    edges_ev = np.append(energies + .5, energies[-1] - .5)
    edges_us = delay_us + 1e6 * flight_path_m * np.sqrt(1.67492749804e-27 / (2 * 1.602176634e-19 * edges_ev))
    arrays = dict(energies_ev=energies, transmission=np.full(shape, .8),
                  uncertainty=np.full(shape, .01), sample_counts=np.full(shape, 80),
                  open_beam_counts=np.full(shape, 100), tof_edges_us=edges_us)
    fit = dict(fix_densities=True, normalization=[(1., .1, 2.), 0., 0.], temperature_k=0.)
    if not is_transmission:
        fit["fixed_log_beam"] = {"knots_us": [99., 108.], "coefficients": [0.] * 4}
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
    config = dict(mode=("typo" if case == "bad_mode" else mode), isotopes=[IRON], fit=fit,
                  data=dict(kind=kind, path="measurement.npz", flight_path_m=flight_path_m, delay_us=delay_us))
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
    assert validation["valid"] == dry["success"] == run["success"] == accepted, (validation, run)
    if accepted:
        result = run["results"]
        assert validation["mode"] == mode
        if case == "transmission":
            assert result["bin_averaged"]
        if mode == "density_map":
            with np.load(result["output_npz"]) as archive:
                assert result["complete"]
                if is_transmission:
                    assert "chi_squared_map" not in archive
                    np.testing.assert_allclose(archive["statistic_map"], [[8., 8.]])
                    np.testing.assert_array_equal(archive["degrees_of_freedom_map"], [[2, 2]])
                    np.testing.assert_array_equal(archive["dropped_infinite_sigma_map"], [[0, 0]])
                    assert json.loads(archive["undetermined_map"][0, 0]) == []
                else:
                    np.testing.assert_array_equal(archive["beam_shape_held_map"], [[True, True]])
                    assert archive["expected_open"].shape == archive["expected_sample"].shape == shape
                    assert np.all(archive["expected_open"] > 0.)
            assert (result["n_converged"], result["n_failed"]) == (2, 0)
        else:
            with np.load(result["output_npz"]) as archive:
                np.testing.assert_allclose(archive["fitted_densities"], [0.])
    else:
        assert validation["errors"] == dry["validation"]["errors"] == [run["error"]]


def _check_cube_mean(tmp_path, monkeypatch):
    from nereids.mcp import workflow

    np.savez(tmp_path / "roi.npz", energies_ev=[52., 51., 50.],
             transmission=[[[2., 4.]], [[5., 99.]], [[99., 99.]]],
             uncertainty=[[[3., 4.]], [[7., np.inf]], [[np.inf, np.inf]]])
    seen = {}
    def capture(times, transmission, sigma, **options):
        seen.update(values=transmission, sigma=sigma, excluded=options.get("excluded"))
    monkeypatch.setattr(workflow.nereids, "fit_transmission", capture)
    manifest = {"frontmatter": {"analysis": {"isotopes": [IRON], "data": {
        "path": "roi.npz", "kind": "transmission", "flight_path_m": 10.}}}}
    workflow._process_single_spectrum(tmp_path, manifest, None)
    np.testing.assert_allclose(seen["values"][:2], [3., 5.])
    np.testing.assert_allclose(seen["sigma"][:2], [2.5, 7.])
    np.testing.assert_array_equal(seen["excluded"], [False, False, True])


def _check_tiff_frame_order():
    from nereids.mcp.workflow import _transmission_arguments

    with pytest.raises(ValueError, match="energy_grid.*descending"):
        _transmission_arguments([1., 2.], {}, {}, {"kind": "tiff", "flight_path_m": 10.})
    times, _ = _transmission_arguments([2., 1.], {}, {}, {"kind": "tiff", "flight_path_m": 10.})
    assert times[0] < times[1]


def _check_nexus_flight_path(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from nereids.mcp import workflow
    data = SimpleNamespace(counts=np.ones((1, 1, 1)), tof_edges_us=[1., 2.], flight_path_m=None)
    monkeypatch.setattr(workflow.nereids, "load_nexus_histogram", lambda *a, **kw: data)
    manifest = {"frontmatter": {"analysis": {"isotopes": [IRON], "data": {
        "kind": "nexus", "sample_path": "sample.h5", "open_beam_path": "beam.h5"}}}}
    with pytest.raises(ValueError, match="flight_path_m"):
        workflow._process_density_map(tmp_path, manifest, None, None)


def _check_reference_density():
    coeff = server.fit_open_beam_shape([100] * 8, list(range(99, 108)), {"flight_path_m": 10.})
    np.testing.assert_allclose(np.exp(coeff["coefficients"]), [100.] * 4)
    entry = dict(IRON)
    del entry["initial_density"]
    for tool, args in [(server.calibrate_transmission, ([1.], [1.], [1.])),
                       (server.calibrate_counts, ([100], [100], [1., 2.]))]:
        with pytest.raises(ValueError, match="initial_density.*density"):
            tool(*args, [entry], {})
        with pytest.raises(ValueError, match="initial_density.*density"):
            tool(*args, [], {"groups": [{"name": "Fe", "members": [entry | {"fraction": 1.}]}]})
