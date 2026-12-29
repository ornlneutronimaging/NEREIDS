import errno
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastmcp")
from nereids.mcp import server
from scripts.reference_flight import energy_at, time_at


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
    _check_publication(tmp_path / "results", mode, failure, monkeypatch)
    for case in cases:
        directory = tmp_path / case
        directory.mkdir()
        _check_manifest(directory, case, monkeypatch)

    if "bad_mode" in cases:
        for spec in ({"a": 57}, {"z": 26, "a": 57}):
            wrong = dict(IRON, synthetic_resonance=IRON["synthetic_resonance"] | spec)
            with pytest.raises(ValueError, match="Fe-56.*Fe-57"):
                server._components({}, [wrong], tmp_path)
        sections = Path(__file__).parent / "data/endf/sections"
        with pytest.warns(UserWarning, match="K-40 MF=2 MT=151"):
            server._components({}, [{"endf_file": "K-40.endf"}], sections)
        with pytest.raises(ValueError, match=r"Be-10 .*JEFF-3.3.*JENDL-5"):
            server.load_endf("Be-10", library="jeff3.3")
    if "transmission" in cases:
        from _mcp_values import check_values
        check_values(tmp_path, IRON)
        _check_calibrated_export(tmp_path)
        _check_cube_mean(tmp_path, monkeypatch)
        _check_tiff_frame_order(tmp_path, monkeypatch)
        _check_reference_density()
        iron = server._components({}, [IRON], tmp_path)[0]["isotopes"][0][0]
        monkeypatch.setitem(server._registry, "Fe-56", iron)
        with pytest.raises(ValueError, match="instrument response"):
            server.compute_transmission("Fe-56", .00015, n_points=3)
        grid = dict(energy_min=45., energy_max=55., n_points=65)
        direct = server.compute_transmission("Fe-56", .00015, **grid, resolution={"kind": "none"})
        assert direct["provenance"]["instrument"] == "None"
        width = dict(kind="gaussian", flight_path_m=10., delta_t_us=.12, delta_l_m=.01)
        broad = server.compute_transmission("Fe-56", .00015, **grid, resolution=width)
        assert not np.allclose(direct["transmission"], broad["transmission"])


def test_temperatures_and_nexus_flight_path(tmp_path, monkeypatch):
    _check_temperatures(tmp_path)
    _check_nexus_flight_path(tmp_path, monkeypatch)


def _check_refusal(path, reason):
    validation = server.validate_resonance_dataset(str(path))
    assert not validation["valid"] and reason in validation["errors"][0]
    assert server.process_resonance_dataset(str(path), dry_run=True) == {
        "success": False, "dry_run": True, "validation": validation}
    return validation


def _check_calibrated_export(root):
    calibration = dict(t0_us=.005, flight_path_m=25., gaussian=[0., 0., 0.],
                       covariance_roles=[], values=[], active_bounds=[], covariance=[])
    config = dict(isotopes=[IRON], data=dict(kind="counts", path="early.npz", pc_ratio=1.,
                                            flight_path_m=25.1, delay_us=0.),
                  fit=dict(fix_densities=True, temperature_k=0., calibration=calibration,
                           bin_edges_us=[201., 202., 203., 204., 205.],
                           normalization=[[1., .1, 2.], 0., 0.]))
    manifest = root / "analysis.json"
    expected = energy_at(np.array([100.5, 101.5, 102.5]) - .005)
    for mode, first in [("single_spectrum", np.nan), ("density_map", 80.), ("density_map", np.nan)]:
        if mode == "density_map":
            config["fit"]["keep_map_spectra"] = True
        if mode == "density_map" and np.isnan(first):
            config["data"]["detect_pixels"] = False
        manifest.write_text(json.dumps(dict(config, mode=mode)))
        shape = (4,) if mode == "single_spectrum" else (4, 1, 1)
        sample = np.full(shape, 45.)
        sample[0] = first
        np.savez(root / "early.npz", sample_counts=sample, open_beam_counts=np.full(shape, 100),
                 tof_edges_us=[.086, 100., 101., 102., 103.])
        before = set(root.glob("output/nereids_fit_*"))
        validation = server.validate_resonance_dataset(str(manifest))
        assert validation["valid"] and "data.bin_edges_us" in validation["warnings"][0], (mode, validation)
        assert server.process_resonance_dataset(str(manifest), dry_run=True)["success"]
        assert set(root.glob("output/nereids_fit_*")) == before
        run = server.process_resonance_dataset(str(manifest))
        assert run["success"], run
        saved = json.loads(Path(run["summary_json"]).read_text())["results"]
        assert "1 detector bin" in saved["provenance"]["light_time_note"]
        assert "uncertainty in the reference calibration" in saved["calibration_note"]
        if mode == "single_spectrum":
            assert saved["standard_errors"]["normalization coefficient 1"] > 0
            assert saved["missing_error_reasons"]["temperature"] == "held"
        np.testing.assert_allclose(saved["energy_range_ev"], [expected[-1], expected[0]])
        with np.load(run["results"]["output_npz"]) as archive:
            np.testing.assert_allclose(archive["energies_ev"], np.r_[np.nan, expected])
            if mode == "single_spectrum":
                np.testing.assert_allclose(archive["transmission"], [np.nan, .45, .45, .45])
                assert np.isposinf(archive["uncertainty"][0])
                assert np.isfinite(archive["uncertainty"][1:]).all()
            else:
                assert saved["n_converged"] == 1
                for key in ("expected_open", "expected_sample"):
                    assert np.isnan(archive[key][0]).all() and np.isfinite(archive[key][1:]).all()
    config["fit"]["normalization"][0] = [1., .9, 2.]
    manifest.write_text(json.dumps(dict(config, mode="density_map")))
    limited = server.process_resonance_dataset(str(manifest))["results"]
    name = "normalization coefficient 1"
    assert limited["limit_counts"][name] == 1 and limited["limit_counts"]["temperature"] == 0
    with np.load(limited["output_npz"]) as archive:
        i = archive["parameter_names"].tolist().index(name)
        assert archive["at_limit"][i, 0, 0] and np.isnan(archive["standard_errors"][i, 0, 0])
        assert archive["error_status_labels"][archive["error_status"][i, 0, 0]] == "lower limit"
    config["fit"]["normalization"][0] = [1., .1, 2.]
    del config["fit"]["keep_map_spectra"]
    config["data"]["flight_path_m"] = 25.
    del config["data"]["detect_pixels"], config["fit"]["calibration"], config["fit"]["bin_edges_us"]
    config.update(mode="single_spectrum", resolution="none")
    config["fit"].update(excluded=[False, True, False, False, False], fit_energy_range=[1., 350.])
    np.savez(root / "early.npz", sample_counts=[np.nan, np.nan, 45., 45., 45.],
             open_beam_counts=[100] * 5, tof_edges_us=[90., 95., 100., 101., 102., 103.])
    manifest.write_text(json.dumps(config))
    result = server.process_resonance_dataset(str(manifest))
    assert result["success"], result
    with np.load(result["results"]["output_npz"]) as archive:
        np.testing.assert_allclose(archive["transmission"], [np.nan, np.nan, .45, .45, .45])
        assert np.isnan(archive["energies_ev"][:2]).all()
    config["fit"]["isotopes"] = []
    manifest.write_text(json.dumps(config))
    validation = _check_refusal(manifest, "fit.isotopes")
    assert server.process_resonance_dataset(str(manifest))["error"] == validation["errors"][0]
    del config["fit"]["excluded"], config["fit"]["isotopes"]
    manifest.write_text(json.dumps(config))
    assert not server.validate_resonance_dataset(str(manifest))["valid"]


def _check_temperatures(root):
    from nereids import create_resonance_data, doppler_broaden
    iron = create_resonance_data(26, 56, 55., 1e-5, [(50., .5, .15, .8)], formalism="slbw")
    energy = np.linspace(46., 54., 45)
    manifest = root / "analysis.json"

    def measure(temperatures, start=300., density=.00012, sparse=False, **options):
        values = [np.exp(-density * doppler_broaden(energy, iron, t)) for t in temperatures]
        errors = dict(uncertainty=np.where(np.eye(energy.size)[:, None, :], .01, np.inf)) if sparse else {}
        np.savez(root / "hot.npz", energies_ev=energy[::-1], transmission=np.stack(values, axis=1)[::-1, None, :], **errors)
        fit = dict(temperature_k=start, fit_temperature=True, temperature_bounds=[10., 500.])
        fit.update(options)
        manifest.write_text(json.dumps(dict(mode="density_map", resolution="none", fit=fit,
            isotopes=[dict(IRON, initial_density=density)], data=dict(kind="transmission", path="hot.npz", unweighted=not sparse))))
        run = server.process_resonance_dataset(str(manifest))
        assert run["success"], run
        return run["results"]["fit_param_stats"]["temperature_k"]

    mixed = measure([300., 320., 825.])
    assert mixed["mean_count"] == 2 and mixed["excluded_at_limit"] == 1
    np.testing.assert_allclose([mixed["mean"], mixed["std"]], [310., 10.], atol=1e-5)
    limited = measure([825., 825.])
    assert limited["excluded_at_limit"] == 2 and limited["mean"] is limited["std"] is None
    for start in (300., 350.):
        unknown = measure([300.], start, 0., normalization=[1., 0., 0.])
        assert unknown["excluded_undetermined"] == 1 and unknown["mean"] is unknown["std"] is None
    regional = measure([825., 825.], region_mask=[[True, True]], region_parameters=["temperature"])
    assert regional["source"] == "region" and regional["state"] == "Upper" and regional["value"] == 500.
    fixed = measure([300., 320.], fit_temperature=False)
    assert fixed["source"] == "fixed" and fixed["state"] == "Fixed" and fixed["value"] == 300.
    assert regional["std"] is fixed["std"] is None

    # One usable bin per pixel, enough for the region alone.
    hot = [825.] * energy.size
    empty = measure(hot, sparse=True)
    assert empty["mean_count"] == 0 and empty["mean"] is empty["std"] is None
    shared = measure(hot, sparse=True, region_mask=[[True] * energy.size], region_parameters=["temperature"])
    assert shared["finite_count"] == 0 and shared["state"] == "Upper" and shared["value"] == 500.
    held = measure(hot, sparse=True, fit_temperature=False)
    assert held["finite_count"] == 0 and held["state"] == "Fixed" and held["value"] == 300.


def _check_publication(root, mode, failure, monkeypatch):
    root.mkdir()
    spatial = mode == "density_map"
    archive = "nereids_density_map.npz" if spatial else "nereids_spectrum_fit.npz"
    summary = "nereids_mcp_result.json"
    data = archive if failure == "fit" else "counts.npz"
    calibration = summary if failure != "summary" else "calibration.json"
    shape = (3, 1, 2) if spatial else (3,)
    np.savez(root / data, sample_counts=np.full(shape, 45), open_beam_counts=np.full(shape, 100),
             tof_edges_us=[100., 101., 102., 103.])
    (root / calibration).write_text(json.dumps(dict(t0_us=0., flight_path_m=10., gaussian=[0., 0., 0.],
                                                   covariance_roles=[], values=[], active_bounds=[], covariance=[])))
    isotopes = [IRON]
    if spatial:
        (root / archive).write_bytes((Path(__file__).parent / "data/endf/Hf-177.endf").read_bytes())
        isotopes = [dict(endf_file=archive, initial_density=0.)]
    config = dict(mode=mode, output_dir=".", isotopes=isotopes,
                  data=dict(kind="counts", path=data, pc_ratio=1., flight_path_m=10., delay_us=0.),
                  fit=dict(fix_densities=True, temperature_k=0., calibration=calibration,
                           normalization=[[1., .1, 2.], 0., 0.]))
    manifest = root / "analysis.json"
    if spatial:
        manifest.write_text(json.dumps(config | {"isotopes": [dict(isotopes[0], isotope="Hf-178")]}))
        reply = server.process_resonance_dataset(str(manifest))
        assert not reply["success"] and "Hf-178" in reply["error"] and "Hf-177" in reply["error"], reply
        isotopes[0]["isotope"] = "Hf-177"
    manifest.write_text(json.dumps(config))

    def run():
        return server.process_resonance_dataset(str(manifest))

    def complete(reply, number):
        assert reply["success"], reply
        folder = root / f"nereids_fit_{number}"
        assert reply["fit_dir"] == str(folder)
        assert reply["summary_json"] == str(folder / summary)
        assert reply["results"]["output_npz"] == str(folder / archive)
        saved = json.loads((folder / summary).read_text())
        assert reply["manifest_path"] == str(manifest)
        assert reply["results"]["data_path"] == str(root / data)
        assert saved["manifest_path"] == manifest.name
        assert saved["results"] == reply["results"] | {"output_npz": archive, "data_path": data}
        assert str(root) not in json.dumps(saved)
        for output in folder.iterdir():
            assert root.parent.name.encode() not in output.read_bytes()
        with np.load(folder / archive) as result:
            assert ("status" if spatial else "transmission") in result

    def contents():
        return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}

    original = contents()
    assert server.validate_resonance_dataset(str(root))["valid"]
    assert server.process_resonance_dataset(str(root), dry_run=True)["success"]
    assert set(root.iterdir()) == set(original)
    complete(run(), 1)
    assert all(p.read_bytes() == value for p, value in original.items())
    if failure == "summary":
        (root / archive).write_bytes((root / "nereids_fit_1" / archive).read_bytes())
        old = json.loads((root / "nereids_fit_1" / summary).read_text())
        old["results"]["output_npz"] = str(root / archive)
        (root / summary).write_text(json.dumps(old))
    (root / "nereids_fit_5").write_bytes(b"existing")
    (root / "nereids_fit_1234567890").touch()
    earlier = contents()
    rename = Path.rename

    def compete(work, target):
        if target.name == "nereids_fit_7":
            code = {"fit": errno.EEXIST, "archive": errno.ENOTDIR, "summary": errno.ENOTEMPTY}
            raise OSError(code[failure], "competitor left")
        if target == root / "nereids_fit_6":
            if spatial:
                target.mkdir()
                (target / "notes").write_bytes(b"other")
            elif failure == "fit":
                target.write_bytes(b"other")
            else:
                with monkeypatch.context() as nested:
                    nested.setattr(Path, "rename", rename)
                    complete(run(), 6)
        rename(work, target)
        raise OSError("lost rename response")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", compete)
        complete(run(), 8)
    if failure != "summary":
        occupant = root / "nereids_fit_6"
        assert (occupant / "notes" if spatial else occupant).read_bytes() == b"other"
    assert all(p.read_bytes() == value for p, value in earlier.items())
    before = contents()
    names = set(root.iterdir())
    original_open = Path.open

    def fail(*args, **kwargs):
        if failure == "archive":
            Path(args[0]).write_bytes(b"partial")
        raise OSError(f"{failure} failed")

    @contextmanager
    def fail_summary(path):
        if step == "open":
            fail()
        with original_open(path, "x") as stream:
            if step == "short":
                write = stream.write
                stream.write = lambda text: write(text[:3])
            yield stream
        fail()

    def intercept(path, mode="r", *args, **kwargs):
        if path.name == summary and mode == "x":
            return fail_summary(path)
        return original_open(path, mode, *args, **kwargs)

    faults = {"fit": (server, "_execute", fail), "archive": (np, "savez_compressed", fail),
              "summary": (Path, "open", intercept)}
    for step in ("open", "short", "close") if failure == "summary" else (failure,):
        with monkeypatch.context() as patch:
            patch.setattr(*faults[failure])
            error = run()["error"]
        reason = "Incomplete summary write" if step == "short" else f"{failure} failed"
        if failure == "fit":
            assert error == reason and set(root.iterdir()) == names
        else:
            work, = set(root.iterdir()) - names
            assert work.name.startswith(".nereids-") and list(work.iterdir()) == [work / archive]
            assert error == f"{reason}. Check {work}."
            names.add(work)
            if failure == "summary":
                with np.load(work / archive) as result:
                    np.testing.assert_allclose(result["transmission"], .45)
            else:
                assert (work / archive).read_bytes() == b"partial"
        assert all(p.read_bytes() == value for p, value in before.items())

    if failure == "fit":
        def deny(*args):
            raise PermissionError("blocked")

        with monkeypatch.context() as patch:
            patch.setattr(Path, "rename", deny)
            failed = run()
        work, = root.glob(".nereids-*")
        assert failed["error"] == (f"blocked. Look for the completed fit in {work} or the newest "
                                   f"nereids_fit folder in {root}.")
        assert set(work.iterdir()) == {work / archive, work / summary}
        with monkeypatch.context() as patch:
            patch.setattr(server, "_execute", fail)
            patch.setattr(Path, "rmdir", deny)
            failed = run()
        empty, = set(root.glob(".nereids-*")) - {work}
        assert failed["error"] == f"fit failed. Check {empty}."
        assert not list(empty.iterdir())
        mkdir = Path.mkdir

        def deny_work(path, *args, **kwargs):
            if path.name.startswith(".nereids-"):
                deny()
            return mkdir(path, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "mkdir", deny_work)
            patch.setattr(server, "_execute", lambda *args: pytest.fail("fit started before mkdir"))
            assert run()["error"] == "blocked"
            patch.setattr(Path, "mkdir", mkdir)
            patch.setattr(Path, "iterdir", deny)
            assert run()["error"] == "blocked"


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
    if not is_transmission:
        arrays["pc_ratio"] = 1.
    if case in {"counts", "counts_map"}:
        fit["incident_flux"] = [[90., 1.], [91., 2.]]
    if case == "counts_map":
        fit["keep_map_spectra"] = True
    if case == "transmission":
        arrays["uncertainty"][:] = .5
    if case == "transmission_map":
        arrays["transmission"][0] -= .02
        arrays["transmission"][2] += .02
    if case == "missing_edges":
        del arrays["tof_edges_us"]
        fit["bin_edges_us"] = edges_us.tolist()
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
        config["data"].update(energy_key=None, mask_key=None, sample_key="unused")
        config["library"] = "jeff3.3"
    else:
        config["data"].update(energy_key="unused", uncertainty_key="unused", open_beam_key=None)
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
        assert not any(w.startswith("Not used") for w in result["provenance"].get("warnings", []))
        assert validation["warnings"] == dry["validation"]["warnings"] == result.get("warnings", [])
        assert validation["mode"] == mode
        assert ("count_errors" in result) == (case == "counts")
        if case == "counts":
            assert result["count_errors"]["pairs"] == [2, 1]
            assert "smaller second error" in result["count_errors"]["note"]
            assert result["count_errors"]["estimates"][0]["unit"] == "atoms/barn"
            assert result["count_errors"]["estimates"][2]["poisson_se"] > 0
        assert result["provenance"]["endf_library"] == ("JEFF-3.3" if is_transmission else None)
        assert json.loads(Path(run["summary_json"]).read_text())["results"]["provenance"] == result["provenance"]
        if not is_transmission:
            assert "Beam spectrum" in validation["warnings"][0]
        if mode == "density_map":
            from _mcp_map import check_map
            check_map(tmp_path, config, arrays, is_transmission)
        if case == "counts_map":
            fit["isotopes"] = []
            path.write_text("---\n" + json.dumps(config) + "\n---\n")
            rejection = _check_refusal(path, "fit.isotopes")
            assert server.process_resonance_dataset(str(path))["error"] == rejection["errors"][0]
        if case == "counts":
            for value in (["10.1"], [10., 10.1]):
                np.savez(tmp_path / "measurement.npz", flight_path_m=value, **arrays)
                assert "Discarded invalid NPZ.flight_path_m" in server.validate_resonance_dataset(str(path))["warnings"][0]
            np.savez(tmp_path / "measurement.npz", flight_path_m=[10.1], **arrays)
            warning = server.process_resonance_dataset(str(path))["results"]["warnings"][0]
            assert "NPZ = 10.1 m" in warning and "Using 10.0 m" in warning
            assert warning in server.validate_resonance_dataset(str(path))["warnings"]
            np.savez(tmp_path / "measurement.npz", **arrays)
            del config["data"]["flight_path_m"]
            for key in ("selection", "unknown_setting"):
                config["fit"] = {key: None, "resolution": "none"}
                path.write_text("---\n" + json.dumps(config) + "\n---\n")
                validation = _check_refusal(path, key)
                assert validation["mode"] == mode and validation["data_kind"] == kind
                assert validation["data_paths"] and validation["isotopes"] == [IRON]
        if case == "transmission":
            assert "may bias" in validation["warnings"][0]
            assert result["bin_averaged"]
            for key in ("mask_key", "edges_key", "uncertainty_key", "energy_key"):
                invalid = dict(config, data=config["data"] | {key: "misspelled"})
                path.write_text("---\n" + json.dumps(invalid) + "\n---\n")
                _check_refusal(path, "misspelled")
            np.savetxt(tmp_path / "spec.txt", [[51., .8], [50., .9]])
            data = config["data"] | dict(path="spec.txt", uncertainty_key="missing_sigma", uncertainty=.1)
            path.write_text("---\n" + json.dumps(dict(config, data=data)) + "\n---\n")
            _check_refusal(path, "missing_sigma")
            del fit["temperature_k"]
            path.write_text("---\n" + json.dumps({"tool": "nereids", "analysis": config}) + "\n---\n")
            assert "temperature" in server.validate_resonance_dataset(str(path))["errors"][0]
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
                    np.testing.assert_array_equal(archive["uniform_fallback_bins_map"], [[0, 0]])
                    assert archive["expected_open"].shape == archive["expected_sample"].shape == shape
                    assert np.all(archive["expected_open"] > 0.)
            assert (result["n_converged"], result["n_failed"]) == (2, 0)
            if is_transmission:
                np.savez(tmp_path / "points.npz", energies_ev=energies,
                         transmission=arrays["transmission"], uncertainty=arrays["uncertainty"])
                points = dict(config, data=dict(config["data"], path="points.npz"))
                _check_map_exclusions(tmp_path, points, energies)
                centres = energy_at((edges_us[:-1] + edges_us[1:]) / 2, flight_path_m)
                _check_map_exclusions(tmp_path, config, centres)
                from nereids.analysis import _policy
                from nereids.mcp import workflow
                fit_map = workflow.fit_map

                def retained(*args, **kwargs):
                    report = fit_map(*args, **kwargs)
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
        else:
            with np.load(result["output_npz"]) as archive:
                np.testing.assert_allclose(archive["fitted_densities"], [0.])
    else:
        assert validation["errors"] == dry["validation"]["errors"] == [run["error"]]


def _check_map_exclusions(root, config, energies):
    path = root / "analysis.json"
    axes, ranges = [], []
    for excluded in ([True, False, False],
                     [[[True, True]], [[False, False]], [[False, False]]],
                     [[[True, False]], [[False, False]], [[False, False]]]):
        path.write_text(json.dumps(dict(config, fit=dict(config["fit"], excluded=excluded))))
        run = server.process_resonance_dataset(str(path))
        assert run["success"], run
        summary = json.loads(Path(run["summary_json"]).read_text())["results"]
        ranges.append(summary["energy_range_ev"])
        with np.load(run["results"]["output_npz"]) as archive:
            axes.append(archive["energies_ev"])
    high, mid, low = energies
    np.testing.assert_allclose(axes, [[np.nan, mid, low], [np.nan, mid, low], [high, mid, low]])
    np.testing.assert_allclose(ranges, [[low, mid], [low, mid], [low, high]])


def _check_cube_mean(tmp_path, monkeypatch):
    from nereids.analysis import spectrum
    from nereids.mcp import workflow

    np.savez(tmp_path / "roi.npz", energies_ev=[52., 51., 50.],
             transmission=[[[2., 4.]], [[5., 99.]], [[99., 99.]]],
             uncertainty=[[[3., 4.]], [[7., np.inf]], [[np.inf, np.inf]]])
    manifest = {"frontmatter": {"analysis": {"isotopes": [IRON], "data": {
        "path": "roi.npz", "kind": "transmission", "flight_path_m": 10.}}}}
    args, *_ = workflow._inputs(tmp_path, manifest, False)
    observed = spectrum(*args[:2])
    np.testing.assert_allclose(observed.values[:2], [3., 5.])
    np.testing.assert_allclose(observed.uncertainty[:2], [2.5, 7.])
    np.testing.assert_array_equal(observed.missing, [False, False, True])
    values = np.broadcast_to([[[.8, .1, .2]]], (3, 1, 3)).copy()
    values[1, 0, :] = np.nan
    np.savez(tmp_path / "roi.npz", energies_ev=[52., 51., 50.], transmission=values,
             dead_pixels=np.array([[0, 1, 0]], dtype=np.uint8), detected_dead_pixels=[[False, False, True]])
    config = manifest["frontmatter"]["analysis"]
    config["fit"] = {"fix_densities": True, "temperature_k": 0.}
    with pytest.raises(ValueError, match="unweighted"):
        workflow._process_single_spectrum(tmp_path, manifest, None)
    config["data"]["unweighted"] = True
    with pytest.raises(ValueError, match="instrument response"):
        workflow._process_single_spectrum(tmp_path, manifest, None)
    config["resolution"] = {"kind": "none"}
    fit = workflow._process_single_spectrum(tmp_path, manifest, tmp_path)
    assert fit["provenance"]["settings"]["instrument"] == "None"
    assert fit["normalization"][0] == pytest.approx(.8)
    dry = workflow._process_single_spectrum(tmp_path, manifest, None)
    assert dry["region_warning"] == fit["region_warning"] and dry["termination"] == fit["termination"]
    assert fit["errors_scaled_by_residual_variance"]
    with np.load(tmp_path / "nereids_spectrum_fit.npz") as archive:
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
    with np.load(tmp_path / "nereids_spectrum_fit.npz") as archive:
        assert archive["scattering_warning"].item() == low["scattering_limit"]["warning"]
    config["data"]["path"] = "roi.npz"
    mapped = workflow._process_density_map(tmp_path, manifest, tmp_path, None)
    assert mapped["status_counts"]["masked"] == 2
    assert mapped["region_warning"].startswith("Omitted 1 missing transmission value.")
    dry = workflow._process_density_map(tmp_path, manifest, None, None)
    assert dry["region_warning"] == mapped["region_warning"] and dry["status_counts"] == mapped["status_counts"]
    clear = [[False] * 3]
    for key, expected in (("dead_pixels", [[False, False, True]]), ("detected_dead_pixels", [[False, True, False]])):
        config["data"][key] = clear
        args, *_ = workflow._inputs(tmp_path, manifest, True)
        np.testing.assert_array_equal(args[0].pixel_mask, expected)
        del config["data"][key]
    assert mapped["n_converged"] == 1 and mapped["errors_scaled_by_residual_variance"]
    cropped = workflow._process_density_map(tmp_path, manifest, tmp_path, 1)
    assert cropped["density_maps"][0]["density_atoms_per_barn"]["shape"] == [1, 1]
    assert cropped["map_shape"] == [1, 1] and cropped["status_counts"]["masked"] == 0
    with np.load(cropped["output_npz"]) as out:
        np.testing.assert_array_equal(out["status"], [[1]])
    samples = np.broadcast_to([[[80, 0, 50]]], (3, 1, 3))
    np.savez(tmp_path / "counts.npz", sample_counts=samples, open_beam_counts=np.full_like(samples, 100),
             tof_edges_us=[98., 99., 100., 101.], dead_pixels=[[False, False, True]])
    config["data"] = dict(kind="counts", path="counts.npz", delay_us=0., flight_path_m=10.)
    with pytest.raises(ValueError, match="proton charges.*exposure ratio"):
        workflow._process_single_spectrum(tmp_path, manifest, None)
    config["data"].update(proton_charge_sample=2., proton_charge_ob=2.)
    fit = workflow._process_single_spectrum(tmp_path, manifest, tmp_path)
    assert fit["exposure_source"] == "charges" and fit["detected_count"] == 1
    assert fit["normalization"][0] == pytest.approx(.8)
    mapped = workflow._process_density_map(tmp_path, manifest, tmp_path, None)
    assert mapped["status_counts"]["masked"] == 2
    assert mapped["exposure_source"] == "charges" and mapped["detected_count"] == 1
    config["data"].update(detect_pixels=False, pc_ratio=1.)
    mapped = workflow._process_density_map(tmp_path, manifest, tmp_path, None)
    assert mapped["exposure_source"] == "explicit" and mapped["detected_count"] == 0

    samples = np.array([500_000_000, 1_500_000_016])[:, None, None]
    opened = np.full_like(samples, 1_000_000_000)
    np.savez(tmp_path / "counts.npz", sample_counts=samples, open_beam_counts=opened,
             tof_edges_us=[100., 101., 102.])
    config["fit"]["keep_map_spectra"] = True
    mapped = workflow._process_density_map(tmp_path, manifest, tmp_path, None)
    assert mapped["status_counts"]["fitted"] == 1 and mapped["n_converged"] == 0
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


def _check_nexus_flight_path(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import warnings
    import h5py
    from nereids.mcp import workflow

    data = dict(kind="nexus", sample_path="sample.h5", open_beam_path="beam.h5",
                delay_us=0., pc_ratio=1., detect_pixels=False)
    for name in ("sample", "beam"):
        with h5py.File(tmp_path / f"{name}.h5", "w") as f:
            hist = f.create_group("entry/histogram")
            hist["counts"] = np.full((1, 1, 1, 22), 100 if name == "beam" else 70, dtype=np.uint64)
            hist["time_of_flight"] = np.linspace(97000., 108000., 23)
            f["entry"].attrs["flight_path_m"] = 10.
    for mode in ("single_spectrum", "density_map"):
        path = tmp_path / "analysis.json"
        fit = dict(fix_densities=True, temperature_k=0., incident_flux=[[90., 1.], [91., 2.]])
        if mode == "density_map":
            data["path"] = "."
        path.write_text(json.dumps(dict(mode=mode, isotopes=[IRON], resolution="none", data=data, fit=fit)))
        with pytest.warns(UserWarning, match="Time-of-flight axis unit missing"):
            dry = server.process_resonance_dataset(str(path), dry_run=True)
            run = server.process_resonance_dataset(str(path))
        notes = [f"{arm}. Time-of-flight axis unit missing. Read as nanoseconds." for arm in ("Sample", "Open beam")]
        table, = run["results"]["warnings"]
        assert "Beam spectrum" in table
        assert dry["validation"]["warnings"] == run["validation_warnings"] == notes + [table]
        saved = json.loads(Path(run["summary_json"]).read_text())["results"]
        assert saved["provenance"]["time_notes"] == notes
        if mode == "density_map":
            assert run["results"]["data_path"] == str(tmp_path)
            assert saved["data_path"] is None
            assert tmp_path.name.encode() not in Path(run["summary_json"]).read_bytes()
            data["path"] = path.name
            path.write_text(json.dumps(dict(mode=mode, isotopes=[IRON], resolution="none", data=data, fit=fit)))
            with pytest.warns(UserWarning, match="Time-of-flight axis unit missing"):
                ignored = server.process_resonance_dataset(str(path))
            assert json.loads(Path(ignored["summary_json"]).read_text())["results"]["data_path"] is None
            del data["path"]

    from _mcp_geometry import check_lengths
    check_lengths(tmp_path, path, mode, data, fit, IRON, _check_refusal)
    for fault in (dict(open_beam_path="missing.h5"), dict(mask_path="missing.npy")):
        path.write_text(json.dumps(dict(mode=mode, isotopes=[IRON], resolution="none", data=data | fault)))
        with pytest.warns(UserWarning, match="Time-of-flight axis unit missing") as caught:
            refused = server.process_resonance_dataset(str(path))
            dry = server.process_resonance_dataset(str(path), dry_run=True)
        assert "sample.h5" in str(caught[0].message)
        assert notes[0] in refused["error"] and notes[0] in dry["validation"]["errors"][0]
        assert next(iter(fault.values())) in refused["error"]
    event_file = tmp_path / "events.h5"
    with h5py.File(event_file, "w") as f:
        h = f.create_group("entry/neutrons")
        h["event_time_offset"] = [np.nan, 97.]
        h["x"] = h["y"] = [0., 0.]
    with pytest.warns(UserWarning, match="events.h5.*No events.*add the units attribute"):
        workflow.nereids.load_nexus_events(str(event_file), 1, 97., 108., 1, 1)
    with h5py.File(event_file, "r+") as f:
        f["entry/neutrons/event_time_offset"].attrs["units"] = "us"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        labelled = workflow.nereids.load_nexus_events(str(event_file), 1, 97., 108., 1, 1)
    assert labelled.time_note is None and labelled.event_kept == 1

    data["open_beam_path"] = data["sample_path"]
    path.write_text(json.dumps(dict(mode=mode, isotopes=[IRON], resolution="none", data=data,
                                    fit=dict(fix_densities=True, temperature_k=0.))))
    for distance in (0., -1., np.nan, np.inf, 40.):
        with h5py.File(tmp_path / "sample.h5", "r+") as f:
            f["entry"].attrs["flight_path_m"] = distance
            f["entry/histogram/time_of_flight"][:] = np.linspace(97., 108., 23)
        with pytest.warns(UserWarning, match="add the units attribute" if distance == 40. else "Invalid flight path"):
            refused = server.process_resonance_dataset(str(path))
            dry = server.process_resonance_dataset(str(path), dry_run=True)
        expected = "add the units attribute" if distance == 40. else "Invalid flight path"
        assert expected in refused["error"] and expected in dry["validation"]["errors"][0]

    def load(path, **kwargs):
        sample = Path(path).name == "sample.h5"
        return SimpleNamespace(time_note=None, counts=np.full((4, 1, 4), 10), tof_edges_us=np.arange(97., 102.),
                               dead_pixels=np.array([[sample, not sample, False, False]]), _flight_paths=[])
    monkeypatch.setattr(workflow.nereids, "load_nexus_histogram", load)
    manifest = {"frontmatter": {"analysis": {"isotopes": [IRON], "data": {
        "kind": "nexus", "sample_path": "sample.h5", "open_beam_path": "beam.h5"}}}}
    with pytest.raises(ValueError, match="flight_path_m"):
        workflow._process_density_map(tmp_path, manifest, None, None)
    config = manifest["frontmatter"]["analysis"]
    meta = config["data"]
    meta.update(flight_path_m=10., delay_us=0., pc_ratio=1., detect_pixels=False, mask_key="unused")
    user = np.array([[0, 0, 1, 0]], dtype=np.uint8)
    np.save(tmp_path / "mask.npy", user)
    for key, value in (("mask_path", "mask.npy"), ("pixel_mask", user.tolist())):
        meta[key] = value
        for spatial in (False, True):
            args, *_ = workflow._inputs(tmp_path, manifest, spatial)
            np.testing.assert_array_equal(args[0].pixel_mask, [[True, True, True, False]])
        del meta[key]
    np.savez(tmp_path / "extra.npz", custom=user, dead_pixels=np.zeros_like(user))
    meta.update(path="extra.npz", mask_key="custom")
    args, *_ = workflow._inputs(tmp_path, manifest, True)
    np.testing.assert_array_equal(args[0].pixel_mask, [[True, True, True, False]])
    for fault in (dict(mask_key="missing_mask"), dict(mask_path="missing-mask.npy"), dict(dead_pixels=user.tolist(), pixel_mask=[[False] * 4]),
                  dict(pixel_mask=[["false"] * 4]), dict(detected_dead_pixels=[[2] * 4]),
                  dict(dead_pixels=[[1.5] * 4]), dict(pixel_mask=[[float("nan")] * 4])):
        config["data"] = meta | fault
        path = tmp_path / "analysis.json"
        path.write_text(json.dumps(dict(config, mode="density_map", resolution="none")))
        _check_refusal(path, "mask")
        refused = server.process_resonance_dataset(str(path))
        assert not refused["success"] and "mask" in refused["error"]


def _check_reference_density():
    from _mcp_values import check_reference
    reference = [dict(IRON, initial_density=.00015)]
    geometry = dict(t0_us=[0., -.2, .2], flight_path_m=10., resolution="none", temperature_k=0.)
    for tool, args, config in [
        (server.calibrate_counts, ([100, 100], [100, 100], [99., 100., 101.]), dict(geometry, c=1.)),
        (server.calibrate_transmission, ([99.5, 100.5], [1., 1.], [.02, .02]), geometry),
    ]:
        with pytest.raises(ValueError, match="fit.*10.0.*resolution.*10.1"):
            tool(*args, reference, dict(config, resolution=dict(kind="gaussian", flight_path_m=10.1)))
        expected = tool(*args, reference, config)
        check_reference(tool, args, config, IRON, expected)
        assert list(expected["fit_statistics"]["standard_errors"]) == expected["calibration"]["covariance_roles"]
        options = dict(config, selection={"Pixel": [0, 0]}, progress=None, prediction=[], keep_map_spectra=True)
        assert tool(*args, reference, options) == expected
        if tool is server.calibrate_counts:
            for energies in (None, [51., 50.]):
                with pytest.raises(server.nereids.AnalysisError, match="Measured detector") as exc:
                    tool(*args, reference, dict(config, energies=energies))
                assert exc.value.kind == "Input"
            for extra in (dict(bin_edges_us=args[2]), dict(bin_edges_us=args[2], energies=None)):
                with pytest.raises(TypeError, match="bin_edges_us"):
                    tool(*args, reference, config | extra)
            del config["t0_us"]
            with pytest.raises(TypeError, match="t0_us"):
                tool(*args, reference, dict(config, nominal_time=0., flight_path_m=[10., 9., 11.]))
    stats = server.calibrate_transmission(
        [99.5, 100.5, 101.5], [1., 0., 0.], [.02, 0., .02], reference, dict(geometry, normalization=[1., 0., 0.]))["fit_statistics"]
    assert stats["region_warning"].startswith("Omitted 1 missing transmission value.")
    assert "measured zero-count bins" in stats["region_warning"]
    assert stats["degrees_of_freedom"] == 1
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
