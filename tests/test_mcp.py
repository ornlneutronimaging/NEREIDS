"""Tests for the NEREIDS MCP server tools.

Tests call tool functions directly (not via the MCP protocol) to avoid
async complexity and FastMCP version-specific call_tool behavior.
The functions are plain Python under the @mcp.tool() decorator, so
direct invocation validates all business logic.
"""

import io
import json
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

fastmcp = pytest.importorskip("fastmcp")

import nereids
from nereids.mcp.server import (
    _load_tpx1_pair,
    _registry,
    compute_cross_sections,
    compute_transmission,
    extract_resonance_manifest,
    forward_model,
    get_resonance_parameters,
    list_isotopes,
    load_endf,
    process_resonance_dataset,
    validate_resonance_dataset,
)

from _fixtures import _synthetic_u238_entry, _write_tpx1_run


def _load_endf_or_skip(**kwargs):
    """Call the load_endf tool, skipping the test when the IAEA site cannot be reached."""
    try:
        return load_endf(**kwargs)
    except ConnectionError as exc:
        pytest.skip(f"IAEA ENDF service unreachable: {exc}")


@pytest.fixture(autouse=True)
def clear_registry():
    """Clear the isotope registry before each test."""
    _registry.clear()
    yield
    _registry.clear()


# ---------------------------------------------------------------------------
# list_isotopes
# ---------------------------------------------------------------------------


class TestListIsotopes:
    def test_iron(self):
        result = list_isotopes(z=26)
        assert len(result) >= 4  # Fe has 4 stable isotopes
        symbols = [entry["symbol"] for entry in result]
        assert "Fe-56" in symbols

    def test_uranium(self):
        result = list_isotopes(z=92)
        assert len(result) >= 3  # U-234, U-235, U-238
        mass_numbers = [entry["a"] for entry in result]
        assert 238 in mass_numbers

    def test_return_structure(self):
        result = list_isotopes(z=1)
        assert len(result) >= 1
        entry = result[0]
        assert "z" in entry
        assert "a" in entry
        assert "symbol" in entry
        assert "abundance" in entry
        assert entry["z"] == 1


# ---------------------------------------------------------------------------
# load_endf
# ---------------------------------------------------------------------------


class TestLoadEndf:
    def test_load_fe56(self):
        result = _load_endf_or_skip(isotope="Fe-56")
        assert result["z"] == 26
        assert result["a"] == 56
        assert result["n_resonances"] > 0
        assert "Fe-56" in _registry

    def test_load_invalid_isotope(self):
        with pytest.raises(ValueError, match="Cannot parse"):
            load_endf(isotope="invalid")

    def test_load_stores_in_registry(self):
        assert "U-238" not in _registry
        _load_endf_or_skip(isotope="U-238")
        assert "U-238" in _registry

    def test_return_structure(self):
        result = _load_endf_or_skip(isotope="Fe-56")
        for key in ("isotope", "z", "a", "n_resonances", "scattering_radius",
                     "target_spin", "l_values", "has_unevaluated_ranges"):
            assert key in result, f"Missing key: {key}"

    def test_lrf7_isotope_loads(self):
        """W-182 (LRF=7 + URR in ENDF/B-VIII.1) loads; its URR span is flagged.

        The library is pinned so this asserts against a fixed evaluation
        rather than whatever the tool's default library becomes; requires
        network on a cold cache, like the other live-download tests in this
        suite.
        """
        result = _load_endf_or_skip(isotope="W-182", library="endf8.1")
        assert result["n_resonances"] == 312
        assert result["has_unevaluated_ranges"] is True

    def test_mixed_evaluation_reports_skipped_ranges(self):
        """A mixed evaluation (U-238: resolved RM + URR) flags its skipped span.

        The URR range is parsed-and-skipped, so load_endf must set
        has_unevaluated_ranges and list the skipped URR span in skipped_ranges.
        """
        result = _load_endf_or_skip(isotope="U-238")
        assert result["has_unevaluated_ranges"] is True
        assert isinstance(result["skipped_ranges"], list)
        assert result["skipped_ranges"], "skipped_ranges must be non-empty"
        assert any("LRU=2" in span for span in result["skipped_ranges"])


# ---------------------------------------------------------------------------
# get_resonance_parameters
# ---------------------------------------------------------------------------


class TestGetResonanceParameters:
    def test_loaded_isotope(self):
        _load_endf_or_skip(isotope="Fe-56")
        result = get_resonance_parameters(isotope="Fe-56")
        assert result["z"] == 26
        assert result["a"] == 56
        assert result["awr"] > 50  # ~55.845

    def test_not_loaded(self):
        with pytest.raises(ValueError, match="not loaded"):
            get_resonance_parameters(isotope="U-238")

    def test_reports_unevaluated_ranges(self):
        _load_endf_or_skip(isotope="U-238")
        result = get_resonance_parameters(isotope="U-238")
        assert result["has_unevaluated_ranges"] is True
        assert any("LRU=2" in span for span in result["skipped_ranges"])


# ---------------------------------------------------------------------------
# compute_cross_sections
# ---------------------------------------------------------------------------


class TestComputeCrossSections:
    def test_basic(self):
        _load_endf_or_skip(isotope="Fe-56")
        result = compute_cross_sections(
            isotope="Fe-56", energy_min=1.0, energy_max=100.0, n_points=100,
        )
        assert len(result["energies"]) == 100
        assert len(result["total"]) == 100
        assert len(result["elastic"]) == 100
        assert len(result["capture"]) == 100
        assert len(result["fission"]) == 100
        assert all(v >= 0 for v in result["total"])

    def test_not_loaded(self):
        with pytest.raises(ValueError, match="not loaded"):
            compute_cross_sections(isotope="Fe-56")


# ---------------------------------------------------------------------------
# compute_transmission
# ---------------------------------------------------------------------------


class TestComputeTransmission:
    def test_basic(self):
        _load_endf_or_skip(isotope="Fe-56")
        result = compute_transmission(
            isotope="Fe-56", thickness=0.01,
            energy_min=1.0, energy_max=100.0, n_points=50,
        )
        assert len(result["transmission"]) == 50
        # Transmission should be between 0 and 1
        assert all(0 <= v <= 1 for v in result["transmission"])

    def test_zero_thickness(self):
        _load_endf_or_skip(isotope="Fe-56")
        result = compute_transmission(
            isotope="Fe-56", thickness=0.0,
            energy_min=1.0, energy_max=100.0, n_points=50,
        )
        # Zero thickness -> transmission = 1.0
        assert all(abs(v - 1.0) < 1e-12 for v in result["transmission"])

    def test_not_loaded(self):
        with pytest.raises(ValueError, match="not loaded"):
            compute_transmission(isotope="Fe-56", thickness=0.01)


# ---------------------------------------------------------------------------
# forward_model (multi-isotope)
# ---------------------------------------------------------------------------


class TestForwardModel:
    def test_single_isotope(self):
        _load_endf_or_skip(isotope="Fe-56")
        result = forward_model(
            isotopes=[{"isotope": "Fe-56", "thickness": 0.01}],
            energy_min=1.0, energy_max=100.0, n_points=50,
        )
        assert len(result["transmission"]) == 50
        assert all(0 <= v <= 1 for v in result["transmission"])

    def test_multi_isotope(self):
        _load_endf_or_skip(isotope="Fe-56")
        _load_endf_or_skip(isotope="U-238")
        result = forward_model(
            isotopes=[
                {"isotope": "Fe-56", "thickness": 0.01},
                {"isotope": "U-238", "thickness": 0.001},
            ],
            energy_min=1.0, energy_max=50.0, n_points=50,
        )
        assert len(result["transmission"]) == 50

    def test_not_loaded(self):
        with pytest.raises(ValueError, match="not loaded"):
            forward_model(
                isotopes=[{"isotope": "Fe-56", "thickness": 0.01}],
            )



# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


class TestInputValidation:
    def test_compute_cross_sections_invalid_energy(self):
        """Energy validation catches bad inputs."""
        _load_endf_or_skip(isotope="Fe-56")
        with pytest.raises(ValueError, match="energy_min"):
            compute_cross_sections("Fe-56", energy_min=-1.0)
        with pytest.raises(ValueError, match="n_points"):
            compute_cross_sections("Fe-56", n_points=0)
        with pytest.raises(ValueError, match="energy_min.*less than"):
            compute_cross_sections("Fe-56", energy_min=100.0, energy_max=1.0)

    def test_compute_transmission_invalid_thickness(self):
        _load_endf_or_skip(isotope="Fe-56")
        with pytest.raises(ValueError, match="thickness"):
            compute_transmission("Fe-56", thickness=-1.0)

    def test_forward_model_missing_key(self):
        _load_endf_or_skip(isotope="Fe-56")
        with pytest.raises(ValueError, match="thickness"):
            forward_model([{"isotope": "Fe-56"}])  # missing thickness

    def test_list_isotopes_invalid_z(self):
        with pytest.raises(ValueError, match="z must be"):
            list_isotopes(0)




# ---------------------------------------------------------------------------
# Manifest-driven workflow tools
# ---------------------------------------------------------------------------


def _save_npz_any_keys(path, arrays):
    """Write an NPZ whose keys are never valid kwargs for np.savez."""
    with zipfile.ZipFile(path, "w") as zf:
        for key, array in arrays.items():
            buffer = io.BytesIO()
            np.save(buffer, np.asarray(array), allow_pickle=False)
            zf.writestr(f"{key}.npy", buffer.getvalue())


def _write_json_frontmatter_manifest(tmp_path, analysis):
    frontmatter = {
        "name": "synthetic-u238-mcp-demo",
        "description": "Synthetic U-238 resonance processing test",
        "tool": "nereids",
        "physics": "neutron-resonance",
        "version": "0.1.0",
        "analysis": analysis,
    }
    path = tmp_path / "manifest_intermediate.md"
    path.write_text(
        "---\n"
        + json.dumps(frontmatter, indent=2)
        + "\n---\n"
        + "# Synthetic NEREIDS MCP workflow\n"
    )
    return path


class TestCountsManifest:
    """Routing oracle for the counts-only process_resonance_dataset workflow."""

    @staticmethod
    def _calibration_block():
        return {
            "t0_us": 3.0,
            "flight_path_m": 25.0,
            "pulse": {
                "alpha0": 0.35,
                "alpha1": 0.05,
                "beta0": 0.25,
                "beta1": 0.0,
                "r": 0.15,
                "fwhm_squared_us2": 0.0,
                "energy_span_ev": [1.0, 200.0],
            },
        }

    @staticmethod
    def _counts_npz(tmp_path, bins=6):
        edges = np.linspace(200.0, 400.0, bins + 1)
        np.savez(
            tmp_path / "counts.npz",
            time_edges_us=edges,
            open_beam_counts=np.full(bins, 100.0),
            sample_counts=np.full(bins, 80.0),
        )

    def _analysis(self, mode="single_spectrum", **fit):
        block = {
            "mode": mode,
            "data": {"kind": "counts_npz", "path": "counts.npz"},
            "calibration": self._calibration_block(),
            "isotopes": [_synthetic_u238_entry()],
            "fit": {"fit_domain": "counts", "normalization": 1.0},
        }
        block["fit"].update(fit)
        return block

    @staticmethod
    def _fake_fit():
        region = SimpleNamespace(
            densities=[0.001],
            temperature_k=293.6,
            thickness_variance=0.04,
            capture_gammas=0.2,
            in_scatter=0.6,
            timing_offset_us=0.25,
            background=[0.01, 0.02, 0.0, 0.0, 0.0],
            gamma_transmission=0.7,
            overdispersion=[1.0, None],
        )
        return SimpleNamespace(
            regions=[region],
            covariance=None,
            deviance=1.0,
            converged=True,
            normalization=1.0,
            t0_us=3.0,
            flight_path_m=25.0,
            time_background=[0.0, 0.0, 1.0],
            room_background=0.0,
            alpha=[0.35, 0.05],
            beta=[0.25, 0.0],
            r=0.15,
            fwhm_squared_us2=0.0,
            r_high=0.3,
            detector_tail=(0.1, 1.5),
            spread_share=0.05,
        )

    def test_extract_and_validate_manifest(self, tmp_path):
        self._counts_npz(tmp_path)
        manifest = _write_json_frontmatter_manifest(tmp_path, self._analysis())
        extracted = extract_resonance_manifest(str(manifest))
        assert extracted["manifest_path"]
        assert validate_resonance_dataset(str(manifest))["valid"] is True

    def test_counts_with_resolution_rejected(self, tmp_path):
        self._counts_npz(tmp_path)
        analysis = self._analysis()
        analysis["resolution"] = {
            "kind": "gaussian",
            "flight_path_m": 25.0,
            "delta_t_us": 1.0,
            "delta_l_m": 0.0,
        }
        manifest = _write_json_frontmatter_manifest(tmp_path, analysis)
        report = validate_resonance_dataset(str(manifest))
        assert report["valid"] is False
        assert any(
            "counts input with instrument resolution" in error
            for error in report["errors"]
        )

    def test_transmission_kind_rejected(self, tmp_path):
        self._counts_npz(tmp_path)
        analysis = self._analysis()
        analysis["data"]["kind"] = "transmission_npz"
        manifest = _write_json_frontmatter_manifest(tmp_path, analysis)
        assert validate_resonance_dataset(str(manifest))["valid"] is False

    def test_process_single_spectrum_routes_to_fit_counts(self, tmp_path, monkeypatch):
        self._counts_npz(tmp_path)
        analysis = self._analysis(debye_temperature_k=240.0)
        analysis["calibration"]["pulse"]["detector_tail"] = [
            0.1,
            {"kind": "fitted", "value": 2.0},
        ]
        manifest = _write_json_frontmatter_manifest(tmp_path, analysis)
        calls = {}

        def fake_fit_counts(measurement, calibration):
            calls["measurement"] = measurement
            calls["calibration"] = calibration
            return self._fake_fit()

        monkeypatch.setattr(nereids, "fit_counts", fake_fit_counts)
        result = process_resonance_dataset(
            str(manifest), output_dir=str(tmp_path / "out")
        )
        assert result["success"] is True, result
        assert isinstance(calls["measurement"], nereids.Measurement)
        assert isinstance(calls["calibration"], nereids.Calibration)
        assert calls["measurement"].charge_ratio == 1.0
        lattice = calls["measurement"].regions[0].material.lattice
        assert lattice.effective_temperature_k(300.0) > 300.0
        assert result["results"]["mode"] == "single_spectrum"
        assert result["results"]["converged"] is True
        assert result["results"]["thickness_variance"] == 0.04
        assert result["results"]["capture_gammas"] == 0.2
        assert result["results"]["in_scatter"] == 0.6
        assert result["results"]["timing_offset_us"] == 0.25
        assert result["results"]["background"] == [0.01, 0.02, 0.0, 0.0, 0.0]
        assert result["results"]["gamma_transmission"] == 0.7
        assert result["results"]["overdispersion"] == [1.0, None]
        assert result["results"]["spread_share"] == 0.05
        assert result["results"]["r_high"] == 0.3
        assert calls["calibration"].pulse.r_high is None
        f, decay = calls["calibration"].pulse.detector_tail
        assert (f.kind, f.value, decay.kind, decay.value) == ("known", 0.1, "fitted", 2.0)
        assert result["results"]["detector_tail"] == [0.1, 1.5]

    @staticmethod
    def _tpx1_runs(tmp_path):
        frames = np.arange(48, dtype=float).reshape(6, 2, 4) % 5
        _write_tpx1_run(tmp_path / "sample", frames, triggers=40)
        _write_tpx1_run(tmp_path / "open", 2 * frames, triggers=60)
        import h5py
        for run, count in (("sample", 40), ("open", 60)):
            with h5py.File(tmp_path / f"{run}.nxs.h5", "w") as handle:
                handle["entry/duration"] = float(count)
                handle["entry/DASlogs/proton_charge/time"] = np.arange(count, dtype=float)
                handle["entry/DASlogs/proton_charge/value"] = np.ones(count)
        return {
            "kind": "tpx1_fits",
            "sample_path": "sample",
            "open_beam_path": "open",
            "sample_nexus": "sample.nxs.h5",
            "open_beam_nexus": "open.nxs.h5",
            "binning": 1,
        }

    def test_tpx1_single_spectrum_retains_each_runs_first_hit_metadata(self, tmp_path, monkeypatch):
        analysis = self._analysis()
        analysis["data"] = self._tpx1_runs(tmp_path)
        analysis["data"]["roi"] = {"x0": 1, "y0": 0, "width": 1, "height": 1}
        manifest = _write_json_frontmatter_manifest(tmp_path, analysis)
        assert validate_resonance_dataset(str(manifest))["valid"] is True
        captured = {}

        def fit(measurement, calibration):
            captured["region"] = measurement.regions[0]
            return self._fake_fit()

        monkeypatch.setattr(nereids, "fit_counts", fit)
        result = process_resonance_dataset(str(manifest))
        assert result["success"], result
        for run, folder in (("sample", "sample"), ("open", "open")):
            counts, edges, shutters = nereids.load_fits_run(str(tmp_path / folder))
            got = getattr(captured["region"], f"{run}_first_hit")
            assert got.shutters == [(a, b, int(n)) for a, b, n in shutters]
            assert getattr(captured["region"], f"{run}_live") is None
        saved = np.load(result["results"]["output_npz"], allow_pickle=False)
        assert json.loads(str(saved["sample_first_hit"]))["shutters"] == [list(s) for s in captured["region"].sample_first_hit.shutters]
        # An exported spectrum keeps its law when it is read as counts_npz.
        analysis["data"] = {"kind": "counts_npz", "path": result["results"]["output_npz"]}
        replay = process_resonance_dataset(str(_write_json_frontmatter_manifest(tmp_path, analysis)))
        assert replay["success"], replay
        assert [list(s) for s in captured["region"].sample_first_hit.shutters] == json.loads(str(saved["sample_first_hit"]))["shutters"]

    def test_tpx1_single_spectrum_rejects_pixel_pooling(self, tmp_path):
        analysis = self._analysis()
        analysis["data"] = self._tpx1_runs(tmp_path)
        result = process_resonance_dataset(str(_write_json_frontmatter_manifest(tmp_path, analysis)))
        assert not result["success"]
        assert "one-pixel ROI" in str(result)

    def test_raw_first_hit_requires_a_complete_valid_beam_log(self, tmp_path):
        import h5py
        data = self._tpx1_runs(tmp_path)
        with pytest.raises(ValueError, match="data.sample_nexus.*complete NeXus"):
            _load_tpx1_pair(tmp_path, {**data, "sample_nexus": None})
        for key in ("sample_nexus", "open_beam_nexus"):
            analysis = self._analysis()
            analysis["data"] = {**data, key: None}
            report = validate_resonance_dataset(str(_write_json_frontmatter_manifest(tmp_path, analysis)))
            assert not report["valid"]
            assert any(f"data.{key}" in error for error in report["errors"])
        for values in (np.zeros(40), np.ones(39), np.ones(41),
                       np.full(40, np.nan), np.full(40, np.inf), np.full(40, -1.)):
            with h5py.File(tmp_path / "sample.nxs.h5", "w") as handle:
                handle["entry/duration"] = float(len(values))
                handle["entry/DASlogs/proton_charge/time"] = np.arange(len(values), dtype=float)
                handle["entry/DASlogs/proton_charge/value"] = values
            with pytest.raises(ValueError):
                _load_tpx1_pair(tmp_path, data)
        with h5py.File(tmp_path / "sample.nxs.h5", "w") as handle:
            handle["entry/duration"] = 40.
            handle["entry/DASlogs/proton_charge/time"] = np.arange(40, dtype=float)
            handle["entry/DASlogs/proton_charge/value"] = np.r_[np.zeros(5), np.ones(35)]
        sample, _ = _load_tpx1_pair(tmp_path, data)
        assert sample[2][0][2] == 35

    def test_tpx1_run_pulses_are_refused_for_chunks_of_part_of_a_run(self, tmp_path):
        data = self._tpx1_runs(tmp_path)
        (tmp_path / "sample" / "run_0_115_ShutterCount.txt").write_text("0\t25\r\n1\t0\r\n")
        with pytest.raises(ValueError, match="cannot be split"):
            _load_tpx1_pair(tmp_path, {**data, "sample_nexus": "missing.nxs.h5"})

    def test_raw_pair_refuses_small_interior_edge_mismatch(self, tmp_path, monkeypatch):
        data = self._tpx1_runs(tmp_path)
        original = nereids.load_fits_run

        def shifted(path, *args, **kwargs):
            counts, edges, shutters = original(path, *args, **kwargs)
            if str(path).endswith("open"):
                edges = edges.copy()
                edges[1] += 1e-6
            return counts, edges, shutters

        monkeypatch.setattr(nereids, "load_fits_run", shifted)
        with pytest.raises(ValueError, match="edges must match exactly"):
            _load_tpx1_pair(tmp_path, data)

    def test_nexus_pair_refuses_small_interior_edge_mismatch(self, tmp_path, monkeypatch):
        analysis = self._analysis(mode="density_map")
        analysis["data"] = {
            "kind": "nexus_histogram",
            "sample_path": "sample.h5",
            "open_beam_path": "open.h5",
        }
        for name in ("sample.h5", "open.h5"):
            (tmp_path / name).touch()

        def load(path):
            edges = np.arange(1., 5.)
            if str(path).endswith("open.h5"):
                edges[1] += 1e-6
            return SimpleNamespace(counts=np.ones((3, 1, 1)), tof_edges_us=edges)

        monkeypatch.setattr(nereids, "load_nexus_histogram", load)
        called = []

        def measurement(**kwargs):
            called.append(kwargs)
            raise RuntimeError("unexpected fit construction")

        monkeypatch.setattr(nereids, "MapMeasurement", measurement)
        result = process_resonance_dataset(
            str(_write_json_frontmatter_manifest(tmp_path, analysis))
        )
        assert not called
        assert not result["success"] and "edges must match exactly" in str(result), result

    def test_tpx1_density_map_retains_shutters_and_pixel_counts(self, tmp_path, monkeypatch):
        analysis = self._analysis(mode="density_map")
        analysis["data"] = self._tpx1_runs(tmp_path)
        hot = np.arange(48, dtype=float).reshape(6, 2, 4) % 5
        hot[:, 0, 0] = 30.0
        _write_tpx1_run(tmp_path / "sample", hot, triggers=40)
        excluded = np.zeros((2, 4), dtype=bool)
        excluded[0, 0] = True
        np.savez(tmp_path / "masks.npz", excluded=excluded)
        analysis["data"]["path"] = "masks.npz"
        manifest = _write_json_frontmatter_manifest(tmp_path, analysis)
        captured = {}

        def build(**kwargs):
            captured.update(kwargs)
            raise RuntimeError("captured")

        monkeypatch.setattr(nereids, "MapMeasurement", build)
        process_resonance_dataset(str(manifest))
        for name, folder in (("sample", "sample"), ("open", "open")):
            counts, edges, shutters = nereids.load_fits_run(str(tmp_path / folder))
            assert captured[f"{name}_first_hit"].shutters == [(a, b, int(n)) for a, b, n in shutters]
            assert captured[f"{name}_live"] is None
        np.testing.assert_array_equal(captured["sample_counts"], hot)
        assert captured["excluded"][0, 0]

    def test_poisson_npz_spectrum_preserves_full_image_selection(self, tmp_path, monkeypatch):
        analysis = self._analysis()
        counts = np.arange(32, dtype=float).reshape(8, 2, 2) + 1
        np.savez(tmp_path / "ordinary.npz", sample_counts=counts, open_beam_counts=2*counts,
                 time_edges_us=np.arange(650., 659.), sample_live=np.full(8, 0.8))
        analysis["data"] = {"kind": "counts_npz", "path": "ordinary.npz",
                            "roi": {"x0": 1, "width": 1, "height": 1}}
        captured = []
        def fit(measurement, calibration):
            captured.append(measurement.regions[0])
            return self._fake_fit()
        monkeypatch.setattr(nereids, "fit_counts", fit)
        result = process_resonance_dataset(str(_write_json_frontmatter_manifest(tmp_path, analysis)))
        assert result["success"], result
        np.testing.assert_array_equal(captured[0].sample_counts, counts.sum(axis=(1, 2)))
        np.testing.assert_array_equal(captured[0].open_counts, 2*counts.sum(axis=(1, 2)))
        np.testing.assert_array_equal(captured[0].sample_live, np.full(8, 0.8))
        assert captured[0].pixels == 4

    @pytest.mark.parametrize("run", ["sample", "open"])
    @pytest.mark.parametrize("key", ["default", "s_eff", "unclaimed_exposure"])
    @pytest.mark.parametrize("first_hit", [False, True])
    def test_npz_map_rejects_unforwarded_exposure(self, tmp_path, monkeypatch, run, key, first_hit):
        analysis = self._analysis(mode="density_map")
        counts = np.ones((8, 1, 1))
        arrays = dict(sample_counts=counts, open_beam_counts=counts,
                      time_edges_us=np.arange(650., 659.))
        analysis["data"] = {"kind": "counts_npz", "path": "map.npz"}
        name = f"{run}_live" if key == "default" else key
        arrays[name] = np.full_like(counts, 0.5)
        if key == "s_eff":
            analysis["data"][f"{run}_live_key"] = key
        if first_hit:
            arrays["sample_first_hit"] = json.dumps({"shutters": [[650., 658., 1000]]})
        np.savez(tmp_path / "map.npz", **arrays)
        called = []
        def build(**kwargs):
            called.append(kwargs)
            raise RuntimeError("unexpected fit construction")
        monkeypatch.setattr(nereids, "MapMeasurement", build)
        result = process_resonance_dataset(str(_write_json_frontmatter_manifest(tmp_path, analysis)))
        assert not called
        assert not result["success"] and "exposure" in str(result), result

    @pytest.mark.parametrize("value", [True, "4", -1, 0.5, 2**53+1, None])
    @pytest.mark.parametrize("spatial", [False, True])
    def test_first_hit_metadata_rejects_invalid_exact_integers(self, value, spatial):
        from nereids.mcp.server import _npz_first_hit
        # A mixed image must be checked before numpy can coerce booleans or
        # round the integer above 2^53 into an admissible float.
        preceding = [[0.0, value]] if spatial else value
        if value is None and not spatial:
            preceding = {"invalid": 1}
        metadata = json.dumps({"shutters": [[650., 658., 1000]], "preceding_counts": preceding})
        with pytest.raises(ValueError, match="integer"):
            _npz_first_hit({"sample_first_hit": np.asarray(metadata)}, spatial=spatial)
        metadata = json.dumps({"shutters": [[650., 658., value]]})
        with pytest.raises(ValueError, match="integer"):
            _npz_first_hit({"sample_first_hit": np.asarray(metadata)}, spatial=spatial)

    def test_first_hit_npz_cannot_hide_pixel_pooling_with_pixels_one(self, tmp_path, monkeypatch):
        analysis = self._analysis()
        counts = np.arange(16, dtype=float).reshape(8, 1, 2)+1
        metadata = json.dumps({"shutters": [[650., 658., 1000]]})
        np.savez(tmp_path / "first-hit.npz", sample_counts=counts, open_beam_counts=counts,
                 time_edges_us=np.arange(650., 659.), pixels=1., sample_first_hit=metadata)
        analysis["data"] = {"kind": "counts_npz", "path": "first-hit.npz", "pixels": 1}
        called = []
        def fit(measurement, calibration):
            called.append(measurement.regions[0])
            return self._fake_fit()
        monkeypatch.setattr(nereids, "fit_counts", fit)
        result = process_resonance_dataset(str(_write_json_frontmatter_manifest(tmp_path, analysis)))
        assert not result["success"] and "one-pixel" in str(result)
        assert not called
        analysis["data"]["roi"] = {"x0": 1, "width": 1, "height": 1}
        result = process_resonance_dataset(str(_write_json_frontmatter_manifest(tmp_path, analysis)))
        assert result["success"], result
        np.testing.assert_array_equal(called[0].sample_counts, counts[:, 0, 1])

    def test_first_hit_map_selects_crop_history_with_roi_and_pixel_limit(self, tmp_path, monkeypatch):
        analysis = self._analysis(mode="density_map")
        counts = np.arange(48, dtype=float).reshape(8, 2, 3)
        history = np.array([[11, 12, 13], [21, 22, 23]], dtype=np.uint64)
        metadata = json.dumps({"shutters": [[649., 658., 1000]], "preceding_counts": history.tolist()})
        np.savez(tmp_path / "first-hit.npz", sample_counts=counts, open_beam_counts=counts,
                 time_edges_us=np.arange(650., 659.), sample_first_hit=metadata)
        analysis["data"] = {"kind": "counts_npz", "path": "first-hit.npz", "binning": 1,
                            "roi": {"x0": 1, "width": 2, "height": 2}}
        captured = {}
        def build(**kwargs):
            captured.update(kwargs)
            raise RuntimeError("captured")
        monkeypatch.setattr(nereids, "MapMeasurement", build)
        process_resonance_dataset(str(_write_json_frontmatter_manifest(tmp_path, analysis)), max_pixels=2)
        h, w = captured["sample_counts"].shape[1:]
        np.testing.assert_array_equal(captured["sample_first_hit"].preceding_counts, history[:h, 1:1+w])

    def test_first_hit_metadata_accepts_byte_or_unicode_json(self):
        from nereids.mcp.server import _npz_first_hit
        text = json.dumps({"shutters": [[650., 658., 1000]], "preceding_counts": 4})
        for encoded in (text, text.encode("utf-8")):
            acquisition, other = _npz_first_hit({"sample_first_hit": np.asarray(encoded)})
            assert acquisition.shutters == [(650., 658., 1000)]
            assert acquisition.preceding_counts == 4
            assert other is None
        for encoded in ("not JSON", json.dumps({"shutters": [], "unknown": 1}), "{}"):
            with pytest.raises(ValueError):
                _npz_first_hit({"sample_first_hit": np.asarray(encoded)})

    # -- single-spectrum NPZ live fractions ----------------------------

    def _npz_with_live(self, tmp_path, sample_live, open_live, bins=6, three_d=False):
        edges = np.linspace(200.0, 400.0, bins + 1)
        if three_d:
            counts = np.full((bins, 2, 4), 80.0)
            open_counts = np.full((bins, 2, 4), 100.0)
        else:
            counts = np.full(bins, 80.0)
            open_counts = np.full(bins, 100.0)
        np.savez(
            tmp_path / "counts.npz",
            time_edges_us=edges,
            sample_counts=counts,
            open_beam_counts=open_counts,
            sample_live=sample_live,
            open_live=open_live,
        )

    def _capture_region_fit(self, monkeypatch):
        captured = {}

        def fit(measurement, calibration):
            captured["region"] = measurement.regions[0]
            return self._fake_fit()

        monkeypatch.setattr(nereids, "fit_counts", fit)
        return captured

    def _require_refusal(self, manifest, monkeypatch):
        captured = {}

        def fit(measurement, calibration):
            captured["region"] = measurement.regions[0]
            return self._fake_fit()

        monkeypatch.setattr(nereids, "fit_counts", fit)
        report = validate_resonance_dataset(str(manifest))
        assert report["valid"] is False, report
        result = process_resonance_dataset(str(manifest))
        assert result["success"] is False, result
        assert "region" not in captured
        return report, result

    def test_npz_live_fractions_reach_the_region(self, tmp_path, monkeypatch):
        bins = 6
        sample_live = np.linspace(0.9, 0.7, bins)
        open_live = np.linspace(0.95, 0.8, bins)
        self._npz_with_live(tmp_path, sample_live, open_live, bins=bins)
        manifest = _write_json_frontmatter_manifest(tmp_path, self._analysis())
        assert validate_resonance_dataset(str(manifest))["valid"] is True
        captured = self._capture_region_fit(monkeypatch)
        result = process_resonance_dataset(str(manifest))
        assert result["success"], result
        np.testing.assert_allclose(captured["region"].sample_live, sample_live)
        np.testing.assert_allclose(captured["region"].open_live, open_live)

    def test_npz_live_fractions_aggregated_3D_counts(self, tmp_path, monkeypatch):
        bins = 6
        sample_live = np.linspace(0.9, 0.7, bins)
        open_live = np.linspace(0.95, 0.8, bins)
        self._npz_with_live(tmp_path, sample_live, open_live, bins=bins, three_d=True)
        manifest = _write_json_frontmatter_manifest(tmp_path, self._analysis())
        captured = self._capture_region_fit(monkeypatch)
        result = process_resonance_dataset(str(manifest))
        assert result["success"], result
        region = captured["region"]
        assert region.pixels == 8.0
        np.testing.assert_allclose(region.sample_counts, np.full(bins, 80.0 * 8))
        np.testing.assert_allclose(region.open_counts, np.full(bins, 100.0 * 8))
        np.testing.assert_allclose(region.sample_live, sample_live)
        np.testing.assert_allclose(region.open_live, open_live)

    def test_npz_live_fractions_configurable_keys(self, tmp_path, monkeypatch):
        bins = 6
        sample_live = np.full(bins, 0.9)
        open_live = np.full(bins, 0.95)
        edges = np.linspace(200.0, 400.0, bins + 1)
        np.savez(
            tmp_path / "counts.npz",
            time_edges_us=edges,
            sample_counts=np.full(bins, 80.0),
            open_beam_counts=np.full(bins, 100.0),
            my_sample_live=sample_live,
            my_open_live=open_live,
        )
        analysis = self._analysis()
        analysis["data"]["sample_live_key"] = "my_sample_live"
        analysis["data"]["open_live_key"] = "my_open_live"
        manifest = _write_json_frontmatter_manifest(tmp_path, analysis)
        captured = self._capture_region_fit(monkeypatch)
        result = process_resonance_dataset(str(manifest))
        assert result["success"], result
        np.testing.assert_allclose(captured["region"].sample_live, sample_live)
        np.testing.assert_allclose(captured["region"].open_live, open_live)

    def test_npz_live_fractions_missing_configured_key_is_refused(self, tmp_path, monkeypatch):
        self._counts_npz(tmp_path)
        analysis = self._analysis()
        analysis["data"]["sample_live_key"] = "no_such_live_key"
        manifest = _write_json_frontmatter_manifest(tmp_path, analysis)
        report, _ = self._require_refusal(manifest, monkeypatch)
        assert any("no_such_live_key" in e for e in report["errors"])

    def test_npz_live_fractions_reject_wrong_length(self, tmp_path, monkeypatch):
        self._npz_with_live(tmp_path, np.full(4, 0.9), np.full(6, 0.95), bins=6)
        manifest = _write_json_frontmatter_manifest(tmp_path, self._analysis())
        report, _ = self._require_refusal(manifest, monkeypatch)
        assert any("one value per time bin" in e for e in report["errors"])

    def test_npz_live_fractions_reject_out_of_range(self, tmp_path, monkeypatch):
        sample_live = np.full(6, 0.9)
        sample_live[3] = 1.5
        self._npz_with_live(tmp_path, sample_live, np.full(6, 0.95), bins=6)
        manifest = _write_json_frontmatter_manifest(tmp_path, self._analysis())
        report, _ = self._require_refusal(manifest, monkeypatch)
        assert any("(0, 1]" in e for e in report["errors"])

    def test_npz_live_fractions_reject_zero(self, tmp_path, monkeypatch):
        sample_live = np.full(6, 0.9)
        sample_live[1] = 0.0
        self._npz_with_live(tmp_path, sample_live, np.full(6, 0.95), bins=6)
        manifest = _write_json_frontmatter_manifest(tmp_path, self._analysis())
        report, _ = self._require_refusal(manifest, monkeypatch)
        assert any("(0, 1]" in e for e in report["errors"])

    def test_npz_live_fractions_reject_non_finite(self, tmp_path, monkeypatch):
        sample_live = np.full(6, 0.9)
        sample_live[2] = np.nan
        self._npz_with_live(tmp_path, sample_live, np.full(6, 0.95), bins=6)
        manifest = _write_json_frontmatter_manifest(tmp_path, self._analysis())
        report, _ = self._require_refusal(manifest, monkeypatch)
        assert any("non-finite" in e for e in report["errors"])

    def test_npz_live_fractions_reject_beam_shape_mismatch(self, tmp_path, monkeypatch):
        edges = np.linspace(200.0, 400.0, 7)
        np.savez(
            tmp_path / "counts.npz",
            time_edges_us=edges,
            sample_counts=np.full(6, 80.0),
            open_beam_counts=np.full(5, 100.0),
        )
        manifest = _write_json_frontmatter_manifest(tmp_path, self._analysis())
        report, _ = self._require_refusal(manifest, monkeypatch)
        assert any("open_beam_counts" in e for e in report["errors"])

    def test_npz_live_fractions_reject_edge_count_mismatch(self, tmp_path, monkeypatch):
        np.savez(
            tmp_path / "counts.npz",
            time_edges_us=np.linspace(200.0, 400.0, 6),
            sample_counts=np.full(6, 80.0),
            open_beam_counts=np.full(6, 100.0),
        )
        manifest = _write_json_frontmatter_manifest(tmp_path, self._analysis())
        report, _ = self._require_refusal(manifest, monkeypatch)
        assert any("time_edges_us" in e for e in report["errors"])

    def test_npz_live_fractions_reject_2d_arrays(self, tmp_path, monkeypatch):
        self._npz_with_live(
            tmp_path, np.full((6, 2), 0.9), np.full((6, 1), 0.95), bins=6
        )
        manifest = _write_json_frontmatter_manifest(tmp_path, self._analysis())
        report, _ = self._require_refusal(manifest, monkeypatch)
        assert any("one value per time bin" in e for e in report["errors"])

    def test_npz_live_fractions_reject_unsupported_exposure_keys(self, tmp_path, monkeypatch):
        for key in (
            "shutters",
            "sample_shutters",
            "open_shutters",
            "live_fractions",
            "exposures",
            "sample_live_fractions",
            "exposure",
        ):
            np.savez(
                tmp_path / "counts.npz",
                time_edges_us=np.linspace(200.0, 400.0, 7),
                sample_counts=np.full(6, 80.0),
                open_beam_counts=np.full(6, 100.0),
                **{key: np.zeros((2, 3))},
            )
            manifest = _write_json_frontmatter_manifest(tmp_path, self._analysis())
            report, _ = self._require_refusal(manifest, monkeypatch)
            assert any(
                "unsupported exposure representation" in e for e in report["errors"]
            ), (key, report["errors"])

    def test_npz_live_fractions_match_the_direct_binding_on_sammy_ta181(
        self, tmp_path
    ):
        from pathlib import Path

        data = Path(__file__).resolve().parents[1] / "tests" / "data" / "sammy-ta181"
        table = np.loadtxt(data / "s2_rpi_alpha2.txt")
        rows = table[(table[:, 0] >= 9.95) & (table[:, 0] <= 10.75)]
        first_center = 25.0e6 * np.sqrt(
            1.67492749804e-27 / (2 * rows[0, 0] * 1.602176634e-19)
        )
        first_bin = round((first_center - 1.20) / 0.16)
        edges = (112 + 16 * np.arange(first_bin, first_bin + len(rows) + 1)) / 100
        triggers = 100_000_000
        rate = 0.001

        def live_fractions(transmission):
            counts = []
            for trans in transmission:
                available = triggers - sum(counts)
                counts.append(round(available * -np.expm1(-rate * trans)))
            counts = np.asarray(counts, dtype=float)
            live = nereids.live_fractions(
                counts[:, None, None], list(edges), [(edges[0], edges[-1], triggers)]
            )
            return counts, live[:, 0, 0]

        known = nereids.Value.known
        fitted = nereids.Value.fitted
        for hot, start in ((False, 330), (True, 1210)):
            sample, sample_live = live_fractions(rows[:, 5 if hot else 2])
            open_beam, open_live = live_fractions(np.ones(len(rows)))
            endf = data / "Ta-181-mf2.endf"
            material = nereids.Material(
                [(nereids.load_endf_file(str(endf)), fitted(7.04e-4))], fitted(start)
            )
            pulse = nereids.Pulse(
                known(0), known(2), known(0), known(1), known(0), known(0), (1, 1000)
            )
            calibration = nereids.Calibration(known(0), known(25), pulse)
            region = nereids.Region(
                open_beam, sample, 1, [known(0)] * 5, known(1), material, open_live, sample_live
            )
            direct = nereids.fit_counts(
                nereids.Measurement(edges, 1, known(1), [region]), calibration
            )
            assert direct.converged

            root = tmp_path / ("hot" if hot else "cold")
            root.mkdir()
            np.savez(
                root / "counts.npz",
                sample_counts=sample,
                open_beam_counts=open_beam,
                time_edges_us=edges,
                pc_ratio=1.0,
                sample_live=sample_live,
                open_live=open_live,
            )
            manifest_dir = root
            manifest = dict(
                mode="single_spectrum",
                data=dict(path="counts.npz", kind="counts_npz"),
                isotopes=[dict(isotope="Ta-181", endf_file=str(endf), density=7.04e-4)],
                fit=dict(temperature_k=start, fit_temperature=True),
                calibration=dict(
                    t0_us=0,
                    flight_path_m=25,
                    pulse=dict(alpha1=2, beta1=1, energy_span_ev=[1, 1000]),
                ),
            )
            (manifest_dir / "analysis.json").write_text(json.dumps(manifest))
            assert validate_resonance_dataset(str(manifest_dir))["valid"] is True
            result = process_resonance_dataset(str(manifest_dir))
            assert result["success"], result
            fitted_temperature = result["results"]["temperature_k"]
            fitted_density = result["results"]["density_fits"][0]["density_atoms_per_barn"]
            assert fitted_temperature == pytest.approx(
                direct.regions[0].temperature_k, abs=1e-6
            )
            assert fitted_density == pytest.approx(
                direct.regions[0].densities[0], rel=1e-12
            )

    def test_single_spectrum_output_npz_refits_identically(self, tmp_path):
        from pathlib import Path

        data = Path(__file__).resolve().parents[1] / "tests" / "data" / "sammy-ta181"
        table = np.loadtxt(data / "s2_rpi_alpha2.txt")
        rows = table[(table[:, 0] >= 9.95) & (table[:, 0] <= 10.75)]
        first_center = 25.0e6 * np.sqrt(
            1.67492749804e-27 / (2 * rows[0, 0] * 1.602176634e-19)
        )
        first_bin = round((first_center - 1.20) / 0.16)
        edges = (112 + 16 * np.arange(first_bin, first_bin + len(rows) + 1)) / 100
        triggers = 100_000_000
        rate = 0.001

        def live_fractions(transmission):
            counts = []
            for trans in transmission:
                available = triggers - sum(counts)
                counts.append(round(available * -np.expm1(-rate * trans)))
            counts = np.asarray(counts, dtype=float)
            live = nereids.live_fractions(
                counts[:, None, None], list(edges), [(edges[0], edges[-1], triggers)]
            )
            return counts, live[:, 0, 0]

        sample, sample_live = live_fractions(rows[:, 2])
        open_beam, open_live = live_fractions(np.ones(len(rows)))
        assert not np.allclose(sample_live, open_live)
        n_bins = len(sample)

        endf = data / "Ta-181-mf2.endf"
        root = tmp_path / "round_trip"
        root.mkdir()
        np.savez(
            root / "counts.npz",
            sample_counts=np.broadcast_to(
                sample[:, None, None], (n_bins, 2, 2)
            ).copy(),
            open_beam_counts=np.broadcast_to(
                open_beam[:, None, None], (n_bins, 2, 2)
            ).copy(),
            time_edges_us=edges,
            pc_ratio=0.85,
            sample_live=sample_live,
            open_live=open_live,
        )
        manifest = dict(
            mode="single_spectrum",
            data=dict(path="counts.npz", kind="counts_npz"),
            isotopes=[dict(isotope="Ta-181", endf_file=str(endf), density=7.04e-4)],
            fit=dict(temperature_k=330, fit_temperature=True),
            calibration=dict(
                t0_us=0,
                flight_path_m=25,
                pulse=dict(alpha1=2, beta1=1, energy_span_ev=[1, 1000]),
            ),
        )
        (root / "analysis.json").write_text(json.dumps(manifest))
        assert validate_resonance_dataset(str(root))["valid"] is True

        out = root / "output"
        first = process_resonance_dataset(str(root), output_dir=str(out))
        assert first["success"], first
        assert first["results"]["converged"] is True
        output_npz = Path(first["results"]["output_npz"])

        saved = np.load(output_npz)
        np.testing.assert_allclose(saved["sample_live"], sample_live, rtol=1e-12)
        np.testing.assert_allclose(saved["open_live"], open_live, rtol=1e-12)
        assert saved["pc_ratio"] == pytest.approx(0.85)
        assert saved["pixels"] == pytest.approx(4.0)
        np.testing.assert_allclose(saved["sample_counts"], sample * 4.0)
        np.testing.assert_allclose(saved["open_beam_counts"], open_beam * 4.0)

        first_temperature = first["results"]["temperature_k"]
        first_density = first["results"]["density_fits"][0]["density_atoms_per_barn"]

        # Change only data.path to the output the first fit wrote.
        manifest["data"]["path"] = str(output_npz)
        (root / "analysis.json").write_text(json.dumps(manifest))
        assert validate_resonance_dataset(str(root))["valid"] is True
        second = process_resonance_dataset(str(root), output_dir=str(out))
        assert second["success"], second
        assert second["results"]["converged"] is True
        assert second["results"]["temperature_k"] == pytest.approx(
            first_temperature, abs=1e-6
        )
        assert second["results"]["density_fits"][0]["density_atoms_per_barn"] == pytest.approx(
            first_density, rel=1e-12
        )

    def test_density_map_allows_sample_key_pixels(self, tmp_path, monkeypatch):
        bins, height, width = 4, 2, 2
        cube = np.full((bins, height, width), 80.0)
        np.savez(
            tmp_path / "cube.npz",
            time_edges_us=np.linspace(200.0, 400.0, bins + 1),
            open_beam_counts=cube,
            pixels=cube,
        )
        analysis = self._analysis(mode="density_map")
        analysis["data"] = {
            "kind": "counts_npz",
            "path": "cube.npz",
            "sample_key": "pixels",
            "binning": 1,
        }
        manifest = _write_json_frontmatter_manifest(tmp_path, analysis)
        assert validate_resonance_dataset(str(manifest))["valid"] is True
        captured = {}

        def fake_fit_map(measurement, calibration):
            captured["measurement"] = measurement
            raise RuntimeError("measurement captured")

        monkeypatch.setattr(nereids, "fit_map", fake_fit_map)
        process_resonance_dataset(str(manifest))
        assert "measurement" in captured

    def test_reserved_writer_names_are_refused(self, tmp_path, monkeypatch):
        for writer_key in ("file", "allow_pickle"):
            bins = 6
            _save_npz_any_keys(
                tmp_path / "counts.npz",
                {
                    "time_edges_us": np.linspace(200.0, 400.0, bins + 1),
                    "sample_counts": np.full(bins, 80.0),
                    "open_beam_counts": np.full(bins, 100.0),
                    writer_key: np.full(bins, 0.9),
                },
            )
            analysis = self._analysis()
            analysis["data"]["sample_live_key"] = writer_key
            manifest = _write_json_frontmatter_manifest(tmp_path, analysis)
            captured = self._capture_region_fit(monkeypatch)
            report = validate_resonance_dataset(str(manifest))
            assert report["valid"] is False, (writer_key, report)
            assert any(writer_key in e for e in report["errors"]), report["errors"]
            result = process_resonance_dataset(str(manifest))
            assert result["success"] is False, (writer_key, result)
            assert "region" not in captured

    def test_output_key_collisions_are_refused(self, tmp_path, monkeypatch):
        for collision in (
            {"sample_live_key": "fitted_densities"},
            {"open_live_key": "pixels"},
            {"sample_live_key": "pc_ratio"},
            {"sample_live_key": "sample_counts"},
            {"time_edges_key": "sample_counts"},
            {"sample_key": "shared_counts", "open_beam_key": "shared_counts"},
            {"sample_live_key": "shared_live", "open_live_key": "shared_live"},
        ):
            analysis = self._analysis()
            analysis["data"].update(collision)
            data_config = analysis["data"]
            bins = 6
            edges = np.linspace(200.0, 400.0, bins + 1)
            npz_arrays = {
                str(data_config.get("time_edges_key", "time_edges_us")): edges,
                str(data_config.get("sample_key", "sample_counts")): np.full(bins, 80.0),
                str(data_config.get("open_beam_key", "open_beam_counts")): np.full(
                    bins, 100.0
                ),
                str(data_config.get("sample_live_key", "sample_live")): np.full(bins, 0.9),
                str(data_config.get("open_live_key", "open_live")): np.full(bins, 0.95),
            }
            np.savez(tmp_path / "counts.npz", **npz_arrays)
            manifest = _write_json_frontmatter_manifest(tmp_path, analysis)
            captured = self._capture_region_fit(monkeypatch)
            report = validate_resonance_dataset(str(manifest))
            assert report["valid"] is False, (collision, report)
            assert any("distinct" in e for e in report["errors"]), report["errors"]
            result = process_resonance_dataset(str(manifest))
            assert result["success"] is False, (collision, result)
            assert any(
                "distinct" in e for e in result["validation"]["errors"]
            ), result
            assert "region" not in captured

    def test_single_spectrum_output_npz_uses_effective_keys(self, tmp_path, monkeypatch):
        bins = 6
        edges = np.linspace(200.0, 400.0, bins + 1)
        sample = np.full((bins, 2, 2), 80.0)
        open_beam = np.full((bins, 2, 2), 100.0)
        sample_live = np.linspace(0.9, 0.7, bins)
        open_live = np.linspace(0.95, 0.8, bins)
        np.savez(
            tmp_path / "counts.npz",
            my_edges=edges,
            my_sample=sample,
            my_open=open_beam,
            my_sample_live=sample_live,
            my_open_live=open_live,
            pc_ratio=0.85,
        )
        analysis = self._analysis()
        analysis["data"].update(
            {
                "time_edges_key": "my_edges",
                "sample_key": "my_sample",
                "open_beam_key": "my_open",
                "sample_live_key": "my_sample_live",
                "open_live_key": "my_open_live",
            }
        )
        manifest = _write_json_frontmatter_manifest(tmp_path, analysis)
        captured = self._capture_region_fit(monkeypatch)
        assert validate_resonance_dataset(str(manifest))["valid"] is True
        result = process_resonance_dataset(str(manifest), output_dir=str(tmp_path / "out"))
        assert result["success"], result

        saved = np.load(result["results"]["output_npz"])
        for key in (
            "my_edges",
            "my_sample",
            "my_open",
            "my_sample_live",
            "my_open_live",
            "fitted_densities",
            "isotope_names",
            "pc_ratio",
            "pixels",
        ):
            assert key in saved, (key, saved.files)
        assert "sample_counts" not in saved
        assert "time_edges_us" not in saved
        np.testing.assert_allclose(saved["my_sample_live"], sample_live)
        np.testing.assert_allclose(saved["my_open_live"], open_live)
        assert saved["pc_ratio"] == pytest.approx(0.85)
        assert saved["pixels"] == pytest.approx(4.0)

        analysis["data"]["path"] = result["results"]["output_npz"]
        reloaded_manifest = _write_json_frontmatter_manifest(tmp_path, analysis)
        assert validate_resonance_dataset(str(reloaded_manifest))["valid"] is True
        reloaded = process_resonance_dataset(
            str(reloaded_manifest), output_dir=str(tmp_path / "out2")
        )
        assert reloaded["success"], reloaded
        np.testing.assert_allclose(
            reloaded["results"]["density_fits"][0]["density_atoms_per_barn"],
            result["results"]["density_fits"][0]["density_atoms_per_barn"],
        )

    def test_single_spectrum_preserves_time_background(self, tmp_path, monkeypatch):
        self._counts_npz(tmp_path)
        manifest = _write_json_frontmatter_manifest(
            tmp_path, self._analysis(time_background=[10.0, 50.0, 25.0, -5.0])
        )
        captured = []

        def fit(measurement, calibration):
            captured.extend(v.value for v in measurement.time_background)
            return self._fake_fit()

        monkeypatch.setattr(nereids, "fit_counts", fit)
        result = process_resonance_dataset(str(manifest))
        assert result["success"], result
        assert captured == [10.0, 50.0, 25.0, -5.0]

    def test_room_background_reaches_the_counts_fit(self, tmp_path, monkeypatch):
        room = {"rate": 0.5, "frames": [3.0e4, 2.5e4]}
        self._counts_npz(tmp_path)
        manifest = _write_json_frontmatter_manifest(
            tmp_path, self._analysis(room_background=room)
        )
        captured = []

        def fit(measurement, calibration):
            captured.append(
                (measurement.room_background.rate.value, measurement.room_background.frames)
            )
            return self._fake_fit()

        monkeypatch.setattr(nereids, "fit_counts", fit)
        assert process_resonance_dataset(str(manifest))["success"]
        assert captured == [(0.5, (3.0e4, 2.5e4))]
        bad = _write_json_frontmatter_manifest(
            tmp_path, self._analysis(room_background={"rate": 0.5})
        )
        report = validate_resonance_dataset(str(bad))
        assert not report["valid"]
        assert any("room background" in e for e in report["errors"])

    def test_counts_require_original_time_bin_edges(self, tmp_path, monkeypatch):
        np.savez(
            tmp_path / "counts.npz",
            energies_ev=np.linspace(5.0, 10.0, 6),
            open_beam_counts=np.arange(100.0, 106.0),
            sample_counts=np.arange(80.0, 86.0),
        )
        manifest = _write_json_frontmatter_manifest(tmp_path, self._analysis())
        monkeypatch.setattr(nereids, "fit_counts", lambda *args: self._fake_fit())
        result = process_resonance_dataset(str(manifest))
        assert not result["success"]
        assert "time_edges_us" in str(result)

    def test_map_preserves_time_background(self, tmp_path, monkeypatch):
        bins = 4
        np.savez(
            tmp_path / "cube.npz",
            time_edges_us=np.linspace(200.0, 400.0, bins + 1),
            open_beam_counts=np.full((bins, 2, 2), 100.0),
            sample_counts=np.full((bins, 2, 2), 80.0),
        )
        analysis = self._analysis(
            mode="density_map",
            time_background=[10.0, 50.0, 25.0],
            gamma_transmission=0.6,
        )
        analysis["data"] = {"kind": "counts_npz", "path": "cube.npz", "binning": 1}
        manifest = _write_json_frontmatter_manifest(tmp_path, analysis)
        captured = []

        def fit(map_measurement, calibration):
            captured.extend(v.value for v in map_measurement.time_background)
            captured.append(map_measurement.gamma_transmission.value)
            raise RuntimeError("measurement captured")

        monkeypatch.setattr(nereids, "fit_map", fit)
        assert validate_resonance_dataset(str(manifest))["valid"]
        process_resonance_dataset(str(manifest))
        assert captured == [10.0, 50.0, 25.0, 0.0, 0.6]

    def test_unknown_fit_settings_are_rejected(self, tmp_path):
        self._counts_npz(tmp_path)
        manifest = _write_json_frontmatter_manifest(
            tmp_path, self._analysis(fix_densities=True, fit_alpha_1=True)
        )
        report = validate_resonance_dataset(str(manifest))
        assert not report["valid"]
        assert any("unsupported fit settings" in e for e in report["errors"])

    def test_material_retains_the_isotope_library(self, tmp_path, monkeypatch):
        from nereids.mcp.server import _material

        config = self._analysis()
        config["isotopes"][0]["library"] = "jendl5"
        original = nereids.Material
        libraries = []

        def material(**kwargs):
            libraries.append(kwargs["library"])
            return original(**kwargs)

        monkeypatch.setattr(nereids, "Material", material)
        _material(config, {}, tmp_path, config["fit"])
        assert libraries == ["jendl5"]

    def test_mixed_library_material_is_rejected(self, tmp_path):
        from nereids.mcp.server import _material

        config = self._analysis()
        entry = _synthetic_u238_entry()
        entry["library"] = "jendl5"
        config["isotopes"].append(entry)
        with pytest.raises(ValueError, match="one ENDF library"):
            _material(config, {}, tmp_path, config["fit"])

    def test_map_masks_follow_the_counts_roi(self, tmp_path, monkeypatch):
        counts = np.full((6, 2, 4), 100.0)
        empty = np.array([[False, False, True, False]] * 2)
        np.savez(
            tmp_path / "counts.npz", time_edges_us=np.linspace(200.0, 400.0, 7),
            open_beam_counts=counts, sample_counts=counts, empty=empty,
        )
        config = self._analysis(mode="density_map")
        config["data"]["roi"] = {"x0": 1, "y0": 0, "width": 2, "height": 2}
        manifest = _write_json_frontmatter_manifest(tmp_path, config)
        captured = []

        def fit(measurement, calibration):
            captured.extend([[p.kind for p in row] for row in measurement.patches()])
            raise RuntimeError("measurement captured")

        monkeypatch.setattr(nereids, "fit_map", fit)
        process_resonance_dataset(str(manifest))
        assert captured == [["sample", "outside"], ["sample", "outside"]]

    def test_process_density_map_routes_to_fit_map(self, tmp_path, monkeypatch):
        bins, height, width = 4, 2, 2
        np.savez(
            tmp_path / "cube.npz",
            time_edges_us=np.linspace(200.0, 400.0, bins + 1),
            open_beam_counts=np.full((bins, height, width), 100.0),
            sample_counts=np.full((bins, height, width), 80.0),
        )
        analysis = self._analysis(mode="density_map")
        analysis["data"] = {"kind": "counts_npz", "path": "cube.npz", "binning": 1}
        manifest = _write_json_frontmatter_manifest(tmp_path, analysis)
        calls = {}

        def fake_fit_map(map_measurement, calibration):
            calls["map"] = map_measurement
            zeros = np.zeros((height, width))
            return SimpleNamespace(
                patches=[[SimpleNamespace(kind="sample")] * width] * height,
                fits=[
                    [
                        SimpleNamespace(
                            thickness_variance=0.03,
                            capture_gammas=0.1,
                            in_scatter=0.5,
                            timing_offset_us=0.0,
                            gamma_transmission=0.8,
                            background=[0.01, 0.02, 0.03],
                        ),
                        None,
                    ],
                    [
                        SimpleNamespace(
                            thickness_variance=None,
                            capture_gammas=0.0,
                            in_scatter=0.0,
                            timing_offset_us=0.0,
                            gamma_transmission=1.0,
                            background=[0.0, 0.0, 0.0],
                        ),
                        None,
                    ],
                ],
                failed=[[None] * width] * height,
                empty=None,
                densities=[zeros],
                density_sd=[zeros],
                temperature_k=zeros,
                temperature_sd_k=zeros,
                overdispersion=[zeros, zeros],
                identified=np.ones((height, width), dtype=bool),
                normalization=1.0,
                time_background=[0.0, 0.0, 1.0],
                room_background=0.0,
                t0_us=3.0,
                flight_path_m=25.0,
                alpha=[0.35, 0.05],
                beta=[0.25, 0.0],
                r=0.15,
                fwhm_squared_us2=0.0,
                shared=[],
                shared_covariance=None,
                measured_pulls=None,
                pulse_consistency=None,
                deviance=1.0,
                converged=True,
                unconverged=None,
                steps=1,
                n_fitted=height * width,
            )

        monkeypatch.setattr(nereids, "fit_map", fake_fit_map)
        result = process_resonance_dataset(
            str(manifest), output_dir=str(tmp_path / "out")
        )
        assert result["success"] is True, result
        assert isinstance(calls["map"], nereids.MapMeasurement)
        assert result["results"]["n_fitted"] == height * width
        saved = np.load(result["results"]["output_npz"], allow_pickle=True)
        np.testing.assert_array_equal(
            saved["thickness_variance"], [[0.03, np.nan], [np.nan, np.nan]]
        )
        np.testing.assert_array_equal(
            saved["capture_gammas"], [[0.1, np.nan], [0.0, np.nan]]
        )
        np.testing.assert_array_equal(
            saved["in_scatter"], [[0.5, np.nan], [0.0, np.nan]]
        )
        np.testing.assert_array_equal(
            saved["gamma_transmission"], [[0.8, np.nan], [1.0, np.nan]]
        )
        np.testing.assert_array_equal(saved["background"][0, 0], [0.01, 0.02, 0.03])
        assert np.isnan(saved["background"][0, 1]).all()
