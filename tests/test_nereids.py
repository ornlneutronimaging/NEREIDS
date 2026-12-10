"""Comprehensive pytest suite for the NEREIDS Python bindings.

All tests use synthetic data built with ``nereids.create_resonance_data()``
so no network access or ENDF downloads are required.
"""

import json
import math
import os
import tempfile
import warnings

import numpy as np
import pytest

import nereids

from _fixtures import _write_exposure_log, _make_single_resonance, _refused, _write_tpx1_run

_CACHE_FOLLOWS_HOME = pytest.mark.skipif(
    os.name == "nt", reason="the ENDF cache on Windows ignores HOME and XDG_CACHE_HOME"
)


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def u238_data():
    """Single-resonance U-238-like isotope (6.674 eV resonance)."""
    return _make_single_resonance()


@pytest.fixture
def energy_grid():
    """Fine energy grid around the 6.67 eV resonance."""
    return np.linspace(1.0, 30.0, 2000)


# ===========================================================================
# Element utilities
# ===========================================================================


class TestElementUtilities:
    """Tests for element_symbol, element_name, parse_isotope_str, etc."""

    def test_element_lookups_route_their_arguments(self):
        assert nereids.element_symbol(92) == "U"
        assert nereids.element_symbol(1) == "H"
        assert nereids.element_symbol(26) == "Fe"
        # Z=0 is the neutron in ENDF convention
        assert nereids.element_symbol(0) == "n"
        assert nereids.element_symbol(999) is None
        assert nereids.element_name(92) == "Uranium"
        assert nereids.element_name(1) == "Hydrogen"
        assert nereids.element_name(26) == "Iron"
        assert nereids.element_name(0) == "neutron"
        assert nereids.element_name(999) is None
        assert nereids.parse_isotope_str("U-238") == (92, 238)
        assert nereids.parse_isotope_str("Fe-56") == (26, 56)
        assert nereids.parse_isotope_str("H-1") == (1, 1)
        assert nereids.parse_isotope_str("invalid") is None
        assert nereids.parse_isotope_str("Xx-999") is None
        abundance = nereids.natural_abundance(92, 238)
        assert abundance is not None
        # U-238 is ~99.27% abundant
        assert 0.99 < abundance < 1.0
        abundance = nereids.natural_abundance(92, 235)
        assert abundance is not None
        # U-235 is ~0.72%
        assert 0.005 < abundance < 0.01
        # Tc-99 is synthetic: None or 0.0
        result = nereids.natural_abundance(43, 99)
        assert result is None or result == 0.0
        isotopes = nereids.natural_isotopes(92)
        assert len(isotopes) > 0
        mass_numbers = [a for ((_z, a), _frac) in isotopes]
        assert 238 in mass_numbers
        assert 235 in mass_numbers
        total = sum(frac for (_, frac) in isotopes)
        assert abs(total - 1.0) < 0.01
        isotopes = nereids.natural_isotopes(26)
        assert len(isotopes) >= 4  # Fe has 4 stable isotopes
        mass_numbers = [a for ((_z, a), _frac) in isotopes]
        assert 56 in mass_numbers  # Fe-56 is most abundant

    def test_a_foil_s_areal_density_is_its_density_times_its_thickness(self):
        z = nereids.element_z("ta")
        assert z == 73 and nereids.element_z("Xx") is None
        assert nereids.element_z("n") == nereids.element_z("N") == 7
        assert nereids.bulk_density(z) == 16.65
        assert nereids.atomic_weight(z) == pytest.approx(180.9479, rel=2e-5)
        # 16.65 g/cm³ × 0.0127 cm × 6.02214076e23 / 180.948 g/mol × 1e-24 cm²/b.
        assert nereids.foil_areal_density(z, 0.127) == pytest.approx(7.0374e-4, rel=1e-5)
        assert nereids.foil_areal_density(z, 0.0) is None
        assert nereids.bulk_density(85) is None
        assert nereids.foil_areal_density(85, 0.1) is None

    def test_tantalum_s_debye_temperature_has_the_measured_second_moment(self):
        theta = nereids.debye_temperature(73)
        assert theta == pytest.approx(224.22, abs=0.01)
        assert nereids.debye_temperature(74) is None
        # A Debye spectrum's high-temperature step is θ²/20 over T.
        spectrum = nereids.PhononSpectrum.debye(theta, 1000)
        step = spectrum.effective_temperature_k(1000.0) - 1000.0
        assert step == pytest.approx(theta**2 / 20.0 / 1000.0, rel=2e-3)


# ===========================================================================
# TOF / energy conversion
# ===========================================================================


class TestTofConversion:
    """Tests for tof_to_energy, energy_to_tof, tof_to_energy_centers."""

    def test_tof_energy_roundtrip_multiple(self):
        """Roundtrip at several energies."""
        flight_path = 15.0
        for energy in [0.025, 1.0, 6.67, 100.0, 1000.0]:
            tof = nereids.energy_to_tof(energy, flight_path)
            recovered = nereids.tof_to_energy(tof, flight_path)
            assert abs(recovered - energy) / energy < 1e-10

    def test_non_positive_and_non_finite_inputs_are_refused(self):
        fp = 20.0
        for bad in (-100.0, 0.0, float("nan"), float("inf")):
            _refused(f"tof {bad}", lambda: nereids.tof_to_energy(bad, fp))
        for bad_fp in (-1.0, 0.0, float("nan"), float("inf")):
            _refused(f"tof_to_energy flight path {bad_fp}", lambda: nereids.tof_to_energy(100.0, bad_fp))
        for bad in (-1.0, 0.0, float("nan"), float("inf")):
            _refused(f"energy {bad}", lambda: nereids.energy_to_tof(bad, fp))
        for bad_fp in (-1.0, 0.0, float("nan"), float("inf")):
            _refused(f"energy_to_tof flight path {bad_fp}", lambda: nereids.energy_to_tof(10.0, bad_fp))


# ===========================================================================
# ResonanceData creation
# ===========================================================================


class TestResonanceData:
    """Tests for create_resonance_data and ResonanceData properties."""

    def test_create_resonance_data_rejects_empty_resonances_and_unknown_formalisms(self):
        """An empty resonance list raises instead of building inert data.

        A resolved range with no resonances evaluates to zero cross-section
        everywhere (transmission = 1) — the same silently-inert shape the
        ENDF load path rejects with its no-evaluable-ranges error.
        """
        with pytest.raises(ValueError, match="no resonances"):
            nereids.create_resonance_data(
                z=92,
                a=238,
                awr=236.006,
                scattering_radius=9.48,
                resonances=[],
            )
        # The explicit-l_groups arm is guarded the same way.
        with pytest.raises(ValueError, match="no resonances"):
            nereids.create_resonance_data(
                z=92,
                a=238,
                awr=236.006,
                scattering_radius=9.48,
                resonances=[],
                l_groups=[(0, [])],
            )
        with pytest.raises(ValueError, match="Unknown formalism"):
            nereids.create_resonance_data(
                z=92,
                a=238,
                awr=236.006,
                scattering_radius=9.48,
                resonances=[(6.67, 0.5, 0.0015, 0.023)],
                formalism="bogus",
            )

    def test_l_groups(self):
        """Create with explicit L-groups."""
        data = nereids.create_resonance_data(
            z=26,
            a=56,
            awr=55.347,
            scattering_radius=6.0,
            resonances=[],  # ignored when l_groups is provided
            l_groups=[
                (0, [(7.8, 0.5, 0.001, 0.01)]),
                (1, [(27.4, 1.5, 0.002, 0.015)]),
            ],
        )
        assert data.n_resonances == 2
        l_vals = data.l_values
        assert 0 in l_vals
        assert 1 in l_vals

    def test_file_without_evaluable_range_rejected(self):
        """A file with no evaluated range is rejected at load, not silently zeroed.

        The fixture's only range is unresolved (LRU=2), which NEREIDS does not
        evaluate, so the file would give zero cross-sections everywhere
        (transmission = 1); the parser rejects it instead.
        """
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        fixture = os.path.join(root, "tests/data/synthetic/lrf2_urr_int3_roundtrip.endf")
        # The fixture is committed: a missing file is a packaging or path error and must
        # fail, since a skip would disable this check.
        assert os.path.exists(fixture), (
            f"vendored URR-only regression fixture must be present at {fixture} "
            "(committed test data)"
        )

        with pytest.raises(ValueError, match="No evaluable resonance ranges"):
            nereids.load_endf_file(fixture)

    def test_lrf7_file_loads_and_evaluates(self):
        """W-182 (ENDF/B-VIII.1) evaluates its LRF=7 range; its URR range is flagged.

        The partial cross-sections, including the new ``reaction`` key, sum to
        the total.
        """
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        fixture = os.path.join(root, "tests/data/endf/mf2/W-182.endf")
        assert os.path.exists(fixture), f"committed fixture missing: {fixture}"

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            data = nereids.load_endf_file(fixture)
        assert data.n_resonances == 312
        assert data.has_unevaluated_ranges
        assert any("URR" in str(w.message) for w in caught)
        assert data.l_values == [0, 1]
        assert data.scattering_radius == pytest.approx(7.64)

        energies = np.array([0.5, 4.15, 21.1, 100.0])
        xs = nereids.cross_sections(energies, data)
        assert np.all(xs["total"] > 0.0)
        assert np.all(xs["reaction"] == 0.0)
        parts = xs["elastic"] + xs["capture"] + xs["fission"] + xs["reaction"]
        np.testing.assert_allclose(parts, xs["total"], rtol=1e-12)

    def test_mixed_evaluation_loads_with_unevaluated_range_warning(self):
        """A mixed evaluation (resolved + URR) loads, warns, and is flagged.

        U-238 (ENDF/B-VIII.0, SAMMY ex027) carries a resolved Reich-Moore
        range plus an unresolved (LRU=2) range. The resolved range keeps the
        file loadable; the skipped URR range must surface as a ``UserWarning``
        at load time and as ``has_unevaluated_ranges == True``, because its
        span contributes zero cross-section.
        """
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        fixture = os.path.join(
            root, "crates/nereids-endf/tests/data/u238_ex027.endf"
        )
        assert os.path.exists(fixture), (
            f"vendored U-238 fixture must be present at {fixture} "
            "(committed test data)"
        )

        with pytest.warns(UserWarning, match="parsed but NOT evaluated"):
            data = nereids.load_endf_file(fixture)
        assert data.has_unevaluated_ranges, (
            "the skipped URR range must be flagged as unevaluated"
        )
        # The vendored tape is byte-pinned, so the count is exact; a lower bound would pass
        # with most of the resolved range lost. It changes only with the fixture.
        assert data.n_resonances == 1653
        # Explicit alias must agree with n_resonances.
        assert data.total_resonance_count == data.n_resonances

    def test_mixed_lru0_getters_prefer_evaluable_range(self):
        """``target_spin`` / ``scattering_radius`` read the first EVALUABLE range.

        The mixed fixture's leading LRU=0 placeholder deliberately carries
        different SPI/AP (1.5 / 5.0 fm) than the resolved range (2.5 /
        9.6931 fm), so this test can see which range the getters read: a
        placeholder's SPI/AP describes a span the cross-section code never
        evaluates, and the getters must skip it.
        """
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        fixture = os.path.join(
            root, "tests/data/synthetic/lru0_plus_resolved_mixed.endf"
        )
        assert os.path.exists(fixture), (
            f"vendored mixed LRU=0 fixture must be present at {fixture} "
            "(committed test data)"
        )
        with pytest.warns(UserWarning, match="parsed but NOT evaluated"):
            data = nereids.load_endf_file(fixture)
        assert data.target_spin == 2.5
        assert data.scattering_radius == pytest.approx(9.6931)

    @staticmethod
    def _fe56_cache_files(tmp_path, monkeypatch):
        """The Fe-56 ENDF/B-VIII.1 cache file under ``tmp_path`` as HOME, on macOS and on Linux."""
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
        monkeypatch.delenv("NEREIDS_ENDF_CACHE", raising=False)
        return [
            tmp_path / root / "nereids" / "endf" / "ENDF-B-VIII.1" / "Fe-56.endf"
            for root in ("Library/Caches", ".")
        ]

    @_CACHE_FOLLOWS_HOME
    def test_load_endf_maps_download_and_cache_failures_to_python_errors(self, tmp_path, monkeypatch):
        """An unreachable download raises ``ConnectionError``; an unreadable cache file an ``OSError`` naming it."""
        self._fe56_cache_files(tmp_path, monkeypatch)
        for name in ("HTTPS_PROXY", "https_proxy"):
            monkeypatch.setenv(name, "http://127.0.0.1:9")
        for name in ("NO_PROXY", "no_proxy"):
            monkeypatch.delenv(name, raising=False)
        with pytest.raises(ConnectionError, match="load_endf_file") as raised:
            nereids.load_endf(26, 56)
        assert "Fe-56.endf" in str(raised.value)

        for cached in self._fe56_cache_files(tmp_path, monkeypatch):
            cached.mkdir(parents=True)
        with pytest.raises(OSError, match="Fe-56.endf") as raised:
            nereids.load_endf(26, 56)
        assert not isinstance(raised.value, ConnectionError)

    def test_cache_env_folder_is_read_without_network(self, tmp_path, monkeypatch):
        """``NEREIDS_ENDF_CACHE`` names the folder a JENDL-5 file is read from."""
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "crates/nereids-endf/tests/data/u238_ex027.endf"), "rb") as f:
            u238 = f.read()
        cached = tmp_path / "JENDL-5" / "U-238.endf"
        cached.parent.mkdir()
        cached.write_bytes(u238)
        monkeypatch.setenv("NEREIDS_ENDF_CACHE", str(tmp_path))
        for name in ("HTTPS_PROXY", "https_proxy"):
            monkeypatch.setenv(name, "http://127.0.0.1:9")
        with pytest.warns(UserWarning, match="parsed but NOT evaluated"):
            data = nereids.load_endf(92, 238, library="jendl5")
        assert data.n_resonances == 1653

    @_CACHE_FOLLOWS_HOME
    def test_group_refuses_cached_file_for_another_isotope(self, tmp_path, monkeypatch):
        """A group member whose cached file holds another isotope raises ``ValueError``."""
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "crates/nereids-endf/tests/data/u238_ex027.endf"), "rb") as f:
            u238 = f.read()
        for cached in self._fe56_cache_files(tmp_path, monkeypatch):
            cached.parent.mkdir(parents=True)
            cached.write_bytes(u238)
        group = nereids.IsotopeGroup.custom("fe56", [(26, 56, 1.0)])
        with pytest.raises(ValueError, match="requested Z=26 A=56 but file contains Z=92 A=238"):
            group.load_endf()


# ===========================================================================
# Cross-sections
# ===========================================================================


class TestCrossSections:
    """Tests for cross_sections()."""

    def test_basic(self, u238_data, energy_grid):
        xs = nereids.cross_sections(energy_grid, u238_data)
        assert isinstance(xs, dict)
        for key in ("total", "elastic", "capture", "fission"):
            assert key in xs
            arr = np.asarray(xs[key])
            assert arr.shape == energy_grid.shape
        # The total peaks near 6.67 eV.
        energies = np.linspace(1.0, 30.0, 5000)
        xs = nereids.cross_sections(energies, u238_data)
        total = np.asarray(xs["total"])
        peak_energy = energies[np.argmax(total)]
        assert abs(peak_energy - 6.67) < 0.5, (
            f"Peak at {peak_energy} eV, expected near 6.67 eV"
        )


# ===========================================================================
# Forward model (transmission)
# ===========================================================================


class TestForwardModel:
    """Tests for forward_model()."""

    def test_basic(self, u238_data, energy_grid):
        t = nereids.forward_model(energy_grid, [(u238_data, 0.001)])
        t = np.asarray(t)
        assert t.shape == energy_grid.shape

    def test_dip_density_and_temperature_reach_the_model(self, u238_data, energy_grid):
        energies = np.linspace(1.0, 30.0, 5000)
        t = np.asarray(nereids.forward_model(energies, [(u238_data, 0.001)]))
        min_energy = energies[np.argmin(t)]
        assert abs(min_energy - 6.67) < 0.5
        # Zero density -> transmission = 1.
        t = np.asarray(nereids.forward_model(energy_grid, [(u238_data, 0.0)]))
        np.testing.assert_allclose(t, 1.0, atol=1e-12)
        t = nereids.forward_model(
            energy_grid, [(u238_data, 0.001)], temperature_k=300.0
        )
        assert len(t) == len(energy_grid)


# ===========================================================================
# Beer-Lambert
# ===========================================================================


class TestBeerLambert:
    """Tests for the standalone beer_lambert() function."""

    def test_basic(self):
        xs = np.array([10.0, 20.0, 30.0])
        t = np.asarray(nereids.beer_lambert(xs, 0.001))
        expected = np.exp(-0.001 * xs)
        np.testing.assert_allclose(t, expected, rtol=1e-12)


# ===========================================================================
# Doppler broadening
# ===========================================================================


class TestDopplerBroadening:
    """Tests for doppler_broaden()."""

    def test_zero_temperature_passthrough(self, u238_data, energy_grid):
        """At T=0, doppler_broaden should return the input unchanged."""
        xs_dict = nereids.cross_sections(energy_grid, u238_data)
        xs_total = np.asarray(xs_dict["total"])
        broadened = np.asarray(
            nereids.doppler_broaden(energy_grid, xs_total, 236.006, 0.0)
        )
        np.testing.assert_allclose(broadened, xs_total, rtol=1e-12)

    def test_invalid_inputs_are_refused(self):
        e = np.linspace(1.0, 10.0, 100)
        xs = np.ones(100)
        for label, call, match in (
            ("50 cross sections", lambda: nereids.doppler_broaden(e, np.ones(50), 236.0, 300.0), None),
            ("negative AWR", lambda: nereids.doppler_broaden(e, xs, -1.0, 300.0), "AWR must be positive"),
            ("negative temperature", lambda: nereids.doppler_broaden(e, xs, 236.0, -1.0), "temperature must be non-negative"),
        ):
            _refused(label, call, match=match)


# ===========================================================================
# Resolution broadening
# ===========================================================================


class TestResolutionBroadening:
    """Tests for resolution_broaden()."""

    def test_zero_resolution_passthrough(self, u238_data):
        """Zero timing and path uncertainty -> no change."""
        energies = np.linspace(1.0, 30.0, 2000)
        xs_dict = nereids.cross_sections(energies, u238_data)
        xs_total = np.asarray(xs_dict["total"])
        result = np.asarray(
            nereids.resolution_broaden(energies, xs_total, 20.0, 0.0, 0.0)
        )
        np.testing.assert_allclose(result, xs_total, rtol=1e-12)

    def test_invalid_inputs_are_refused(self):
        e = np.linspace(1.0, 10.0, 100)
        xs = np.ones(100)
        for label, call, match in (
            ("50 cross sections", lambda: nereids.resolution_broaden(e, np.ones(50), 20.0, 0.5, 0.001), None),
            ("negative flight path", lambda: nereids.resolution_broaden(e, xs, -1.0, 0.5, 0.001), "flight_path_m"),
            ("negative delta_t", lambda: nereids.resolution_broaden(e, xs, 20.0, -0.5, 0.001), "delta_t_us"),
        ):
            _refused(label, call, match=match)


class TestTabulatedKernelOrientation:
    """Regression for issue #631: tabulated kernels must be applied as a
    convolution (theory gathered at t - dt), not time-mirrored.

    Kernel convention: mode at TOF offset 0, delayed-emission tail at
    POSITIVE offsets. A delayed neutron measured at TOF t really flew
    t - dt (it is faster than nominal), so a broadened symmetric dip
    must acquire its tail toward later TOF = LOWER apparent energy:
    centroid shift and skew both strictly negative. The pre-fix code
    produced +0.297 eV / +1.53 on this exact setup.

    Also the first coverage of the load_resolution / apply_resolution
    bindings.
    """

    @staticmethod
    def _write_kernel(path):
        dt = np.linspace(-1.0, 15.0, 499)  # us
        amp = np.where(dt >= 0, np.exp(-dt / 3.0), 0.0)
        amp[np.argmin(np.abs(dt))] = 1.0  # mode at offset 0
        lines = [
            "synthetic asymmetric kernel, tail at positive TOF offsets",
            "-----",
        ]
        for eref in (10.0, 100.0):
            lines.append(f"   {eref:.5e}   0.00000e+000")
            lines += [f"{d:.15f} {a:.15e}" for d, a in zip(dt, amp)]
            lines.append("")
        path.write_text("\n".join(lines))

    def test_delayed_tail_shifts_dip_to_lower_energy(self, tmp_path):
        kernel_path = tmp_path / "synthetic_kernel.txt"
        self._write_kernel(kernel_path)
        tab = nereids.load_resolution(str(kernel_path), 25.0)

        e0 = 20.0
        e = np.linspace(e0 - 3, e0 + 3, 24001)
        spec = 1.0 - 0.6 * np.exp(-0.5 * ((e - e0) / 0.02) ** 2)
        b = np.asarray(nereids.apply_resolution(e, spec, tab))

        # Non-vacuity: the kernel must visibly reshape the dip.
        assert np.max(np.abs(b - spec)) > 0.01 * np.max(np.abs(spec))

        a = 1.0 - b
        mu = np.sum(e * a) / np.sum(a)
        sd = np.sqrt(np.sum((e - mu) ** 2 * a) / np.sum(a))
        skew = np.sum(((e - mu) / sd) ** 3 * a) / np.sum(a)

        assert mu - e0 < 0, (
            f"centroid must shift to LOWER energy (delayed arrival): "
            f"{mu - e0:+.4f} eV — positive means the kernel was applied "
            f"time-mirrored"
        )
        assert skew < 0, (
            f"broadened dip must be skewed toward LOWER energy: {skew:+.3f}"
        )


class TestTabulatedDetectorBins:
    """The public tabulated-response API integrates the loaded UDR directly
    into measured detector-time bins."""

    TOF_FACTOR = 72.298254398292800
    L = 25.0

    @staticmethod
    def _write_kernel(path):
        path.write_text(
            "\n".join(
                [
                    "synthetic asymmetric triangular response",
                    "-----",
                    "   2.50000e+001   0.00000e+000",
                    "-1.0 0.0",
                    "0.0 1.0",
                    "2.0 0.0",
                    "",
                ]
            )
        )

    def test_exact_bin_probabilities_without_window_renormalization(self, tmp_path):
        kernel_path = tmp_path / "synthetic_exact_bins.txt"
        self._write_kernel(kernel_path)
        response = nereids.load_resolution(str(kernel_path), self.L)
        arrival = self.TOF_FACTOR * self.L / np.sqrt(25.0)

        probabilities = np.asarray(
            response.detector_bin_probabilities(
                25.0,
                [arrival - 2.0, arrival - 1.0, arrival, arrival + 1.0],
                0.0,
            )
        )

        np.testing.assert_allclose(probabilities, [0.0, 1.0 / 3.0, 1.0 / 2.0])
        assert probabilities.sum() == pytest.approx(5.0 / 6.0)
        with pytest.raises(ValueError, match="flight_path"):
            nereids.load_resolution(str(kernel_path), float("nan"))


class TestTabulatedKernelWidthInterpolation:
    """Regression for issue #632: kernel width between reference energies
    must follow the physical power law, not the arithmetic blend chord.

    Symmetric Gaussian kernels (mode 0, immune to the #631 orientation)
    at 10 and 50 eV with sigma_t ~ E^-1/2 widths: a width-correct
    interpolation at 20 eV gives sigma_t = 2/sqrt(2) = 1.4142 us. The
    pre-fix element-wise blend measured 1.524 us (+7.8%); the issue's
    acceptance bar is <3% at the midpoint.
    """

    TOF_FACTOR = 72.298254398292800  # us*sqrt(eV)/m (resolution.rs)
    L = 25.0
    SIGMA_10EV = 2.0

    @classmethod
    def _write_kernel(cls, path):
        lines = ["synthetic Gaussian kernels, sigma_t ~ E^-1/2", "-----"]
        for eref in (10.0, 50.0):
            sigma = cls.SIGMA_10EV * (eref / 10.0) ** -0.5
            d = np.linspace(-6.0 * sigma, 6.0 * sigma, 499)
            a = np.exp(-0.5 * (d / sigma) ** 2)
            lines.append(f"   {eref:.5e}   0.00000e+000")
            lines += [f"{x:.15f} {y:.15e}" for x, y in zip(d, a)]
            lines.append("")
        path.write_text("\n".join(lines))

    def _measured_sigma_t(self, tab, e0):
        e = np.linspace(e0 * 0.7, e0 * 1.3, 30001)
        spec = 1.0 - 0.8 * np.exp(-0.5 * ((e - e0) / (e0 * 1e-4)) ** 2)
        b = np.asarray(nereids.apply_resolution(e, spec, tab))
        # Non-vacuity: the kernel must visibly reshape the dip.
        assert np.max(np.abs(b - spec)) > 0.01
        a = 1.0 - b
        mu = np.sum(e * a) / np.sum(a)
        sd_e = np.sqrt(np.sum((e - mu) ** 2 * a) / np.sum(a))
        tof = self.TOF_FACTOR * self.L / np.sqrt(e0)
        return sd_e * tof / (2.0 * e0)

    def test_width_follows_power_law_between_references(self, tmp_path):
        kernel_path = tmp_path / "synthetic_two_ref.txt"
        self._write_kernel(kernel_path)
        tab = nereids.load_resolution(str(kernel_path), self.L)

        for e0, expected in [
            (10.0, self.SIGMA_10EV),
            (50.0, self.SIGMA_10EV / np.sqrt(5.0)),
            (20.0, self.SIGMA_10EV / np.sqrt(2.0)),
        ]:
            measured = self._measured_sigma_t(tab, e0)
            surplus = measured / expected - 1.0
            assert abs(surplus) < 0.03, (
                f"kernel width at {e0} eV is {surplus * 100:+.1f}% off the "
                f"power law (measured {measured:.4f} us, expected "
                f"{expected:.4f} us; the pre-fix blend gave +7.8% at 20 eV)"
            )


# ===========================================================================
# LM fitting
# ===========================================================================


# (TestFitSpectrumLM and TestFitSpectrumPoisson removed — old fit_spectrum API deleted)


# ===========================================================================
# Spatial mapping (LM)
# ===========================================================================


# ===========================================================================
# Spatial mapping (Poisson)
# ===========================================================================


# ===========================================================================
# Counts-only fit API
# ===========================================================================


class TestCountsApi:
    """Construction and input validation of the counts-only fit API."""

    @staticmethod
    def _calibration():
        return nereids.Calibration(
            t0_us=nereids.Value.known(3.0),
            flight_path_m=nereids.Value.known(25.0),
            pulse=nereids.Pulse(
                alpha0=nereids.Value.known(0.35),
                alpha1=nereids.Value.known(0.05),
                beta0=nereids.Value.known(0.25),
                beta1=nereids.Value.known(0.0),
                r=nereids.Value.known(0.15),
                fwhm_squared_us2=nereids.Value.known(0.0),
                energy_span_ev=(1.0, 200.0),
            ),
        )

    def test_a_pulse_calibration_file_gives_a_calibration_with_its_prior(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(root, "tests/data/pulse_calibration/synthetic_foil.json")
        calibration = nereids.Calibration.from_pulse_calibration_file(path)
        assert calibration.pulse.has_prior
        assert not self._calibration().pulse.has_prior
        assert calibration.t0_us.kind == "fitted"
        assert calibration.pulse.alpha[0].kind == "fitted"
        assert calibration.pulse.beta[1].kind == "known"
        with pytest.raises(ValueError):
            nereids.Calibration.from_pulse_calibration_file(
                os.path.join(root, "tests/data/endf/Ta-181-file32.endf")
            )

    @pytest.mark.parametrize("with_lattice_and_background", [False, True])
    def test_expected_counts_are_the_all_known_fit_s_predicted_counts(
        self, u238_data, with_lattice_and_background
    ):
        edges = np.linspace(650.0, 760.0, 111)
        known = nereids.Value.known
        lattice = nereids.PhononSpectrum.debye(240.0, 400)
        terms = [known(0.03), known(0.02), known(0.0)]

        def foil(open_counts, sample_counts):
            return nereids.Measurement(
                time_edges_us=edges,
                charge_ratio=1.1,
                normalization=known(0.95),
                regions=[
                    nereids.Region(
                        open_counts=open_counts,
                        sample_counts=sample_counts,
                        pixels=1.0,
                        background=terms if with_lattice_and_background else [known(0.0)] * 3,
                        gamma_transmission=known(1.0),
                        open_live=np.linspace(0.90, 0.95, 110),
                        sample_live=np.linspace(0.85, 0.80, 110),
                        material=nereids.Material(
                            isotopes=[(u238_data, known(5e-4))],
                            temperature_k=known(300.0),
                            lattice=lattice if with_lattice_and_background else None,
                        ),
                    )
                ],
            )

        measurement = foil(np.full(110, 1.0e6), np.full(110, 9.0e5))
        calibration = self._calibration()
        fit = nereids.fit_counts(measurement, calibration)
        region = fit.regions[0]
        assert fit.nuclear_covariance is None
        assert region.beam_ladder_early is (region.beam_ladder_end != "the bins admit no richer beam")
        expected = nereids.expected_counts(
            measurement, calibration, [region.beam], halvings=fit.halvings
        )
        assert (expected.step_us, expected.points, expected.halvings) == (
            fit.step_us,
            fit.points,
            fit.halvings,
        )
        np.testing.assert_allclose(expected.open[0], region.predicted_open, rtol=1e-13)
        np.testing.assert_allclose(expected.sample[0], region.predicted_sample, rtol=1e-13)

        beam = nereids.Beam(
            region.beam.knot_span_us, region.beam.coefficients, region.beam.held_curvature
        )
        assert beam.intervals == region.beam.intervals
        unread = foil(np.zeros(110), np.zeros(110))
        again = nereids.expected_counts(unread, calibration, [beam], halvings=fit.halvings)
        np.testing.assert_allclose(again.sample[0], region.predicted_sample, rtol=1e-12)

        chosen = nereids.expected_counts(measurement, calibration, [beam])
        assert chosen.halvings >= 1
        coarser = nereids.expected_counts(
            measurement, calibration, [beam], halvings=chosen.halvings - 1
        )
        change = sum(
            np.sum((fine - coarse) ** 2 / fine)
            for fine, coarse in (
                (chosen.open[0], coarser.open[0]),
                (chosen.sample[0], coarser.sample[0]),
            )
        )
        assert change <= 0.01
        with pytest.raises(ValueError, match="beams"):
            nereids.expected_counts(measurement, calibration, [])
        with pytest.raises(ValueError, match="beam"):
            nereids.Beam((0.0, 1.0), [0.0] * 4)

    def test_the_grid_span_takes_t0_off_the_time_edges(self):
        edges = [float(t) for t in np.linspace(650.0, 760.0, 111)]
        low, high = nereids.grid_energy_span(edges, self._calibration())
        assert low < nereids.tof_to_energy(edges[-1] - 3.0, 25.0)
        assert high > nereids.tof_to_energy(edges[0] - 3.0, 25.0) > nereids.tof_to_energy(edges[0], 25.0)

    def test_an_open_beam_fit_gives_the_beam_of_its_counts(self):
        edges = np.linspace(650.0, 760.0, 111)
        centres = 0.5 * (edges[:-1] + edges[1:])
        open_counts = np.round(1.0e5 * (centres / 700.0) ** -1.5)
        calibration = self._calibration()
        fit = nereids.fit_open_beam(edges, open_counts, calibration)
        assert fit.converged
        assert fit.ladder_early is (fit.ladder_end != "the bins admit no richer beam")
        measurement = nereids.Measurement(
            time_edges_us=edges,
            charge_ratio=1.0,
            normalization=nereids.Value.known(1.0),
            regions=[
                nereids.Region(
                    open_counts=open_counts,
                    sample_counts=open_counts,
                    pixels=1.0,
                    background=[nereids.Value.known(0.0)] * 3,
                    gamma_transmission=nereids.Value.known(1.0),
                )
            ],
        )
        expected = nereids.expected_counts(measurement, calibration, [fit.beam])
        np.testing.assert_allclose(expected.open[0], open_counts, rtol=2e-2)
        np.testing.assert_allclose(expected.sample[0], expected.open[0], rtol=1e-12)
        assert fit.beam.per_us(700.0) > 0.0

    def test_a_fit_s_beam_rebuilt_from_its_coefficients_and_held_curvature_is_the_same_beam(self):
        # Bins of 0.25 us and a 4 us ripple from 380 us take the fit past one interval.
        edges = np.linspace(350.0, 470.0, 481)
        centres = 0.5 * (edges[:-1] + edges[1:])
        rise = np.clip((centres - 380.0) / 20.0, 0.0, 1.0)
        ripple = 0.3 * rise**2 * (3.0 - 2.0 * rise) * np.sin(2.0 * np.pi * centres / 4.0)
        x = np.log(centres / 400.0)
        open_counts = np.round(1500.0 * np.exp(0.5 * x - 2.0 * x**2) * (1.0 + ripple))
        calibration = self._calibration()
        fit = nereids.fit_open_beam(edges, open_counts, calibration)
        held = fit.beam.held_curvature
        assert held is not None and fit.beam.intervals > 1
        rebuilt = nereids.Beam(fit.beam.knot_span_us, fit.beam.coefficients, held)
        dropped = nereids.Beam(fit.beam.knot_span_us, fit.beam.coefficients)
        assert rebuilt.held_curvature == held and dropped.held_curvature is None
        measurement = nereids.Measurement(
            time_edges_us=edges,
            charge_ratio=1.0,
            normalization=nereids.Value.known(1.0),
            regions=[
                nereids.Region(
                    open_counts=open_counts,
                    sample_counts=open_counts,
                    pixels=1.0,
                    background=[nereids.Value.known(0.0)] * 3,
                    gamma_transmission=nereids.Value.known(1.0),
                )
            ],
        )
        kept = nereids.expected_counts(measurement, calibration, [fit.beam], halvings=2)
        again = nereids.expected_counts(measurement, calibration, [rebuilt], halvings=2)
        lost = nereids.expected_counts(measurement, calibration, [dropped], halvings=2)
        np.testing.assert_array_equal(again.open[0], kept.open[0])
        # The pulse's tail feeds the first bins from before the first knot.
        assert np.max(np.abs(lost.open[0] / kept.open[0] - 1.0)) > 1e-6
        with pytest.raises(ValueError, match="curvature"):
            nereids.Beam(fit.beam.knot_span_us, fit.beam.coefficients, float("nan"))

    def test_a_foil_is_calibrated_into_a_file_a_calibration_reads(self, u238_data, tmp_path):
        edges = np.linspace(650.0, 760.0, 111)
        known, measured = nereids.Value.known, nereids.Value.measured

        def foil(counts, density, temperature_k):
            return nereids.Measurement(
                time_edges_us=edges,
                charge_ratio=1.0,
                normalization=known(1.0),
                regions=[
                    nereids.Region(
                        open_counts=np.full(110, 1.0e6),
                        sample_counts=counts,
                        pixels=1.0,
                        background=[known(0.0)] * 3,
                        gamma_transmission=known(1.0),
                        material=nereids.Material(
                            isotopes=[(u238_data, density)],
                            temperature_k=temperature_k,
                        ),
                    )
                ],
            )

        def calibration(alpha0):
            return nereids.Calibration(
                t0_us=known(3.0),
                flight_path_m=known(25.0),
                pulse=nereids.Pulse(
                    alpha0=alpha0,
                    alpha1=known(1.0),
                    beta0=known(0.08),
                    beta1=known(0.0),
                    r=known(0.2),
                    fwhm_squared_us2=known(0.0),
                    energy_span_ev=(1.0, 200.0),
                ),
            )

        model = nereids.fit_counts(
            foil(np.full(110, 1.0e6), known(5e-4), known(300.0)),
            calibration(known(0.5)),
        )
        counts = np.round(np.asarray(model.regions[0].predicted_sample))
        start = calibration(nereids.Value.fitted(0.4))
        path = str(tmp_path / "foil.json")
        runs = {"foil": "foil-a", "open_run": "run-1", "sample_run": "run-2"}
        measured_foil = foil(counts, measured(5e-4, 5e-6), measured(300.0, 5.0))
        fit = nereids.calibrate_pulse(measured_foil, start, path, **runs)
        assert fit.converged and fit.unconverged is None
        assert fit.alpha[0] == pytest.approx(0.5, rel=0.02)
        read = nereids.Calibration.from_pulse_calibration_file(path)
        assert read.pulse.has_prior
        assert read.pulse.alpha[0].kind == "fitted"
        assert read.pulse.alpha[0].value == fit.alpha[0]
        assert read.pulse.alpha[1].kind == "known"
        unmeasured = foil(counts, measured(5e-4, 5e-6), nereids.Value.fitted(300.0))
        with pytest.raises(ValueError, match="temperature"):
            nereids.calibrate_pulse(
                unmeasured, start, str(tmp_path / "refused.json"), **runs
            )
        assert not (tmp_path / "refused.json").exists()
        held_path = str(tmp_path / "known.json")
        held = nereids.calibrate_pulse(foil(counts, measured(5e-4, 5e-6), known(300.0)), start, held_path, **runs)
        assert held.converged
        assert held.regions[0].temperature_k == 300.0
        assert nereids.Calibration.from_pulse_calibration_file(held_path).pulse.has_prior
        instrument = nereids.Calibration.from_pulse_calibration_file(held_path, held=True)
        assert not instrument.pulse.has_prior
        assert instrument.t0_us.kind == instrument.flight_path_m.kind == "known"
        assert instrument.t0_us.value == held.t0_us
        assert instrument.pulse.alpha[0].kind == "known"
        assert instrument.pulse.alpha[0].value == held.alpha[0]
        reread = nereids.fit_counts(foil(counts, measured(5e-4, 5e-6), known(300.0)), instrument)
        assert (reread.t0_us, reread.alpha[0]) == (held.t0_us, held.alpha[0])

        def second(alpha0, name):
            other = nereids.fit_counts(
                foil(np.full(110, 1.0e6), known(5e-4), known(300.0)),
                calibration(known(alpha0)),
            )
            counts = np.round(np.asarray(other.regions[0].predicted_sample))
            file = str(tmp_path / name)
            nereids.calibrate_pulse(
                foil(counts, measured(5e-4, 5e-6), measured(300.0, 5.0)),
                start,
                file,
                foil="foil-b",
                open_run="run-1",
                sample_run="run-3",
            )
            return file

        unchecked = open(path).read()
        assert json.loads(unchecked)["transfer"] == "unchecked"
        with pytest.raises(ValueError, match="does not transfer"):
            nereids.record_pulse_transfer(path, second(0.7, "other-pulse.json"))
        assert open(path).read() == unchecked
        d2, dof, p = nereids.record_pulse_transfer(path, second(0.5, "same-pulse.json"))
        assert (dof, p > 0.01) == (1, True) and d2 >= 0.0
        assert json.loads(open(path).read())["transfer"]["p"] == p
        assert nereids.Calibration.from_pulse_calibration_file(path).pulse.has_prior
        with pytest.raises(ValueError, match="physically different"):
            nereids.record_pulse_transfer(path, path)
        with pytest.raises(OSError):
            nereids.calibrate_pulse(
                measured_foil, start, str(tmp_path / "absent" / "foil.json"), **runs
            )
        assert sorted(file.name for file in tmp_path.iterdir()) == [
            "foil.json",
            "known.json",
            "other-pulse.json",
            "same-pulse.json",
        ]

    def test_a_resonance_covariance_reaches_the_material(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(root, "tests/data/endf/Ta-181-file32.endf")
        data = nereids.load_endf_file(path)
        covariance = nereids.load_resonance_covariance(data, (22.0, 24.0), path=path)
        assert covariance is not None
        n = 3 * len(covariance.resonances)
        assert n > 0 and covariance.covariance.shape == (n, n)
        np.testing.assert_array_equal(covariance.covariance, covariance.covariance.T)
        material = nereids.Material(
            isotopes=[(data, nereids.Value.fitted(1e-4))],
            temperature_k=nereids.Value.known(293.6),
            covariances=[(0, covariance)],
        )
        [(index, carried)] = material.covariances
        assert index == 0
        np.testing.assert_array_equal(carried.covariance, covariance.covariance)
        assert carried.resonances == covariance.resonances

    def test_a_material_states_the_ranges_a_fit_leaves_out(self, u238_data):
        known = nereids.Value.known

        def fit(excluded_ranges, counts=np.full(110, 1.0e6)):
            material = nereids.Material(
                isotopes=[(u238_data, known(5e-4))],
                temperature_k=known(300.0),
                excluded_ranges=excluded_ranges,
            )
            assert material.excluded_ranges == excluded_ranges
            measurement = nereids.Measurement(
                time_edges_us=np.linspace(650.0, 760.0, 111),
                charge_ratio=1.0,
                normalization=known(1.0),
                regions=[
                    nereids.Region(
                        open_counts=np.full(110, 1.0e6),
                        sample_counts=counts,
                        pixels=1.0,
                        background=[known(0.0)] * 3,
                        gamma_transmission=known(1.0),
                        material=material,
                    )
                ],
            )
            return nereids.fit_counts(measurement, self._calibration())

        model = fit([])
        assert model.regions[0].excluded_bins == []
        counts = np.round(np.asarray(model.regions[0].predicted_sample))
        stated = [(6.5, 6.9, "evaluated line misplaced")]
        left_out = fit(stated, counts).regions[0].excluded_bins
        assert left_out and all(0 <= k < 110 for k in left_out)
        with pytest.raises(ValueError, match="reason"):
            fit([(6.5, 6.9, " ")], counts)

    def test_measurement_round_trip(self, u238_data):
        material = nereids.Material(
            isotopes=[(u238_data, nereids.Value.fitted(0.001))],
            temperature_k=nereids.Value.known(293.6),
        )
        region = nereids.Region(
            open_counts=[100.0] * 4,
            sample_counts=[80.0] * 4,
            pixels=1.0,
            background=[nereids.Value.known(0.0)] * 3,
            gamma_transmission=nereids.Value.known(1.0),
            material=material,
        )
        measurement = nereids.Measurement(
            time_edges_us=[1.0, 2.0, 3.0, 4.0, 5.0],
            charge_ratio=1.0,
            normalization=nereids.Value.fitted(1.0),
            regions=[region],
        )
        assert measurement.time_edges_us == [1.0, 2.0, 3.0, 4.0, 5.0]
        assert measurement.charge_ratio == 1.0
        assert measurement.regions[0].pixels == 1.0
        assert measurement.regions[0].material.isotopes[0][0].z == u238_data.z
        assert measurement.room_background is None
        room = nereids.RoomBackground(nereids.Value.fitted(0.5), (3.0e4, 2.5e4))
        measurement = nereids.Measurement(
            time_edges_us=[1.0, 2.0, 3.0, 4.0, 5.0],
            charge_ratio=1.0,
            normalization=nereids.Value.fitted(1.0),
            regions=[region],
            room_background=room,
        )
        assert measurement.room_background.rate.value == 0.5
        assert measurement.room_background.frames == (3.0e4, 2.5e4)
        assert material.thickness_variance.value == 0.0
        assert material.lattice is None
        debye = nereids.PhononSpectrum.debye(240.0)
        assert abs(debye.max_ev - 240.0 * 8.617333262e-5) < 1e-12
        crystal = nereids.Material(
            isotopes=[(u238_data, nereids.Value.fitted(0.001))],
            temperature_k=nereids.Value.known(300.0),
            lattice=debye,
        )
        assert crystal.lattice.effective_temperature_k(300.0) > 300.0
        for kelvin in (-300.0, 0.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="finite and positive"):
                debye.effective_temperature_k(kelvin)
        with pytest.raises(ValueError, match="phonon spectrum"):
            nereids.PhononSpectrum(1e-3, [1.0, 2.0])
        uneven = nereids.Material(
            isotopes=[(u238_data, nereids.Value.fitted(0.001))],
            temperature_k=nereids.Value.known(293.6),
            thickness_variance=nereids.Value.fitted(0.05),
        )
        assert uneven.thickness_variance.value == 0.05
        assert region.capture_gammas.value == 0.0
        pulse = self._calibration().pulse
        assert pulse.r_high is None
        rising = nereids.Pulse(
            alpha0=pulse.alpha[0],
            alpha1=pulse.alpha[1],
            beta0=pulse.beta[0],
            beta1=pulse.beta[1],
            r=pulse.r,
            fwhm_squared_us2=pulse.fwhm_squared_us2,
            energy_span_ev=pulse.energy_span_ev,
            r_high=nereids.Value.fitted(0.3),
            detector_tail=(nereids.Value.fitted(0.1), nereids.Value.known(1.5)),
            exponents=(nereids.Value.fitted(0.4), nereids.Value.known(0.45)),
        )
        assert (rising.r_high.kind, rising.r_high.value) == ("fitted", 0.3)
        assert [(p.kind, p.value) for p in pulse.exponents] == [("known", 0.5)] * 2
        assert [(p.kind, p.value) for p in rising.exponents] == [
            ("fitted", 0.4),
            ("known", 0.45),
        ]
        assert pulse.detector_tail is None
        f, decay = rising.detector_tail
        assert (f.kind, f.value, decay.kind, decay.value) == ("fitted", 0.1, "known", 1.5)
        assert region.in_scatter.value == 0.0
        assert region.timing_offset_us.value == 0.0
        late = nereids.Region(
            open_counts=[100.0] * 4,
            sample_counts=[80.0] * 4,
            pixels=1.0,
            background=[nereids.Value.known(0.0)] * 3,
            gamma_transmission=nereids.Value.known(1.0),
            timing_offset_us=nereids.Value.fitted(0.02),
        )
        assert (late.timing_offset_us.kind, late.timing_offset_us.value) == ("fitted", 0.02)
        assert measurement.spread is None
        spread = nereids.Spread(
            nereids.Value.fitted(0.1), [(1.0, 2.5)], (4, 4), [[(0, 0), (1, 1)]]
        )
        spread_measurement = nereids.Measurement(
            time_edges_us=[1.0, 2.0, 3.0, 4.0, 5.0],
            charge_ratio=1.0,
            normalization=nereids.Value.fitted(1.0),
            regions=[region],
            spread=spread,
        )
        assert spread_measurement.spread.share.value == 0.1
        assert spread_measurement.spread.kernel == [(1.0, 2.5)]
        assert measurement.environment_scatter is None
        scattered = nereids.Measurement(
            time_edges_us=[1.0, 2.0, 3.0, 4.0, 5.0],
            charge_ratio=1.0,
            normalization=nereids.Value.fitted(1.0),
            regions=[region],
            environment_scatter=nereids.EnvironmentScatter(
                nereids.Value.fitted(0.09), [10.0] * 4, [6.0] * 4
            ),
        )
        assert scattered.environment_scatter.fraction.value == 0.09
        assert nereids.EnvironmentScatter.full_detector(nereids.Value.known(0.1)).fraction.value == 0.1
        measured = nereids.EnvironmentScatter(
            nereids.Value.known(0.1), [4.0], [3.0], photon_mean=([0.5], [0.25])
        )
        assert measured.fraction.value == 0.1
        assert measurement.filter is None
        filtered = nereids.Measurement(
            time_edges_us=[1.0, 2.0, 3.0, 4.0, 5.0],
            charge_ratio=1.0,
            normalization=nereids.Value.fitted(1.0),
            regions=[region],
            filter=nereids.Filter(
                [(_make_single_resonance(), 1.0)], nereids.Value.fitted(2e-4), 295.0
            ),
        )
        assert filtered.filter.areal_density.value == 2e-4
        assert filtered.filter.temperature_k == 295.0
        known = nereids.Value.known(2.0)
        assert known.kind == "known" and known.value == 2.0
        assert nereids.Value.fitted(1.0).kind == "fitted"
        measured = nereids.Value.measured(1.0, 0.1)
        assert measured.kind == "measured" and measured.sd == 0.1
        within = nereids.Value.within(1.0, 0.5, 1.5)
        assert (within.kind, within.start, within.lower, within.upper) == (
            "within",
            1.0,
            0.5,
            1.5,
        )

    def test_furnace_scatter_moves_only_neutrons_in_both_coverage_modes(self, u238_data):
        known = nereids.Value.known
        bins = 50
        fraction = known(0.2)
        material = nereids.Material(
            isotopes=[(u238_data, known(0.0))], temperature_k=known(300.0)
        )
        # Neutrons per bin before scatter: open (240, 560), sample (360, 560).
        # Local photons per bin: open (200, 200), sample (100, 200).
        observed = [(472, 480), (728, 740)]
        regions = [
            nereids.Region(
                open_counts=[open_counts] * bins,
                sample_counts=[sample_counts] * bins,
                pixels=1.0,
                background=[known(b0), known(0.0), known(0.0)],
                gamma_transmission=known(gamma),
                material=absorber,
            )
            for (open_counts, sample_counts), b0, gamma, absorber in zip(
                observed, [0.5, 0.0], [0.5, 1.0], [material, None]
            )
        ]

        def fit(coverage, source):
            return nereids.fit_counts(
                nereids.Measurement(
                    time_edges_us=np.arange(650.0, 651.0 + bins),
                    charge_ratio=1.0,
                    normalization=known(1.0),
                    time_background=[known(200.0), known(0.0), known(1.0)],
                    regions=coverage,
                    environment_scatter=source,
                ),
                self._calibration(),
            )

        def measured(photons=None):
            return nereids.EnvironmentScatter(
                fraction, [600.0] * bins, [610.0] * bins, photon_mean=photons
            )

        full = fit(regions, nereids.EnvironmentScatter.full_detector(fraction))
        partial = fit(regions[:1], measured(([200.0] * bins, [150.0] * bins)))
        for result in [full, partial]:
            assert result.converged
            for region, (open_counts, sample_counts) in zip(result.regions, observed):
                np.testing.assert_array_equal(np.rint(region.predicted_open), open_counts)
                np.testing.assert_array_equal(np.rint(region.predicted_sample), sample_counts)

        with pytest.raises(ValueError, match="mean photon counts"):
            fit(regions[:1], measured())
        with pytest.raises(ValueError, match="photon counts exceed"):
            fit(regions[:1], measured(([200.0] * bins, [611.0] * bins)))

    def test_fit_counts_requires_a_material(self):
        measurement = nereids.Measurement(
            time_edges_us=[1.0, 2.0, 3.0],
            charge_ratio=1.0,
            normalization=nereids.Value.known(1.0),
            regions=[
                nereids.Region(
                    open_counts=[10.0, 10.0],
                    sample_counts=[5.0, 5.0],
                    pixels=1.0,
                    background=[nereids.Value.known(0.0)] * 3,
                    gamma_transmission=nereids.Value.known(1.0),
                )
            ],
        )
        with pytest.raises(ValueError):
            nereids.fit_counts(measurement, self._calibration())

    def test_map_measurement_patches(self, u238_data):
        material = nereids.Material(
            isotopes=[(u238_data, nereids.Value.fitted(0.001))],
            temperature_k=nereids.Value.known(293.6),
        )
        counts = np.ones((3, 2, 2), dtype=np.float64)
        map_measurement = nereids.MapMeasurement(
            time_edges_us=[1.0, 2.0, 3.0, 4.0],
            open_counts=counts,
            sample_counts=counts,
            excluded=np.zeros((2, 2), dtype=bool),
            sample=np.ones((2, 2), dtype=bool),
            empty=np.zeros((2, 2), dtype=bool),
            material=material,
            charge_ratio=1.0,
            normalization=nereids.Value.fitted(1.0),
            background=[nereids.Value.known(0.0)] * 3,
            binning=1,
        )
        patches = map_measurement.patches()
        assert len(patches) == 2 and len(patches[0]) == 2
        assert all(patch.kind == "sample" for row in patches for patch in row)
        assert map_measurement.binning == 1

    def test_map_patches_carry_their_joint_covariance(self, u238_data):
        edges = np.linspace(350.0, 440.0, 31)
        known = nereids.Value.known
        flat = np.full(30, 1.0e4)
        model = nereids.fit_counts(
            nereids.Measurement(
                time_edges_us=edges,
                charge_ratio=1.0,
                normalization=known(1.0),
                regions=[
                    nereids.Region(
                        open_counts=flat,
                        sample_counts=flat,
                        pixels=1.0,
                        background=[known(0.0)] * 3,
                        gamma_transmission=known(1.0),
                        material=nereids.Material(
                            isotopes=[(u238_data, known(5e-4))],
                            temperature_k=known(300.0),
                        ),
                    )
                ],
            ),
            self._calibration(),
        )
        sample = np.round(np.asarray(model.regions[0].predicted_sample))
        result = nereids.fit_map(
            nereids.MapMeasurement(
                time_edges_us=edges,
                open_counts=np.repeat(flat[:, None, None], 2, axis=2),
                sample_counts=np.repeat(sample[:, None, None], 2, axis=2),
                excluded=np.zeros((1, 2), dtype=bool),
                sample=np.ones((1, 2), dtype=bool),
                empty=np.zeros((1, 2), dtype=bool),
                material=nereids.Material(
                    isotopes=[(u238_data, nereids.Value.fitted(4e-4))],
                    temperature_k=known(300.0),
                ),
                charge_ratio=1.0,
                normalization=nereids.Value.fitted(1.0),
                background=[known(0.0)] * 3,
            ),
            self._calibration(),
        )
        assert result.converged
        assert math.isfinite(result.grid_spread) and result.grid_spread <= result.grid_bound
        assert len(result.quantities) == 1
        for j in range(2):
            covariance = np.asarray(result.covariance((0, j)))
            assert covariance.shape == (1, 1)
            assert np.sqrt(covariance[0, 0]) == pytest.approx(
                result.density_sd[0][0, j], rel=1e-12
            )
            assert np.asarray(result.sensitivity((0, j))).shape == (1, len(result.shared))
        cross = np.asarray(result.cross_covariance((0, 0), (0, 1)))
        np.testing.assert_allclose(
            cross, np.asarray(result.cross_covariance((0, 1), (0, 0))).T, rtol=1e-12
        )
        assert cross[0, 0] > 0.0
        assert result.covariance((5, 5)) is None

    def test_default_empty_background_predicts_equal_empty_run_counts(self, u238_data):
        counts = np.full((12, 1, 2), 100.0)
        measurement = nereids.MapMeasurement(
            time_edges_us=np.linspace(350.0, 440.0, 13),
            open_counts=counts,
            sample_counts=counts,
            excluded=np.zeros((1, 2), dtype=bool),
            sample=np.array([[True, False]]),
            empty=np.array([[False, True]]),
            material=nereids.Material(
                isotopes=[(u238_data, nereids.Value.known(0.0))],
                temperature_k=nereids.Value.known(300.0),
            ),
            charge_ratio=1.0,
            normalization=nereids.Value.known(1.0),
            background=[nereids.Value.known(0.0)] * 3,
        )
        result = nereids.fit_map(measurement, self._calibration())
        identified = np.asarray(result.identified)
        assert identified.shape == (1, 2) and identified.dtype == np.bool_
        assert result.empty is not None
        np.testing.assert_allclose(
            result.empty.predicted_sample, result.empty.predicted_open,
            rtol=1e-12, atol=1e-10,
        )


# ===========================================================================
# Normalization
# ===========================================================================


# ===========================================================================
# Pixel masks (pipeline-integrity screens, #643)
# ===========================================================================


class TestPixelMasks:
    """Tests for detect_dead_pixels, detect_hot_pixels,
    detect_dead_pixels_chunked, and detect_bad_pixels (#643)."""

    def test_detect_dead_pixels_backcompat(self):
        """The original all-zero-stack detector is unchanged."""
        data = np.full((3, 2, 2), 5.0)
        data[:, 0, 0] = 0.0
        mask = np.asarray(nereids.detect_dead_pixels(data))
        assert mask.dtype == np.bool_
        assert mask.shape == (2, 2)
        assert mask[0, 0]
        assert not mask[1, 1]

    def test_detect_bad_pixels_union(self):
        """dead(sample) | hot(sample) | dead(ob) | hot(ob); low-count kept."""
        sample = np.full((3, 3, 3), 100.0)
        sample[:, 0, 0] = 0.0  # dead in sample only
        sample[:, 1, 2] = 0.0
        sample[0, 1, 2] = 1.0  # low-count-ALIVE: 1 total count
        ob = np.full((3, 3, 3), 200.0)
        ob[:, 0, 1] = 0.0  # dead in OB only
        ob[:, 2, 2] = 65535.0  # hot (railed) in OB only

        mask = np.asarray(nereids.detect_bad_pixels(sample, ob))
        assert mask.dtype == np.bool_
        assert mask.shape == (3, 3)
        assert mask[0, 0], "dead-in-sample-only must be flagged"
        assert mask[0, 1], "dead-in-OB-only must be flagged"
        assert mask[2, 2], "hot-in-OB-only must be flagged"
        assert not mask[1, 2], "low-count-alive pixel must be kept"
        assert mask.sum() == 3

    def test_detect_bad_pixels_hot_k_mad_none_disables_hot(self):
        sample = np.full((3, 3, 3), 100.0)
        sample[:, 1, 1] = 65535.0  # railed
        dead_only = np.asarray(nereids.detect_bad_pixels(sample, hot_k_mad=None))
        assert not dead_only.any()
        with_hot = np.asarray(nereids.detect_bad_pixels(sample))
        assert with_hot[1, 1]

    def test_detect_hot_pixels_flags_railed_keeps_low_count(self):
        data = np.full((3, 3, 3), 100.0)
        data[:, 2, 0] = 65535.0  # railed
        data[:, 0, 2] = 0.0
        data[1, 0, 2] = 1.0  # low-count-alive
        mask = np.asarray(nereids.detect_hot_pixels(data))
        assert mask[2, 0], "railed pixel must be flagged"
        assert not mask[0, 2], "low-count-alive pixel must be kept"
        assert mask.sum() == 1

    def test_detect_dead_pixels_chunked_catches_intermittent(self):
        chunk0 = np.full((3, 2, 2), 5.0)
        chunk0[:, 0, 1] = 0.0  # dead throughout chunk 0 only
        chunk1 = np.full((3, 2, 2), 5.0)
        mask = np.asarray(nereids.detect_dead_pixels_chunked([chunk0, chunk1]))
        assert mask[0, 1]
        assert mask.sum() == 1
        # The gap being closed: the summed stack cannot see it.
        summed_mask = np.asarray(nereids.detect_dead_pixels(chunk0 + chunk1))
        assert not summed_mask[0, 1]

    def test_invalid_stacks_are_refused(self):
        sample = np.ones((3, 2, 2))
        ob = np.ones((3, 2, 3))
        data = np.ones((2, 2, 2))
        data[0, 0, 0] = np.nan
        # An empty time axis would pass the all-zero dead test and mask the whole detector.
        empty = np.empty((0, 2, 2))
        cases = [
            ("bad: shapes differ", lambda: nereids.detect_bad_pixels(sample, ob), "[Ss]hape"),
            ("chunked: shapes differ", lambda: nereids.detect_dead_pixels_chunked([sample, ob]), "[Ss]hape"),
            ("bad: NaN", lambda: nereids.detect_bad_pixels(data), None),
            ("hot: NaN", lambda: nereids.detect_hot_pixels(data), None),
            ("chunked: NaN", lambda: nereids.detect_dead_pixels_chunked([data]), None),
            ("chunked: no chunks", lambda: nereids.detect_dead_pixels_chunked([]), None),
            ("bad: empty sample", lambda: nereids.detect_bad_pixels(empty), None),
            ("bad: empty open beam", lambda: nereids.detect_bad_pixels(np.ones((3, 2, 2)), empty), None),
            ("hot: empty", lambda: nereids.detect_hot_pixels(empty), None),
            ("chunked: empty", lambda: nereids.detect_dead_pixels_chunked([empty]), None),
        ]
        for bad_k in (0.0, -1.0, float("nan"), float("inf")):
            cases.append((f"hot: k_mad {bad_k}", lambda bad_k=bad_k: nereids.detect_hot_pixels(np.ones((2, 2, 2)), k_mad=bad_k), "k_mad"))
            cases.append((f"bad: k_mad {bad_k}", lambda bad_k=bad_k: nereids.detect_bad_pixels(np.ones((2, 2, 2)), hot_k_mad=bad_k), "k_mad"))
        for label, call, match in cases:
            _refused(label, call, match=match)


# ===========================================================================
# TIFF I/O
# ===========================================================================


class TestTiffIO:
    """Tests for load_tiff_stack and related I/O.

    Uses tifffile for writing synthetic test TIFFs.
    """

    def test_roundtrip_tiff_stack(self):
        """Write a multi-frame TIFF and load it back."""
        tifffile = pytest.importorskip("tifffile")
        n_frames, h, w = 5, 8, 10
        data = np.random.default_rng(42).random((n_frames, h, w)).astype(
            np.float32
        )

        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as f:
            path = f.name
        try:
            tifffile.imwrite(path, data)
            loaded = np.asarray(nereids.load_tiff_stack(path))
            assert loaded.shape == (n_frames, h, w)
            np.testing.assert_allclose(loaded, data.astype(np.float64), atol=1e-5)
        finally:
            os.unlink(path)

    def test_missing_files_and_mismatched_sidecars_raise_python_errors(self):
        with pytest.raises(OSError):
            nereids.load_tiff_stack("/nonexistent/path.tif")

        # Only a genuine NotFound maps to FileNotFoundError; other open failures stay OSError.
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = os.path.join(tmpdir, "no_such.tif")
            with pytest.raises(FileNotFoundError):
                nereids.load_tiff_stack(missing)

        # A frame-count mismatch raises ValueError; a missing sidecar FileNotFoundError.
        with tempfile.TemporaryDirectory() as tmpdir:
            sidecar = os.path.join(tmpdir, "run_Spectra.txt")
            with open(sidecar, "w") as fh:
                fh.write("0.001,10\n0.002,20\n0.003,30\n")

            with pytest.raises(ValueError):
                nereids.read_tof_sidecar(sidecar, n_frames=7)

            with pytest.raises(FileNotFoundError):
                nereids.read_tof_sidecar(
                    os.path.join(tmpdir, "missing_Spectra.txt")
                )

        # NotADirectoryError only for a path that exists but is a file.
        tifffile = pytest.importorskip("tifffile")
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(FileNotFoundError):
                nereids.load_tiff_folder(os.path.join(tmpdir, "no_such_dir"))

            file_path = os.path.join(tmpdir, "frame_0000.tif")
            tifffile.imwrite(file_path, np.ones((2, 2), dtype=np.uint16))
            with pytest.raises(NotADirectoryError):
                nereids.load_tiff_folder(file_path)

    @staticmethod
    def _write_chunked_folder(tmpdir, n_frames=4, h=2, w=3):
        """Write a 2-chunk VENUS-style folder (run_764_* / run_765_*).

        Frame f of chunk c holds the constant value ``(c - 763) * 100 + f``
        so per-element sums are easy to assert.  Returns the expected
        summed stack.
        """
        import tifffile

        expected = np.zeros((n_frames, h, w))
        for c in (764, 765):
            for f in range(n_frames):
                value = (c - 763) * 100 + f
                frame = np.full((h, w), value, dtype=np.uint16)
                tifffile.imwrite(
                    os.path.join(tmpdir, f"run_{c}_{f:04d}.tif"), frame
                )
                expected[f] += value
        return expected

    def test_load_tiff_folder_chunked_sums(self):
        """A 2-chunk folder sums element-wise by default, warns, and reports its provenance."""
        pytest.importorskip("tifffile")
        n_frames, h, w = 4, 2, 3

        with tempfile.TemporaryDirectory() as tmpdir:
            expected = self._write_chunked_folder(tmpdir, n_frames, h, w)

            summed = np.asarray(nereids.load_tiff_folder(tmpdir))
            assert summed.shape == (n_frames, h, w)
            np.testing.assert_allclose(summed, expected)

            legacy = np.asarray(nereids.load_tiff_folder(tmpdir, sum_chunks=False))
            assert legacy.shape == (2 * n_frames, h, w)
            # Lexicographic order: all of chunk 764, then all of chunk 765.
            assert legacy[0, 0, 0] == 100.0
            assert legacy[n_frames, 0, 0] == 200.0

        pytest.importorskip("tifffile")
        n_frames, h, w = 4, 2, 3

        with tempfile.TemporaryDirectory() as tmpdir:
            expected = self._write_chunked_folder(tmpdir, n_frames, h, w)

            with pytest.warns(
                UserWarning,
                match=r"summed 2 DAQ chunks \(764, 765\).*sum_chunks=False",
            ):
                arr, info = nereids.load_tiff_folder(tmpdir, return_info=True)

            np.testing.assert_allclose(np.asarray(arr), expected)
            assert info == {
                "n_files": 2 * n_frames,
                "n_chunks": 2,
                "chunk_ids": [764, 765],
                "chunks_summed": True,
                "n_clipped_pixels": 0,
                "n_unrecognized_files": 0,
                "unrecognized_examples": [],
                "chunk_inconsistent": False,
            }

    def test_pixel_policy_rejects_clips_or_allows(self):
        # A negative signed pixel rejects by default, naming detect_bad_pixels.
        tifffile = pytest.importorskip("tifffile")
        frame = np.array([[10, -32554], [30, 40]], dtype=np.int16)

        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as f:
            path = f.name
        try:
            tifffile.imwrite(path, frame)

            with pytest.raises(ValueError, match="detect_bad_pixels"):
                nereids.load_tiff_stack(path)

            clipped = np.asarray(nereids.load_tiff_stack(path, pixel_policy="clip"))
            assert clipped[0, 0, 1] == 0.0
            assert clipped[0, 0, 0] == 10.0

            allowed = np.asarray(nereids.load_tiff_stack(path, pixel_policy="allow"))
            assert allowed[0, 0, 1] == -32554.0
        finally:
            os.unlink(path)

        # A NaN float pixel rejects by default and passes under "allow".
        tifffile = pytest.importorskip("tifffile")
        frame = np.array([[1.0, np.nan], [3.0, 4.0]], dtype=np.float32)

        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as f:
            path = f.name
        try:
            tifffile.imwrite(path, frame)

            with pytest.raises(ValueError):
                nereids.load_tiff_stack(path)

            allowed = np.asarray(nereids.load_tiff_stack(path, pixel_policy="allow"))
            assert np.isnan(allowed[0, 0, 1])
        finally:
            os.unlink(path)

        # "clip" warns with the count of clipped pixels.
        tifffile = pytest.importorskip("tifffile")
        frame = np.array([[10, -5], [-3, 40]], dtype=np.int16)

        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as f:
            path = f.name
        try:
            tifffile.imwrite(path, frame)
            with pytest.warns(UserWarning, match=r"2 negative pixel\(s\) clipped"):
                clipped = np.asarray(
                    nereids.load_tiff_stack(path, pixel_policy="clip")
                )
            assert clipped[0, 0, 1] == 0.0
            assert clipped[0, 1, 0] == 0.0
        finally:
            os.unlink(path)

        # An invalid policy lists the accepted options.
        tifffile = pytest.importorskip("tifffile")
        frame = np.ones((2, 2), dtype=np.uint16)

        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as f:
            path = f.name
        try:
            tifffile.imwrite(path, frame)
            with pytest.raises(ValueError, match="reject"):
                nereids.load_tiff_stack(path, pixel_policy="bogus")
            with pytest.raises(ValueError, match="allow"):
                nereids.load_tiff_folder(
                    os.path.dirname(path), pixel_policy="bogus"
                )
        finally:
            os.unlink(path)

    def test_venus_run_folder_three_calls(self):
        """T43 (acceptance): a 2-chunk VENUS run folder with a
        *_Spectra.txt sidecar loads to stack + energy axis in 3 calls."""
        pytest.importorskip("tifffile")
        n_frames, h, w = 4, 2, 3

        with tempfile.TemporaryDirectory() as tmpdir:
            expected = self._write_chunked_folder(tmpdir, n_frames, h, w)
            # A sidecar shaped like VENUS autoreduce output: header "shutter_time,counts",
            # first start 1.12e-6 s (autoreduce drops 7 pre-trigger bins of 160 ns), 1.6e-7 s steps.
            sidecar = os.path.join(tmpdir, "run_Spectra.txt")
            with open(sidecar, "w") as fh:
                fh.write("shutter_time,counts\n")
                for f in range(n_frames):
                    fh.write(f"{1.12e-6 + f * 1.6e-7:.10e},{100 + f}\n")

            # Call 1: chunk-aware stack (the sidecar .txt is ignored by
            # the TIFF extension filter).
            counts = np.asarray(nereids.load_tiff_folder(tmpdir))
            # Call 2: sidecar -> N+1 ascending µs edges, validated.
            edges_us = np.asarray(
                nereids.read_tof_sidecar(sidecar, n_frames=counts.shape[0])
            )
            # Call 3: energy centers.
            energies = np.asarray(
                nereids.tof_to_energy_centers(edges_us, 25.0)
            )

            assert counts.shape == (n_frames, h, w)
            np.testing.assert_allclose(counts, expected)
            assert edges_us.shape == (n_frames + 1,)
            # 1.12 us first edge, 0.16 us steps (seconds -> us conversion).
            np.testing.assert_allclose(edges_us[0], 1.12, rtol=1e-12)
            np.testing.assert_allclose(np.diff(edges_us), 0.16, rtol=1e-9)
            assert np.all(np.diff(edges_us) > 0)
            assert energies.shape == (n_frames,)
            assert np.all(np.diff(energies) > 0)

    def test_plain_folder_no_warning(self):
        """T48: a plain (non-chunked) clean folder loads with no warning;
        return_info reports the un-chunked layout."""
        tifffile = pytest.importorskip("tifffile")
        n_frames, h, w = 3, 2, 2

        with tempfile.TemporaryDirectory() as tmpdir:
            for i in range(n_frames):
                tifffile.imwrite(
                    os.path.join(tmpdir, f"frame_{i:04d}.tif"),
                    np.ones((h, w), dtype=np.uint16),
                )
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                arr, info = nereids.load_tiff_folder(tmpdir, return_info=True)
            assert np.asarray(arr).shape == (n_frames, h, w)
            assert info == {
                "n_files": n_frames,
                "n_chunks": 0,
                "chunk_ids": [],
                "chunks_summed": False,
                "n_clipped_pixels": 0,
                "n_unrecognized_files": 0,
                "unrecognized_examples": [],
                "chunk_inconsistent": False,
            }

    def test_warning_attributed_to_caller(self):
        """T50: TIFF-load warnings are attributed to this file (the
        Python call site).  pyo3 functions execute in the caller's frame,
        so stacklevel=1 already points there; stacklevel=2 would blame
        the caller's caller (pytest internals in this suite).  pytest.warns
        checks only category/message, so assert the filename explicitly."""
        pytest.importorskip("tifffile")
        with tempfile.TemporaryDirectory() as tmpdir:
            self._write_chunked_folder(tmpdir)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                nereids.load_tiff_folder(tmpdir)
        assert len(w) == 1
        assert issubclass(w[0].category, UserWarning)
        assert w[0].filename == __file__

    def test_return_info_is_keyword_only(self):
        """T52: return_info is keyword-only at runtime, matching the
        .pyi overloads; passing it positionally raises TypeError."""
        tifffile = pytest.importorskip("tifffile")
        with tempfile.TemporaryDirectory() as tmpdir:
            tifffile.imwrite(
                os.path.join(tmpdir, "frame_0000.tif"),
                np.ones((2, 2), dtype=np.uint16),
            )
            arr, info = nereids.load_tiff_folder(
                tmpdir, None, True, "reject", return_info=True
            )
            assert np.asarray(arr).shape == (1, 2, 2)
            assert info["n_files"] == 1
            with pytest.raises(TypeError):
                nereids.load_tiff_folder(tmpdir, None, True, "reject", True)

    def test_mixed_folder_warns_and_counts_unrecognized(self):
        """T53: a mixed folder (chunk-patterned files plus a stray TIFF)
        falls back to legacy lexicographic loading with a UserWarning
        counting and naming the non-conforming files; return_info reports
        the same via n_unrecognized_files / unrecognized_examples."""
        tifffile = pytest.importorskip("tifffile")
        n_frames, h, w = 4, 2, 3

        with tempfile.TemporaryDirectory() as tmpdir:
            self._write_chunked_folder(tmpdir, n_frames, h, w)
            tifffile.imwrite(
                os.path.join(tmpdir, "overview.tif"),
                np.full((h, w), 7, dtype=np.uint16),
            )

            with pytest.warns(
                UserWarning,
                match=(
                    r"1 file\(s\) did not match the chunk naming pattern "
                    r"\(e\.g\. overview\.tif\).*chunk detection disabled.*"
                    r"lexicographic order.*pattern="
                ),
            ):
                arr, info = nereids.load_tiff_folder(tmpdir, return_info=True)

            # Legacy concatenation of all files — never a k-fold chunk sum.
            assert np.asarray(arr).shape == (2 * n_frames + 1, h, w)
            assert info["n_chunks"] == 0
            assert info["chunks_summed"] is False
            assert info["n_unrecognized_files"] == 1
            assert info["unrecognized_examples"] == ["overview.tif"]

    def test_ragged_chunks_opt_out_concatenates(self):
        """T55: a ragged chunked folder (chunk 764 has 3 frames, chunk 765
        has 2) is a ValueError on the default summing path — summing ragged
        chunks would corrupt counts — but with sum_chunks=False it honors
        the opt-out contract: it loads as the lexicographic concatenation of
        all files (frame count = the sum of all files), emits a UserWarning
        naming the inconsistency, and return_info sets
        chunk_inconsistent=True instead of raising."""
        tifffile = pytest.importorskip("tifffile")
        h, w = 2, 3

        with tempfile.TemporaryDirectory() as tmpdir:
            for f in range(3):
                tifffile.imwrite(
                    os.path.join(tmpdir, f"run_764_{f:04d}.tif"),
                    np.full((h, w), 100 + f, dtype=np.uint16),
                )
            for f in range(2):
                tifffile.imwrite(
                    os.path.join(tmpdir, f"run_765_{f:04d}.tif"),
                    np.full((h, w), 200 + f, dtype=np.uint16),
                )

            # Default summing path: still a hard ValueError (regression guard).
            with pytest.raises(ValueError):
                nereids.load_tiff_folder(tmpdir)

            # Opt-out: concatenation of all 5 files + inconsistency signal,
            # never a ValueError.
            with pytest.warns(
                UserWarning,
                match=r"DAQ chunks are internally inconsistent.*sum_chunks=False",
            ):
                arr, info = nereids.load_tiff_folder(
                    tmpdir, sum_chunks=False, return_info=True
                )

            assert np.asarray(arr).shape == (5, h, w)
            assert info["chunk_inconsistent"] is True
            assert info["chunks_summed"] is False
            assert info["n_chunks"] == 2
            assert info["chunk_ids"] == [764, 765]


# ===========================================================================
# Trace detectability
# ===========================================================================


# ===========================================================================
# NeXus I/O Tests
# ===========================================================================

try:
    import h5py

    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False


def _create_synthetic_nexus_histogram(path, n_tof=10, height=4, width=4):
    """Create a minimal VENUS-schema NeXus file with histogram data."""
    import h5py

    with h5py.File(path, "w") as f:
        entry = f.create_group("entry")
        hist = entry.create_group("histogram")
        # Shape: (1 rotation, height, width, n_tof) — u64
        counts = np.random.default_rng(42).integers(
            0, 100, size=(1, height, width, n_tof), dtype=np.uint64
        )
        hist.create_dataset("counts", data=counts)
        # TOF edges in nanoseconds (n_tof + 1) — dataset name matches VENUS schema
        tof_ns = np.linspace(1e4, 5e4, n_tof + 1)
        hist.create_dataset("time_of_flight", data=tof_ns)
        # Flight path — attribute name matches VENUS schema expected by Rust reader
        entry.attrs["flight_path_m"] = 25.0


def _create_synthetic_nexus_histogram_multi_angle(
    path, n_rot=3, n_tof=10, height=4, width=4, seed=42
):
    """Create a NeXus histogram file with more than one rotation angle.

    Used to exercise issue #430: the default loader must refuse these
    files, and explicit multi-angle policies (``sum`` / ``select``)
    must produce predictable output.
    """
    import h5py

    with h5py.File(path, "w") as f:
        entry = f.create_group("entry")
        hist = entry.create_group("histogram")
        counts = np.random.default_rng(seed).integers(
            0, 100, size=(n_rot, height, width, n_tof), dtype=np.uint64
        )
        hist.create_dataset("counts", data=counts)
        tof_ns = np.linspace(1e4, 5e4, n_tof + 1)
        hist.create_dataset("time_of_flight", data=tof_ns)
        entry.attrs["flight_path_m"] = 25.0


def _create_synthetic_nexus_events(path, n_events=1000, height=4, width=4):
    """Create a minimal VENUS-schema NeXus file with event data."""
    import h5py

    rng = np.random.default_rng(43)
    with h5py.File(path, "w") as f:
        entry = f.create_group("entry")
        neutrons = entry.create_group("neutrons")
        # Event time offsets in nanoseconds (u64)
        tof_ns = rng.integers(10_000, 50_000, size=n_events, dtype=np.uint64)
        neutrons.create_dataset("event_time_offset", data=tof_ns)
        # Pixel coordinates (f64)
        x = rng.uniform(0, width - 1, size=n_events)
        y = rng.uniform(0, height - 1, size=n_events)
        neutrons.create_dataset("x", data=x)
        neutrons.create_dataset("y", data=y)
        # Flight path — attribute name matches VENUS schema
        entry.attrs["flight_path_m"] = 25.0


@pytest.mark.skipif(not HAS_H5PY, reason="h5py not installed")
class TestNexusIO:
    """Tests for NeXus loading Python bindings."""

    def test_probe_nexus_reads_both_layouts_and_refuses_a_missing_file(self, tmp_path):
        path = str(tmp_path / "hist.h5")
        _create_synthetic_nexus_histogram(path)
        meta = nereids.probe_nexus(path)
        assert isinstance(meta, nereids.NexusMetadata)
        assert meta.has_histogram is True
        assert meta.has_events is False
        assert meta.flight_path_m == pytest.approx(25.0)

        path = str(tmp_path / "events.h5")
        _create_synthetic_nexus_events(path)
        meta = nereids.probe_nexus(path)
        assert meta.has_events is True
        assert meta.n_events == 1000
        assert meta.flight_path_m == pytest.approx(25.0)

        with pytest.raises(IOError):
            nereids.load_nexus_histogram("/nonexistent/file.h5")

        with pytest.raises(IOError):
            nereids.probe_nexus("/nonexistent/file.h5")

    def test_load_nexus_histogram(self, tmp_path):
        path = str(tmp_path / "hist.h5")
        _create_synthetic_nexus_histogram(path, n_tof=10, height=4, width=4)
        data = nereids.load_nexus_histogram(path)
        assert isinstance(data, nereids.NexusData)
        # Shape should be (n_tof, height, width)
        assert data.counts.shape == (10, 4, 4)
        assert data.tof_edges_us.shape == (11,)
        assert data.n_rotation_angles == 1
        # Counts should be non-negative
        assert np.all(data.counts >= 0)
        # Flight path from metadata
        assert data.flight_path_m == pytest.approx(25.0)

    def test_load_nexus_events(self, tmp_path):
        path = str(tmp_path / "events.h5")
        _create_synthetic_nexus_events(path, n_events=5000, height=4, width=4)
        data = nereids.load_nexus_events(
            path,
            n_bins=20,
            tof_min_us=10.0,
            tof_max_us=50.0,
            height=4,
            width=4,
        )
        assert isinstance(data, nereids.NexusData)
        assert data.counts.shape == (20, 4, 4)
        assert data.tof_edges_us.shape == (21,)
        # Event stats should be populated
        assert data.event_total is not None
        assert data.event_total == 5000
        assert data.event_kept is not None
        assert data.event_kept > 0
        assert data.event_kept <= 5000
        assert data.flight_path_m == pytest.approx(25.0)

    def test_load_nexus_histogram_multi_angle_modes(self, tmp_path):
        """Multi-angle files are refused by default; ``sum`` and ``select`` are opt-in."""
        path = str(tmp_path / "multi_angle.h5")
        _create_synthetic_nexus_histogram_multi_angle(path, n_rot=3)
        with pytest.raises(ValueError, match="3 rotation angles"):
            nereids.load_nexus_histogram(path)

        path = str(tmp_path / "multi_angle_sum.h5")
        _create_synthetic_nexus_histogram_multi_angle(
            path, n_rot=3, n_tof=5, height=2, width=2
        )
        data = nereids.load_nexus_histogram(path, multi_angle_mode="sum")
        # Summed into single volume, per-angle info is lost.
        assert data.counts.shape == (5, 2, 2)
        assert data.n_rotation_angles == 3
        # Sum across angles must not exceed 3 × max(single-angle) = 3 × 99.
        assert np.all(data.counts <= 3 * 99)

        path = str(tmp_path / "multi_angle_select.h5")
        _create_synthetic_nexus_histogram_multi_angle(
            path, n_rot=3, n_tof=5, height=2, width=2
        )
        data0 = nereids.load_nexus_histogram(
            path, multi_angle_mode="select", angle_index=0
        )
        data1 = nereids.load_nexus_histogram(
            path, multi_angle_mode="select", angle_index=1
        )
        assert data0.counts.shape == (5, 2, 2)
        assert data1.counts.shape == (5, 2, 2)
        # Different angles yield different counts for random-seeded data.
        assert not np.array_equal(data0.counts, data1.counts)

        # Out-of-range angle index → ValueError
        with pytest.raises(ValueError, match="SelectAngle.*out of range"):
            nereids.load_nexus_histogram(
                path, multi_angle_mode="select", angle_index=99
            )

        # An unknown mode lists the allowed values.
        path = str(tmp_path / "mode_str.h5")
        _create_synthetic_nexus_histogram(path, n_tof=5, height=2, width=2)
        with pytest.raises(ValueError, match="multi_angle_mode.*error.*sum.*select"):
            nereids.load_nexus_histogram(path, multi_angle_mode="average")

    def test_run_health_daslogs(self, tmp_path):
        """T49: run_health reads DASlogs pause/power via last-value-held
        time-weighted integration; absent PVs yield None."""
        import h5py

        path = str(tmp_path / "run.h5")
        with h5py.File(path, "w") as f:
            entry = f.create_group("entry")
            entry.create_dataset("duration", data=100.0)
            das = entry.create_group("DASlogs")
            pause = das.create_group("pause")
            pause.create_dataset("time", data=np.array([0.0, 10.0, 20.0]))
            pause.create_dataset("value", data=np.array([0.0, 1.0, 0.0]))
            power = das.create_group("proton_charge")
            power.create_dataset(
                "time", data=np.array([0.0, 10.0, 20.0, 30.0])
            )
            power.create_dataset(
                "value", data=np.array([10.0, 1.0, 10.0, 10.0])
            )

        health = nereids.run_health(path)
        assert isinstance(health, nereids.RunHealth)
        # Paused (value 1) over [10, 20) of a 100 s run.
        assert health.pause_fraction == pytest.approx(0.1)
        # Power 1 < 0.5 * median(10) over [10, 20) of 100 s.
        assert health.median_power == pytest.approx(10.0)
        assert health.beam_dip_fraction == pytest.approx(0.1)
        assert health.duration_s == pytest.approx(100.0)
        assert health.n_pause_entries == 3
        assert health.n_power_entries == 4

        # Custom PV name that is absent -> None fields, not an error.
        other = nereids.run_health(path, pause_pv="no_such_pv")
        assert other.pause_fraction is None
        assert other.n_pause_entries == 0
        assert other.beam_dip_fraction is not None


# ===========================================================================
# fit_energy_range Python parameter (#514)
# ===========================================================================


# ===========================================================================
# fit_energy_scale recovery (#531 — single-spectrum LM, SAMMY TZERO)
# ===========================================================================


# SAMMY TZERO time-of-flight constant: TOF_FACTOR = sqrt(m_n / (2·eV)) · 1e6.
# Same formula as `EnergyScaleTransmissionModel::new` in
# `crates/nereids-fitting/src/transmission_model.rs`, using the CODATA-2018
# constants of `nereids-core::constants` (NEUTRON_MASS_KG = 1.674927498e-27,
# EV_TO_JOULES = 1.602176634e-19) so this test stays bit-identical to the
# Rust side; hardcoding 72.297 would drift by ~1e-5 relative on the energy
# inversion and silently bias the recovered t0.
_NEUTRON_MASS_KG = 1.674_927_498_04e-27
_EV_TO_JOULES = 1.602_176_634e-19
_TOF_FACTOR = np.sqrt(0.5 * _NEUTRON_MASS_KG / _EV_TO_JOULES) * 1.0e6


# ===========================================================================
# Issue #558 — energy-grid validation at the PyO3 boundary
# ===========================================================================

class TestEnergyGridValidation:
    """Every PyO3 entry that takes ``energies`` must reject malformed grids
    with ``ValueError`` rather than leaking a ``PanicException`` from the
    physics leaves' release-mode asserts (issue #558)."""

    def test_cross_sections_and_forward_model_refuse_invalid_grids(self, u238_data):
        grids = {
            "NaN": np.array([np.nan, 2.0, 3.0]),
            "infinite": np.array([1.0, np.inf, 3.0]),
            "zero": np.array([0.0, 1.0, 2.0]),
            "negative": np.array([-1.0, 1.0, 2.0]),
            "not ascending": np.array([3.0, 1.0, 2.0]),
            "not strictly ascending": np.array([1.0, 1.0, 2.0]),
        }
        for label, bad_energies in grids.items():
            _refused(f"cross_sections: {label}", lambda: nereids.cross_sections(bad_energies, u238_data))
            if label != "not strictly ascending":
                _refused(f"forward_model: {label}", lambda: nereids.forward_model(bad_energies, [(u238_data, 0.001)]))


# ===========================================================================
# Type-stub conformance
# ===========================================================================


class TestStubConformance:
    """Sanity checks that the runtime PyO3 export surface is reflected in
    ``bindings/python/python/nereids/__init__.pyi``.

    """

    def test_runtime_exports_present_in_stub(self):
        """Every public (non-underscore) attribute on the compiled
        ``nereids`` module must be either defined in ``__init__.pyi`` OR
        documented as an intentional omission below.

        This catches the inverse of the python-api.md drift check: a
        PyO3 export that was never added to the stub at all.  Failure
        """
        import ast
        from pathlib import Path

        # The stub sits inside the package directory, in an editable install and in a wheel.
        nereids_dir = Path(nereids.__file__).resolve().parent
        stub_path = nereids_dir / "__init__.pyi"
        assert stub_path.exists(), f"missing type stub: {stub_path}"

        tree = ast.parse(stub_path.read_text(encoding="utf-8"))
        stub_names: set[str] = set()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if not node.name.startswith("_"):
                    stub_names.add(node.name)

        # Dunders, pyo3's ``annotations`` import and submodules are not exports. No ``Py*``
        # filter: a public name starting with ``Py`` is real surface and is checked too.
        import types

        runtime_names = {
            name
            for name in dir(nereids)
            if not name.startswith("_")
            and not isinstance(getattr(nereids, name), types.ModuleType)
        }

        # Names outside the typed surface. Each entry is a gap in the drift check.
        intentional_omissions: set[str] = {"NO_TIME_BACKGROUND"}

        missing = runtime_names - stub_names - intentional_omissions
        assert not missing, (
            f"runtime symbols missing from __init__.pyi: {sorted(missing)!r}. "
            "Either add a `def`/`class` to the stub OR justify the omission "
            "in `intentional_omissions`."
        )

    def test_runtime_function_parameter_names_match_stub(self):
        """Every top-level callable exported by the compiled ``nereids``
        module must have parameter NAMES that match the stub signature
        in ``__init__.pyi``.

        This is the sibling drift gate to
        ``test_runtime_exports_present_in_stub``: that test ensures the
        *name* of every export is present; this one ensures the
        *parameter names* of every function-shaped export are present.

        Class methods are out of scope (PyO3 ``#[getter]`` /
        ``#[pymethods]`` introspection is noisier and rarely drifts the
        same way).  This guards against the M5/P2-1 failure mode where
        a kwarg like ``resolution=`` was added to the PyO3 export but
        not to the stub, so static type checkers rejected valid
        runtime calls.
        """
        import ast
        import inspect
        from pathlib import Path

        nereids_dir = Path(nereids.__file__).resolve().parent
        stub_path = nereids_dir / "__init__.pyi"
        tree = ast.parse(stub_path.read_text(encoding="utf-8"))

        # Function name -> its parameter names in stub order, keyword-only ones last;
        # ``*args`` and ``**kwargs`` are left out since no export uses them.
        stub_params: dict[str, list[str]] = {}
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            if node.name.startswith("_"):
                continue
            names: list[str] = []
            args = node.args
            for arg in args.posonlyargs:
                names.append(arg.arg)
            for arg in args.args:
                names.append(arg.arg)
            for arg in args.kwonlyargs:
                names.append(arg.arg)
            stub_params[node.name] = names

        mismatches: list[str] = []
        for name, expected in stub_params.items():
            rt_obj = getattr(nereids, name, None)
            if rt_obj is None or not callable(rt_obj):
                # Stub declares a function but runtime export is
                # missing or non-callable: that is a different drift
                # class, covered by the test above.
                continue
            try:
                sig = inspect.signature(rt_obj)
            except (TypeError, ValueError):
                # PyO3 builtins can refuse signature introspection on
                # rare overload shapes.  Skip, do not fail — the
                # name-presence gate above still applies.
                continue
            # Drop *args / **kwargs entries on the runtime side too;
            # we compare the named-parameter spine only.
            actual = [
                p.name
                for p in sig.parameters.values()
                if p.kind
                not in (
                    inspect.Parameter.VAR_POSITIONAL,
                    inspect.Parameter.VAR_KEYWORD,
                )
            ]
            if actual != expected:
                mismatches.append(
                    f"  {name}:\n"
                    f"    stub:    {expected!r}\n"
                    f"    runtime: {actual!r}"
                )

        assert not mismatches, (
            "parameter-name drift between PyO3 runtime exports and "
            "__init__.pyi:\n" + "\n".join(mismatches)
        )


# ===========================================================================
# Ikeda-Carpenter causal response
# ===========================================================================


class TestIkedaCarpenterCausalResponse:

    def test_detector_bin_probabilities_preserve_probability_and_clock(self):
        flight_path_m = 25.0
        energy_ev = 4.0
        arrival_us = nereids.energy_to_tof(energy_ev, flight_path_m)
        ic = nereids.IkedaCarpenter(
            flight_path_m=flight_path_m,
            e_min_ev=1.0,
            e_max_ev=10.0,
            alpha=nereids.EnergyLaw.const(2.0),
            beta=0.5,
            r=nereids.EnergyLaw.const(0.3),
        )

        probabilities = np.asarray(
            ic.detector_bin_probabilities(
                energy_ev,
                [arrival_us - 1.0, arrival_us, arrival_us + 1.0, arrival_us + 80.0],
                0.0,
            )
        )

        assert probabilities.shape == (3,)
        assert probabilities[0] == 0.0
        assert np.all(probabilities[1:] > 0.0)
        assert 0.999 < probabilities.sum() <= 1.0

    def test_partial_window_reports_known_missing_mass(self):
        # A partial window whose true mass is the Gamma(3, alpha) CDF at the cut;
        # a binding that renormalized the window would report 1.0.
        flight_path_m = 25.0
        energy_ev = 4.0
        alpha = 2.0
        arrival_us = nereids.energy_to_tof(energy_ev, flight_path_m)
        ic = nereids.IkedaCarpenter(
            flight_path_m=flight_path_m,
            e_min_ev=1.0,
            e_max_ev=10.0,
            alpha=nereids.EnergyLaw.const(alpha),
            beta=0.5,
            r=nereids.EnergyLaw.const(0.0),
        )

        probabilities = np.asarray(
            ic.detector_bin_probabilities(
                energy_ev, [arrival_us, arrival_us + 1.0], 0.0
            )
        )

        x = alpha * 1.0
        gamma3_at_cut = 1.0 - math.exp(-x) * (1.0 + x + 0.5 * x * x)
        assert probabilities.shape == (1,)
        assert probabilities[0] == pytest.approx(gamma3_at_cut, abs=1e-9)
        assert probabilities[0] < 1.0

    def test_energy_dependent_beta_law_scales_storage_tail(self):
        # With alpha and beta both proportional to sqrt(E) the pulse only rescales time:
        # P(delay <= 2 us at 1 eV) = P(delay <= 1 us at 4 eV), which needs beta_law.
        flight_path_m = 25.0
        ic = nereids.IkedaCarpenter(
            flight_path_m=flight_path_m,
            e_min_ev=0.5,
            e_max_ev=10.0,
            alpha=nereids.EnergyLaw.sqrt_e(2.0, 0.0),
            beta=999.0,  # overridden by beta_law
            r=nereids.EnergyLaw.const(0.4),
            beta_law=nereids.EnergyLaw.sqrt_e(0.5, 0.0),
        )

        def mass_within(energy_ev, delay_us):
            arrival = nereids.energy_to_tof(energy_ev, flight_path_m)
            (p,) = ic.detector_bin_probabilities(
                energy_ev, [arrival, arrival + delay_us], 0.0
            )
            return p

        slow = mass_within(1.0, 2.0)
        fast = mass_within(4.0, 1.0)
        assert 0.0 < slow < 1.0
        assert slow == pytest.approx(fast, abs=1e-9)


# ===========================================================================
# Bounded multiplicative baseline (#635)
# ===========================================================================


# Truth baseline shared by the closed loops below: a few % off unity,
# curved, strictly positive on the test grids, inside the DEFAULT bounds.
_BL_TRUE = (1.02, -0.03, 0.01)


def _create_synthetic_nxevent_bank(
    path, pulse_times_s, events_per_pulse_us, tof_units="microsecond",
    etz_units="second",
):
    """Create a facility-schema NXevent_data bank (issue #637).

    Mirrors the SNS layout: ``/entry/<bank>/{event_time_offset,
    event_index, event_time_zero}`` where ``event_index`` is the
    cumulative first-event index per pulse and ``event_time_zero`` is
    seconds since run start.  Also writes a matching ``pause`` DASlogs
    transition log and ``/entry/duration`` so the full
    read_run_log -> intervals_where -> load_nexus_bank_spectrum chain
    can be exercised on one file.
    """
    import h5py

    with h5py.File(path, "w") as f:
        entry = f.create_group("entry")
        entry.create_dataset(
            "duration", data=np.array([len(pulse_times_s)], dtype=np.float32)
        )
        bank = entry.create_group("monitor1")
        index, tofs = [], []
        for evs in events_per_pulse_us:
            index.append(len(tofs))
            tofs.extend(evs)
        etz = bank.create_dataset(
            "event_time_zero", data=np.asarray(pulse_times_s, dtype=np.float64)
        )
        # ASCII attrs of fixed length, as in SNS/ADARA facility files
        if etz_units is not None:
            etz.attrs["units"] = np.bytes_(etz_units)
        etz.attrs["offset"] = np.bytes_("2026-06-22T19:01:07.183368667-04:00")
        bank.create_dataset("event_index", data=np.asarray(index, dtype=np.uint64))
        # f32 like real SNS files
        eto = bank.create_dataset(
            "event_time_offset", data=np.asarray(tofs, dtype=np.float32)
        )
        if tof_units is not None:
            eto.attrs["units"] = np.bytes_(tof_units)
        # pause transition log: paused (value 1) during the middle third
        n = len(pulse_times_s)
        logs = entry.create_group("DASlogs")
        pause = logs.create_group("pause")
        t = pause.create_dataset(
            "time", data=np.array([0.0, n / 3.0, 2.0 * n / 3.0])
        )
        t.attrs["start"] = np.bytes_("2026-06-22T19:01:07.183368667-04:00")
        # uint16, like the real SNS pause PV
        pause.create_dataset("value", data=np.array([0, 1, 0], dtype=np.uint16))


@pytest.mark.skipif(not HAS_H5PY, reason="h5py not installed")
class TestRunLogAndBankSpectrum:
    """Beam-state filtering: DASlogs intervals + NXevent_data banks (#637)."""

    def test_read_run_log_and_step_semantics(self, tmp_path):
        path = str(tmp_path / "bank.h5")
        _create_synthetic_nxevent_bank(path, [0.0, 1.0, 2.0], [[100.0]] * 3)
        log = nereids.read_run_log(path, "pause")
        assert isinstance(log, nereids.RunLog)
        assert log.times.shape == (3,)
        assert log.n_dropped_corrupt == 0
        assert "Some(" not in repr(log)
        assert log.duration_s == pytest.approx(3.0)
        assert log.offset_iso.startswith("2026-06-22")
        # Step semantics: pause==0 on [0, 1) and [2, 3) (last value
        # persists to duration) — the middle third is paused.
        live = nereids.intervals_where(
            log.times, log.values, log.duration_s, max_value=0.5
        )
        assert len(live) == 2
        assert live[0] == (0.0, pytest.approx(1.0))
        assert live[1][0] == pytest.approx(2.0)
        assert live[1][1] >= 3.0  # final segment padded past f32 duration
        with pytest.raises((IOError, ValueError)):
            nereids.read_run_log(path, "no_such_pv")

    def test_corrupt_reconnect_record_dropped(self, tmp_path):
        # Mirror of VENUS run 19383 BL10:SE:ND1:CH1:PV — a reconnect
        # appends (time=0.0, value=denormal garbage) mid-log.
        import h5py

        path = str(tmp_path / "reconnect.h5")
        with h5py.File(path, "w") as f:
            entry = f.create_group("entry")
            entry.create_dataset("duration", data=np.array([2000.0], dtype=np.float32))
            g = entry.create_group("DASlogs/ch1")
            g.create_dataset(
                "time", data=np.array([0.0, 2.0, 1194.96, 1226.96, 0.0, 1228.99])
            )
            g.create_dataset(
                "value", data=np.array([6.9e-310, 27.7, 27.75, 27.79, 6.9e-310, 27.78])
            )
        log = nereids.read_run_log(path, "ch1")
        assert log.n_dropped_corrupt == 2
        assert log.times.shape == (4,)
        assert not np.any(log.values < 1.0)
        # Only the garbage record covered [0, 2), so the interval starts at the first
        # clean entry and ends at the f32-ULP-padded run end.
        iv = nereids.intervals_where(log.times, log.values, log.duration_s, min_value=27.0)
        assert len(iv) == 1
        assert iv[0][0] == pytest.approx(2.0)
        assert iv[0][1] >= 2000.0

    def test_intervals_where_entry_mean_trap(self):
        # The motivating case: entry-mean of the log reads 3/7 = 0.43
        # "paused" while the time-weighted pause fraction is ~0.90.
        times = [0.0, 1000.0, 20000.0, 21500.0, 42589.0, 44100.0, 44338.0]
        values = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
        live = nereids.intervals_where(times, values, 44339.0, max_value=0.5)
        live_s = sum(b - a for a, b in live)
        assert np.mean(values) == pytest.approx(3.0 / 7.0)
        assert live_s / 44339.0 < 0.11
        with pytest.raises(ValueError):
            nereids.intervals_where(times, values, 44339.0, min_value=2.0, max_value=1.0)

    def test_intervals_intersect(self):
        keep = nereids.intervals_intersect(
            [(0.0, 10.0), (20.0, 30.0)], [(5.0, 25.0)]
        )
        assert keep == [(5.0, 10.0), (20.0, 25.0)]
        assert nereids.intervals_intersect([(0.0, 5.0)], [(5.0, 9.0)]) == []
        # Unsorted input is normalised, not silently corrupted.
        assert nereids.intervals_intersect(
            [(20.0, 30.0), (0.0, 10.0)], [(5.0, 25.0)]
        ) == [(5.0, 10.0), (20.0, 25.0)]
        with pytest.raises(ValueError):
            nereids.intervals_intersect([(5.0, 5.0)], [(0.0, 1.0)])

    def test_load_bank_spectrum_unfiltered_and_filtered(self, tmp_path):
        path = str(tmp_path / "bank.h5")
        # 6 pulses at t = 0..5 s; pulse p carries p events at TOF 500 µs.
        _create_synthetic_nxevent_bank(
            path, [float(t) for t in range(6)], [[500.0] * p for p in range(6)]
        )
        s = nereids.load_nexus_bank_spectrum(
            path, "monitor1", n_bins=2, tof_min_us=0.0, tof_max_us=1000.0
        )
        assert isinstance(s, nereids.BankSpectrum)
        assert s.pulses_total == 6 and s.pulses_kept == 6
        assert s.events_total == 15 and s.events_kept == 15
        assert list(s.counts) == [0, 15]
        assert s.tof_edges_us.shape == (3,)
        assert s.pulse_time_offset_iso.startswith("2026-06-22")
        # Filter to the live intervals of the pause log:
        # [0, 2) and [4, 6) keep pulses 0, 1, 4, 5 -> 0+1+4+5 = 10 events.
        log = nereids.read_run_log(path, "pause")
        live = nereids.intervals_where(
            log.times, log.values, log.duration_s, max_value=0.5
        )
        sf = nereids.load_nexus_bank_spectrum(
            path,
            "monitor1",
            n_bins=2,
            tof_min_us=0.0,
            tof_max_us=1000.0,
            keep_intervals=live,
        )
        assert sf.pulses_kept == 4
        assert sf.events_kept == 10
        assert list(sf.counts) == [0, 10]

    def test_empty_bank_grace(self, tmp_path):
        # The VENUS reality: pulses recorded, zero events (frame-mode tpx1).
        path = str(tmp_path / "empty.h5")
        _create_synthetic_nxevent_bank(path, [0.0, 1.0, 2.0], [[], [], []])
        s = nereids.load_nexus_bank_spectrum(
            path, "monitor1", n_bins=4, tof_min_us=0.0, tof_max_us=1000.0,
            keep_intervals=[(0.5, 2.5)],
        )
        assert s.pulses_total == 3 and s.pulses_kept == 2
        assert s.events_total == 0 and s.events_kept == 0
        assert list(s.counts) == [0, 0, 0, 0]

    def test_bank_spectrum_refuses_missing_units_and_bad_intervals(self, tmp_path):
        # event_time_offset without units
        path = str(tmp_path / "nounits.h5")
        _create_synthetic_nxevent_bank(path, [0.0], [[250.0]], tof_units=None)
        with pytest.raises(ValueError, match="units"):
            nereids.load_nexus_bank_spectrum(
                path, "monitor1", n_bins=2, tof_min_us=0.0, tof_max_us=1000.0
            )
        # event_time_zero without units (same #554 policy, separate check)
        path2 = str(tmp_path / "nounits_etz.h5")
        _create_synthetic_nxevent_bank(path2, [0.0], [[250.0]], etz_units=None)
        with pytest.raises(ValueError, match="event_time_zero"):
            nereids.load_nexus_bank_spectrum(
                path2, "monitor1", n_bins=2, tof_min_us=0.0, tof_max_us=1000.0
            )

        path = str(tmp_path / "bank.h5")
        _create_synthetic_nxevent_bank(path, [0.0], [[250.0]])
        for bad in [(5.0, 5.0), (5.0, 1.0), (float("nan"), 1.0)]:
            with pytest.raises(ValueError):
                nereids.load_nexus_bank_spectrum(
                    path, "monitor1", n_bins=2, tof_min_us=0.0,
                    tof_max_us=1000.0, keep_intervals=[bad],
                )


class TestResolutionWidthConvention:
    """The width convention at the Python surface.

    ``delta_t_us`` / ``delta_l_m`` are W-parameters (the width in
    ``exp(-x^2/W^2)``), not standard deviations. The docstrings said 1-sigma
    for a long time, which invited a kernel sqrt(2) too narrow; a too-narrow
    resolution is absorbed into a fitted temperature that is too high. These
    tests pin the convention at the boundary where a user supplies the number.
    """

    # Grid half-span in units of the nominal width; beyond 6 the remaining
    # Gaussian mass is below 1e-16, so 12 is generous.
    SPAN_IN_WIDTHS = 12
    # Grid points per nominal width: at 50 the discretization errors, which scale as
    # (step/W)^2, are ~1e-4 of sigma, two orders below the tolerances asserted here.
    SAMPLES_PER_WIDTH = 50

    @classmethod
    def _measured_sigma_ev(cls, flight_path_m, delta_t_us, delta_l_m, center_ev, nominal_width_ev):
        """Read the kernel's standard deviation off the broadened impulse.

        ``nominal_width_ev`` only sizes the grid; the measurement never uses
        it, so the result cannot agree with the library by construction.
        """
        n = 2 * cls.SPAN_IN_WIDTHS * cls.SAMPLES_PER_WIDTH + 1
        half_span_ev = cls.SPAN_IN_WIDTHS * nominal_width_ev
        energies = np.linspace(center_ev - half_span_ev, center_ev + half_span_ev, n)
        step = float(energies[1] - energies[0])
        impulse = np.zeros(n)
        impulse[(n - 1) // 2] = 1.0 / step

        kernel = nereids.resolution_broaden(
            energies, impulse, flight_path_m, delta_t_us, delta_l_m
        )
        mass = float(kernel.sum() * step)
        assert abs(mass - 1.0) < 1e-3, f"kernel not normalised on this span: {mass}"
        mean = float((kernel * energies).sum() * step / mass)
        var = float((kernel * (energies - mean) ** 2).sum() * step / mass)
        return math.sqrt(var)

    def test_width_from_sigma_and_fwhm_give_the_requested_widths(self):
        """A measured 1-sigma, converted, gives a kernel with that sigma; SAMMY's Deltag is a FWHM."""
        flight_path_m = 25.0
        sigma_t_us = 1.0
        w_t_us = nereids.width_from_sigma(sigma_t_us)
        assert w_t_us == pytest.approx(sigma_t_us * math.sqrt(2.0), rel=1e-15)

        center = 10.0
        # sigma_E = 2 * sigma_t * E^(3/2) / (TOF_FACTOR * L), ordinary propagation
        # through E = (1/2) m (L/t)^2.
        tof_factor = 72.2982543982928
        expected = 2.0 * sigma_t_us * center**1.5 / (tof_factor * flight_path_m)

        measured = self._measured_sigma_ev(flight_path_m, w_t_us, 0.0, center, expected)
        assert measured == pytest.approx(expected, rel=3e-3), (
            f"converted width gives sigma {measured!r}, asked for {expected!r}"
        )

        delta_g = 0.022  # tr007's BROADENING card timing value
        assert nereids.width_from_fwhm(delta_g) == pytest.approx(
            delta_g / (2.0 * math.sqrt(math.log(2.0))), rel=1e-15
        )

    def test_passing_sigma_unconverted_is_narrower_by_root_two(self):
        """The error the old docstring invited, measured rather than asserted."""
        flight_path_m = 25.0
        sigma_t_us = 1.0
        center = 10.0
        tof_factor = 72.2982543982928
        # Both grids are sized by one nominal width, so the ratio is a property of the
        # kernels, not of the sampling.
        nominal = 2.0 * sigma_t_us * center**1.5 / (tof_factor * flight_path_m)

        converted = self._measured_sigma_ev(
            flight_path_m, nereids.width_from_sigma(sigma_t_us), 0.0, center, nominal
        )
        unconverted = self._measured_sigma_ev(
            flight_path_m, sigma_t_us, 0.0, center, nominal
        )
        assert converted / unconverted == pytest.approx(math.sqrt(2.0), rel=5e-3), (
            "unconverted 1-sigma input is not exactly sqrt(2) too narrow: "
            f"{converted!r} vs {unconverted!r}"
        )


class TestTimepix1Runs:
    """Raw Timepix-1 runs and their live fractions."""

    def test_a_run_loads_and_gives_first_hit_live_fractions(self, tmp_path):
        frames = [[[2, 0], [1, 4]], [[3, 1], [0, 2]], [[5, 0], [2, 1]]]
        _write_tpx1_run(tmp_path, frames, triggers=20)
        counts, edges, shutters = nereids.load_fits_run(str(tmp_path))
        assert counts.shape == (3, 2, 2)
        assert np.array_equal(counts, np.asarray(frames, dtype=float))
        np.testing.assert_allclose(edges, [1.0, 2.0, 3.0, 4.0])
        assert [s[2] for s in shutters] == [20.0]

        live = nereids.live_fractions(counts, list(edges), shutters)
        np.testing.assert_allclose(live[:, 0, 0], [1.0, 1 - 2 / 20, 1 - 5 / 20])
        region = nereids.region_live(counts, live, [(0, 0), (1, 1)])
        expected = (3 + 2) / (3 / live[1, 0, 0] + 2 / live[1, 1, 1])
        assert region[1] == pytest.approx(expected)
        zero_counts = np.array([[[4.0, 8.0]], [[0.0, 0.0]]])
        reduced_live = np.array([[[1.0, 1.0]], [[0.8, 0.6]]])
        region = nereids.region_live(zero_counts, reduced_live, [(0, 0), (0, 1)])
        assert region[1] == pytest.approx(0.7)
        with pytest.raises(ValueError, match="twice"):
            nereids.region_live(counts, live, [(0, 0), (0, 0)])

        _, _, paused = nereids.load_fits_run(str(tmp_path), beam_pulses=8.0)
        assert [s[2] for s in paused] == [8.0]
        with pytest.raises(ValueError):
            nereids.live_fractions(counts, list(edges), paused)

        import h5py
        log = tmp_path / "sample.nxs.h5"
        _write_exposure_log(log, [17] * 6 + [2] * 15 + [0] * 6, start=0.1,
                            counter=([0.1, 0.4], [1, 3]))
        with pytest.warns(UserWarning) as warnings_seen:
            _, _, exposed = nereids.load_fits_run(str(tmp_path), nexus=log)
        assert exposed == [(shutters[0][0], shutters[0][1], 15.0)]
        message = str(warnings_seen[0].message)
        assert message == (
            f"{log}, frames {tmp_path}: 1 entry of the charge window carries no camera trigger, "
            "and the logs do not say which. Up to 17 exposed pulses may be missing from the charge "
            "log: 0 pulse slots inside the window have no entry. The camera's triggers per acquisition are not "
            "logged, so these are worst-case bounds: one acquisition may hold up to 17 triggers, "
            "and at most one may run past the last entry. Counter steps above one: 0.400 s: +2. "
            "The fit uses 15 beam pulses and the window charge; beam pulses lie in [0, 20]; "
            "the charge lies in [0, 2.13334] of the window charge."
        )
        with pytest.raises(ValueError, match="only one of beam_pulses and nexus"):
            nereids.load_fits_run(str(tmp_path), beam_pulses=8, nexus=log)
        with h5py.File(log, "a") as handle:
            del handle["entry/DASlogs/BL10:Det:PIXELMAN:ACQ:ACTIVE"]
        with pytest.raises(ValueError, match=r"exposure cannot be placed.*ACQ:ACTIVE"):
            nereids.load_fits_run(str(tmp_path), nexus=log)

    def test_a_folder_of_chunks_with_the_same_files_loads_the_first(self, tmp_path):
        frames = [[[2, 0], [1, 4]], [[3, 1], [0, 2]], [[5, 0], [2, 1]]]
        _write_tpx1_run(tmp_path, frames, triggers=20)
        assert nereids.fits_run_chunks(str(tmp_path)) == ["114"]
        for file in list(tmp_path.glob("run_0_114_*")):
            copy = tmp_path / file.name.replace("_114_", "_115_")
            copy.write_bytes(file.read_bytes())
        assert nereids.fits_run_chunks(str(tmp_path)) == ["114", "115"]
        with pytest.warns(UserWarning, match=r"loaded chunk 114; chunks \[\"115\"\]"):
            counts, _, _ = nereids.load_fits_run(str(tmp_path))
        assert np.array_equal(counts, np.asarray(frames, dtype=float))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            nereids.load_fits_run(str(tmp_path), chunk="115")
            with pytest.raises(ValueError, match="beam pulses exceed"):
                nereids.load_fits_run(str(tmp_path), beam_pulses=21.0)

        first = (tmp_path / "run_0_114_00000.fits").read_bytes()
        (tmp_path / "run_0_115_00001.fits").write_bytes(first)
        with pytest.raises(ValueError, match="115 differs from 114"):
            nereids.load_fits_run(str(tmp_path))
