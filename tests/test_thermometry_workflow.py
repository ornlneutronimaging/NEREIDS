"""Tests of the thermometry workflow's checks; no fit is run."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

import nereids
from nereids import thermometry
from nereids.thermometry import FoilCalibration, Pooled


def _pair(bins=400, first_us=120.0, width_us=1.0, **changes):
    fields = {
        "time_edges_us": first_us + width_us * np.arange(bins + 1),
        "open_counts": np.full(bins, 1000.0),
        "sample_counts": np.full(bins, 900.0),
        "charge_ratio": 1.0,
        "pixels": 100.0,
    }
    fields.update(changes)
    return Pooled(**fields)


def _calibration(**changes):
    fields = {
        "converged": True,
        "unconverged": None,
        "usable": True,
        "values": {name: 1.0 + step for step, name in enumerate(("normalization", *thermometry._INSTRUMENT))},
        "sd": {name: 0.1 for name in ("density[Ta-181]", "normalization", *thermometry._INSTRUMENT)},
        "on_bound": (),
        "densities": (7.0e-4,),
        "density_pulls": (0.0,),
        "pulled": (),
        "temperature_k": 300.0,
        "deviance": 400.0,
        "overdispersion": (1.0, 1.0),
        "bins": 400,
        "region": None,
        "defaults": {
            "library": "jendl5",
            "isotopes": ("Ta-181",),
            "density_sd": 0.05,
            "upper_energy_ev": 200.0,
            "flight_path_start_m": 25.0,
        },
        "isotopes": ("resonances",),
        "stated_densities": (7.0e-4,),
        "lattice": "spectrum",
    }
    fields.update(changes)
    return FoilCalibration(**fields)


def _fake_fit(converged=True, variances=(1e-12, 4.0, 1e-8), on_bound=(False, False, False)):
    return SimpleNamespace(
        converged=converged,
        unconverged=None if converged else "the step limit",
        covariance=None if variances is None else np.diag(variances),
        on_bound=list(on_bound),
        normalization=0.98,
        deviance=390.0,
        regions=[
            SimpleNamespace(
                densities=[7.1e-4],
                temperature_k=640.0,
                overdispersion=[1.0, 1.1],
                predicted_open=[1000.5] * 392,
                predicted_sample=[900.5] * 392,
            )
        ],
    )


@pytest.fixture
def fitted(monkeypatch):
    """Replace the package behind the workflow so that `fit_counts` returns a prepared fit."""
    state = {"fit": _fake_fit(), "calls": []}
    value = SimpleNamespace(
        known=lambda v: ("known", v), fitted=lambda v: ("fitted", v), measured=lambda v, sd: ("measured", v, sd)
    )

    def record(kind):
        def build(*args, **kwargs):
            state["calls"].append((kind, args, kwargs))
            return (kind, args, kwargs)

        return build

    def fit_counts(measurement, calibration):
        state["calls"].append(("fit_counts", (measurement, calibration), {}))
        return state["fits"].pop(0) if state.get("fits") else state["fit"]

    fake = SimpleNamespace(
        Value=value,
        Material=record("Material"),
        Region=record("Region"),
        Measurement=record("Measurement"),
        Pulse=record("Pulse"),
        Calibration=record("Calibration"),
        fit_counts=fit_counts,
        energy_to_tof=nereids.energy_to_tof,
    )
    monkeypatch.setattr(thermometry, "nereids", fake)
    return state


class TestWindow:
    def test_the_window_starts_at_the_first_bin_wholly_below_the_upper_energy(self):
        cut = nereids.energy_to_tof(200.0, 25.0)
        pair = _pair()
        window = thermometry._window(pair, 200.0, 25.0)
        assert pair.time_edges_us[window.start] >= cut > pair.time_edges_us[window.start - 1]
        assert window.stop == 400
        # A bin that starts at the cut is kept.
        exact = thermometry._window(_pair(time_edges_us=cut + np.arange(-5.0, 396.0)), 200.0, 25.0)
        assert exact.start == 5

    def test_edges_that_are_not_finite_and_increasing_are_refused(self):
        for position, wrong in ((3, np.nan), (3, 1e9), (399, 0.0)):
            edges = _pair().time_edges_us.copy()
            edges[position] = wrong
            with pytest.raises(ValueError, match="finite and increasing"):
                thermometry._window(_pair(time_edges_us=edges), 200.0, 25.0)

    def test_an_array_with_another_number_of_bins_is_refused(self):
        for name in ("open_counts", "sample_counts", "open_live", "sample_live"):
            with pytest.raises(ValueError, match=name):
                thermometry._window(_pair(**{name: np.ones(401)}), 200.0, 25.0)

    def test_a_window_with_too_few_bins_is_refused(self):
        with pytest.raises(ValueError, match="a fit needs 100"):
            thermometry._window(_pair(bins=100), 200.0, 25.0)
        with pytest.raises(ValueError, match="0 time bins"):
            thermometry._window(_pair(first_us=10.0, bins=50), 200.0, 25.0)


class TestFoil:
    def test_what_is_not_an_element_with_a_density_and_a_spectrum_is_refused(self):
        with pytest.raises(ValueError, match="not an element symbol"):
            thermometry._foil("Xx", 0.1, "jendl5")
        for thickness in (0.0, -0.1, math.nan, math.inf):
            with pytest.raises(ValueError, match="thickness"):
                thermometry._foil("Ta", thickness, "jendl5")
        with pytest.raises(ValueError, match="no tabulated density"):
            thermometry._foil("At", 0.1, "jendl5")
        with pytest.raises(ValueError, match="no phonon spectrum"):
            thermometry._foil("Fe", 0.1, "jendl5")


class TestChargeLog:
    @pytest.mark.parametrize(
        ("values", "dropped", "message"),
        [
            ([2.0, -1.0], 0, "negative or not finite"),
            ([2.0, math.nan], 0, "negative or not finite"),
            ([2.0, 3.0], 4, "lost 4 corrupt"),
            ([], 0, "no proton charge"),
            ([0.0, 0.0], 0, "no proton charge"),
        ],
    )
    def test_a_charge_log_that_cannot_give_the_exposure_is_refused(self, monkeypatch, values, dropped, message):
        log = SimpleNamespace(values=np.array(values, dtype=float), n_dropped_corrupt=dropped)
        monkeypatch.setattr(nereids, "read_run_log", lambda path, pv: log)
        monkeypatch.setattr(nereids, "load_fits_run", lambda *args, **kwargs: pytest.fail("the frames were read"))
        with pytest.raises(ValueError, match=message):
            thermometry._load(("frames", "run.nxs.h5"))

    def test_the_beam_pulses_are_the_entries_with_charge(self, monkeypatch):
        log = SimpleNamespace(values=np.array([2.0, 0.0, 3.0]), n_dropped_corrupt=0)
        seen = {}

        def load(folder, beam_pulses):
            seen["pulses"] = beam_pulses
            return np.zeros((2, 1, 1)), [0.0, 1.0, 2.0], "shutters"

        monkeypatch.setattr(nereids, "read_run_log", lambda path, pv: log)
        monkeypatch.setattr(nereids, "load_fits_run", load)
        monkeypatch.setattr(nereids, "fits_run_chunks", lambda folder: ["118", "119"])
        loaded = thermometry._load(("frames", "run.nxs.h5"))
        assert loaded[3] == 5.0
        assert loaded[4] == "118"
        assert seen["pulses"] == 2.0


class TestPooling:
    def _pair(self):
        rng = np.random.default_rng(11)
        shape = (6, 5, 7)
        bad = np.zeros(shape[1:], dtype=bool)
        bad[2, 3] = True
        edges = 100.0 + 10.0 * np.arange(shape[0] + 1)
        shutter = [(float(edges[0]), float(edges[-1]), 500.0)]
        return thermometry._Pair(
            sample_counts=rng.poisson(20.0, shape).astype(float),
            open_counts=rng.poisson(40.0, shape).astype(float),
            time_edges_us=edges,
            sample_shutters=shutter,
            open_shutters=shutter,
            charge_ratio=0.9,
            bad=bad,
            chunks=("118", "7"),
        )

    def test_the_pooled_counts_and_live_fractions_are_those_of_the_region_s_pixels(self):
        pair = self._pair()
        mask = np.zeros((5, 7), dtype=bool)
        mask[1:4, 2:6] = True
        mask[1, 2] = False
        pooled = thermometry._pooled(pair, mask)
        kept = mask & ~pair.bad
        assert pooled.pixels == kept.sum() == 10
        assert pooled.charge_ratio == 0.9
        assert pooled.chunks == ("118", "7")
        assert np.array_equal(pooled.sample_counts, pair.sample_counts[:, kept].sum(axis=1))
        assert np.array_equal(pooled.open_counts, pair.open_counts[:, kept].sum(axis=1))
        cells = [(int(r), int(c)) for r, c in zip(*np.nonzero(kept))]
        edges = [float(v) for v in pair.time_edges_us]
        for counts, shutters, live in (
            (pair.sample_counts, pair.sample_shutters, pooled.sample_live),
            (pair.open_counts, pair.open_shutters, pooled.open_live),
        ):
            whole = nereids.region_live(counts, nereids.live_fractions(counts, edges, shutters), cells)
            assert live == pytest.approx(np.asarray(whole), rel=1e-12)
            # Nothing was counted before the first bin of the shutter.
            assert live[0] == 1.0 and np.all((live[1:] > 0) & (live[1:] < 1))

    def test_a_region_of_another_shape_or_without_pixels_is_refused(self):
        pair = self._pair()
        with pytest.raises(ValueError, match="region is"):
            thermometry._pooled(pair, np.ones((5, 6), dtype=bool))
        with pytest.raises(ValueError, match="no pixel is left"):
            thermometry._pooled(pair, pair.bad)

    def test_pooling_leaves_the_loaded_counts_as_they_were(self):
        pair = self._pair()
        before = pair.sample_counts.copy(), pair.open_counts.copy()
        corners = np.zeros((5, 7), dtype=bool)
        corners[0, 0] = corners[4, 6] = True
        assert thermometry._pooled(pair, corners).pixels == 2
        assert np.array_equal(pair.sample_counts, before[0])
        assert np.array_equal(pair.open_counts, before[1])

    def test_runs_that_do_not_share_bins_and_pixels_are_refused(self, monkeypatch):
        edges = np.array([0.0, 1.0, 2.0])
        runs = {
            "sample": (np.zeros((2, 3, 3)), edges, "shutters", 5.0, "1"),
            "other edges": (np.zeros((2, 3, 3)), np.array([0.0, 1.0, 2.5]), "shutters", 4.0, "1"),
            "other pixels": (np.zeros((2, 3, 4)), edges, "shutters", 4.0, "1"),
        }
        monkeypatch.setattr(thermometry, "_load", lambda run: runs[run[0]])
        for other in ("other edges", "other pixels"):
            with pytest.raises(ValueError, match="do not share time bins and pixels"):
                thermometry._load_pair(("sample", "log"), (other, "log"))


class TestCalibration:
    def _fit(self, t0_us, flight_path_m, on_bound=(False,) * 8):
        return SimpleNamespace(
            converged=True,
            unconverged=None,
            covariance=np.diag([1e-12, 1e-8, 1e-4, 1e-6, 4e-4, 1e-6, 1e-4, 9e-4]),
            on_bound=list(on_bound),
            normalization=0.97,
            t0_us=t0_us,
            flight_path_m=flight_path_m,
            alpha=[0.7, 0.0],
            beta=[0.05, 0.0],
            r=0.2,
            fwhm_squared_us2=0.3,
            deviance=390.0,
            regions=[
                SimpleNamespace(
                    densities=[7.1e-4],
                    overdispersion=[1.0, 1.1],
                    predicted_open=[1000.5] * 392,
                    predicted_sample=[900.5] * 392,
                )
            ],
        )

    @pytest.fixture
    def foil(self, monkeypatch):
        parts = {
            "isotopes": ("resonances",),
            "stated": (7.0e-4,),
            "names": ("Ta-181",),
            "left_out": ("Ta-180",),
            "debye_k": 224.2,
            "lattice": "spectrum",
        }
        monkeypatch.setattr(thermometry, "_foil", lambda material, thickness_mm, library: parts)

    def test_the_lines_are_placed_with_the_pulse_held_before_everything_is_fitted(self, fitted, foil):
        fitted["fits"] = [self._fit(1.02, 24.93), self._fit(0.99, 24.98)]
        result = thermometry.calibrate_pooled(_pair(), "Ta", 0.127, 300.0)
        fits = [call for call in fitted["calls"] if call[0] == "fit_counts"]
        assert len(fits) == 2
        assert fits[0][1][0] is fits[1][1][0]
        first, second = (call[2] for call in fitted["calls"] if call[0] == "Calibration")
        assert (first["t0_us"], first["flight_path_m"]) == (("fitted", 0.0), ("fitted", 25.0))
        assert (second["t0_us"], second["flight_path_m"]) == (("fitted", 1.02), ("fitted", 24.93))
        held, freed = (call[2] for call in fitted["calls"] if call[0] == "Pulse")
        names = ("alpha0", "beta0", "r", "fwhm_squared_us2")
        assert [held[name] for name in names] == [("known", start) for start in thermometry.PULSE_START]
        assert [freed[name] for name in names] == [("fitted", start) for start in thermometry.PULSE_START]
        material = next(call[2] for call in fitted["calls"] if call[0] == "Material")
        assert material["temperature_k"] == ("known", 300.0)
        assert material["isotopes"] == [("resonances", ("measured", 7.0e-4, thermometry.DENSITY_SD * 7.0e-4))]
        assert result.usable and result.on_bound == ()
        assert result.values == {
            "normalization": 0.97,
            "t0_us": 0.99,
            "flight_path_m": 24.98,
            "alpha0": 0.7,
            "beta0": 0.05,
            "r": 0.2,
            "fwhm_squared_us2": 0.3,
        }
        assert result.sd == pytest.approx(
            {
                "density[Ta-181]": 1e-6,
                "normalization": 1e-4,
                "t0_us": 1e-2,
                "flight_path_m": 1e-3,
                "alpha0": 2e-2,
                "beta0": 1e-3,
                "r": 1e-2,
                "fwhm_squared_us2": 3e-2,
            }
        )
        assert result.defaults["aligned_start"] == {"t0_us": 1.02, "flight_path_m": 24.93, "converged": True}
        assert result.defaults["isotopes_left_out"] == ("Ta-180",)
        assert result.bins == len(result.predicted_open) == len(result.predicted_sample) == 392
        assert result.chunks is None

    def test_the_raw_call_passes_the_flight_path_and_keeps_the_chunks(self, fitted, foil, monkeypatch):
        pair = _pair(first_us=60.0, chunks=("118", "7"))
        monkeypatch.setattr(thermometry, "pool", lambda sample, open_beam, region: (pair, None))
        fitted["fits"] = [self._fit(0.5, 12.4), self._fit(0.4, 12.5)]
        result = thermometry.calibrate(("frames", "log"), ("frames", "log"), "Ta", 0.127, 300.0, flight_path_m=12.5)
        first = next(call[2] for call in fitted["calls"] if call[0] == "Calibration")
        assert first["flight_path_m"] == ("fitted", 12.5)
        assert result.defaults["flight_path_start_m"] == 12.5
        assert result.chunks == ("118", "7")
        # The window is placed with the same flight path: 200 eV at 12.5 m is 63.9 us.
        assert result.bins == 396

    def test_a_calibration_with_a_quantity_on_a_bound_is_not_usable(self, fitted, foil):
        on_bound = [False] * 8
        on_bound[6] = True
        fitted["fits"] = [self._fit(1.02, 24.93), self._fit(0.99, 24.98, on_bound)]
        result = thermometry.calibrate_pooled(_pair(), "Ta", 0.127, 300.0)
        assert result.converged and not result.usable
        assert result.on_bound == ("r",)


class TestReading:
    def test_a_calibration_that_is_not_usable_is_refused_before_the_runs_are_read(self, monkeypatch):
        monkeypatch.setattr(thermometry, "pool", lambda *args: pytest.fail("the runs were read"))
        cases = {
            "it did not converge \\(the step limit\\)": {"converged": False, "unconverged": "the step limit"},
            "on a bound: r": {"on_bound": ("r",)},
            "no sd: beta0": {"sd": {"beta0": None, "r": 0.1}},
        }
        for message, changes in cases.items():
            broken = _calibration(usable=False, **changes)
            with pytest.raises(ValueError, match=message):
                thermometry.read_temperature(broken, ("frames", "log"), ("frames", "log"))
            with pytest.raises(ValueError, match=message):
                thermometry.read_pooled(broken, _pair())

    def test_the_reading_names_the_fit_s_quantities_in_its_order(self, fitted):
        reading = thermometry.read_pooled(_calibration(), _pair())
        assert reading.converged and reading.on_bound == ()
        assert reading.temperature_k == 640.0
        assert reading.sigma_k == 2.0
        assert reading.normalization == 0.98
        assert reading.density_pulls == pytest.approx((0.1e-4 / (0.05 * 7.0e-4),))
        materials = [call for call in fitted["calls"] if call[0] == "Material"]
        assert materials[0][2]["temperature_k"] == ("fitted", 300.0)
        assert materials[0][2]["isotopes"] == [("resonances", ("measured", 7.0e-4, 0.05 * 7.0e-4))]
        calibrations = [call for call in fitted["calls"] if call[0] == "Calibration"]
        assert calibrations[0][2]["t0_us"] == ("known", 2.0)
        assert calibrations[0][2]["flight_path_m"] == ("known", 3.0)
        pulses = [call for call in fitted["calls"] if call[0] == "Pulse"]
        assert [pulses[0][2][name] for name in ("alpha0", "beta0", "r", "fwhm_squared_us2")] == [
            ("known", 4.0),
            ("known", 5.0),
            ("known", 6.0),
            ("known", 7.0),
        ]

    def test_a_reading_from_runs_names_its_region_s_shift_from_the_calibration_s(self, fitted, monkeypatch):
        there = np.zeros((9, 9), dtype=bool)
        there[2:5, 1:4] = True
        here = np.zeros((9, 9), dtype=bool)
        here[2:5, 3:8] = True
        pair = _pair(chunks=("118", "7"))
        monkeypatch.setattr(
            thermometry, "pool", lambda sample, open_beam, region: (pair, SimpleNamespace(pixels=here))
        )
        calibration = _calibration(region=SimpleNamespace(pixels=there))
        reading = thermometry.read_temperature(calibration, ("frames", "log"), ("frames", "log"))
        assert reading.region_shift == (0.0, 3.0)
        assert reading.chunks == ("118", "7")
        assert len(reading.predicted_sample) == reading.bins
        # A calibration from pooled counts has no region to measure from.
        assert thermometry.read_temperature(_calibration(), ("frames", "log"), ("frames", "log")).region_shift is None

    def test_a_converged_fit_without_an_sd_for_the_temperature_is_refused(self, fitted):
        for fit in (
            _fake_fit(variances=None),
            _fake_fit(variances=(1e-12, math.nan, 1e-8)),
            _fake_fit(variances=(1e-12, 0.0, 1e-8)),
            _fake_fit(on_bound=(False, True, False)),
        ):
            fitted["fit"] = fit
            with pytest.raises(ValueError, match="no standard deviation"):
                thermometry.read_pooled(_calibration(), _pair())

    def test_a_fit_that_did_not_converge_is_returned_as_such(self, fitted):
        fitted["fit"] = _fake_fit(converged=False, variances=None)
        reading = thermometry.read_pooled(_calibration(), _pair())
        assert not reading.converged
        assert reading.unconverged == "the step limit"
        assert math.isnan(reading.sigma_k)

    def test_a_fit_with_another_number_of_quantities_is_an_error(self, fitted):
        fitted["fit"] = _fake_fit(variances=(1.0, 1.0), on_bound=(False, False))
        with pytest.raises(RuntimeError, match="2 fitted quantities and the workflow names 3"):
            thermometry.read_pooled(_calibration(), _pair())
        fitted["fit"] = _fake_fit(variances=(1.0, 1.0))
        with pytest.raises(RuntimeError, match="covariance"):
            thermometry.read_pooled(_calibration(), _pair())

    def test_a_density_far_from_its_stated_value_warns(self, fitted):
        fitted["fit"].regions[0].densities = [7.0e-4 * (1 + 4 * 0.05)]
        with pytest.warns(UserWarning, match=r"Ta-181 is \+4.00 prior sd"):
            reading = thermometry.read_pooled(_calibration(), _pair())
        assert reading.pulled == ("Ta-181",)
