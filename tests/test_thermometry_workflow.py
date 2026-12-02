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
        "values": {name: 1.0 for name in ("normalization", *thermometry._INSTRUMENT)},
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
        regions=[SimpleNamespace(densities=[7.1e-4], temperature_k=640.0, overdispersion=[1.0, 1.1])],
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
        return state["fit"]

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
        assert thermometry._load(("frames", "run.nxs.h5"))[3] == 5.0
        assert seen["pulses"] == 2.0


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
        assert calibrations[0][2]["t0_us"] == ("known", 1.0)
        assert calibrations[0][2]["flight_path_m"] == ("known", 1.0)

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
