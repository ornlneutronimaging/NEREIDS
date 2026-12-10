"""Tests of the thermometry workflow's checks, and parity cases of the core against the Python reference."""

import dataclasses
import math
import re
import shutil
import warnings
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from _fixtures import _refused, _write_tpx1_run

import nereids
from nereids import thermometry
from nereids._region import _bits
from nereids.thermometry import FoilCalibration, FoilRegion, Pooled, Reading
from oracle_thermometry import calibration as calibration_oracle
from oracle_thermometry import pooling as oracle
from oracle_thermometry import reading as reading_oracle
from oracle_thermometry import runs as runs_oracle
from oracle_thermometry import workflow as workflow_oracle


def _core_pooled(pair, mask):
    """The core's pooling of a loaded pair's region, bad pixels left out."""
    return Pooled(
        **thermometry._native._pooled(
            # The core reads float64 counts in place, which needs them at aligned addresses.
            np.require(pair.sample_counts, requirements="A"),
            np.require(pair.open_counts, requirements="A"),
            [float(v) for v in pair.time_edges_us],
            pair.sample_shutters,
            pair.open_shutters,
            pair.charge_ratio,
            _bits(pair.bad),
            _bits(mask),
            pair.chunks,
        )
    )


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
            "read_upper_energy_ev": 200.0,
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
        nuclear_covariance=None,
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

    def load_resonance_covariance(data, window_ev, library):
        state["calls"].append(("load_resonance_covariance", (data, window_ev), {"library": library}))
        return state.get("covariance")

    def grid_energy_span(time_edges_us, calibration):
        state["calls"].append(("grid_energy_span", (time_edges_us, calibration), {}))
        return state.get("span", (5.0, 50.0))

    def fit_counts(measurement, calibration):
        state["calls"].append(("fit_counts", (measurement, calibration), {}))
        if state.get("respond"):
            return state["respond"](measurement, calibration)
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
        tof_to_energy=nereids.tof_to_energy,
        load_resonance_covariance=load_resonance_covariance,
        grid_energy_span=grid_energy_span,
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

    def test_a_window_that_the_edges_or_arrays_cannot_give_is_refused(self):
        cases = []
        for position, wrong in ((3, np.nan), (3, 1e9), (399, 0.0)):
            edges = _pair().time_edges_us.copy()
            edges[position] = wrong
            cases.append((f"edge {position} at {wrong}", _pair(time_edges_us=edges), "finite and increasing"))
        for name in ("open_counts", "sample_counts", "open_live", "sample_live"):
            cases.append((f"401 {name}", _pair(**{name: np.ones(401)}), name))
        cases.append(("100 bins", _pair(bins=100), "a fit needs 100"))
        cases.append(("no bin below 200 eV", _pair(first_us=10.0, bins=50), "0 time bins"))
        for label, pair, message in cases:
            _refused(label, lambda: thermometry._window(pair, 200.0, 25.0), match=message)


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


class TestPooling:
    def _pair(self):
        rng = np.random.default_rng(11)
        shape = (6, 5, 7)
        bad = np.zeros(shape[1:], dtype=bool)
        bad[2, 3] = True
        edges = 100.0 + 10.0 * np.arange(shape[0] + 1)
        shutter = [(float(edges[0]), float(edges[-1]), 5000.0)]
        return oracle._Pair(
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
        pooled = _core_pooled(pair, mask)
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
            each = nereids.live_fractions(counts, edges, shutters)
            whole = np.asarray(nereids.region_live(counts, each, cells))
            # A pixel recording C of T triggers while L of them are live receives T λ arrivals, q = C/(T L) = 1 − e^(−λ).
            pixel_counts = counts[:, kept]
            arrivals = -np.log1p(-pixel_counts / (5000.0 * np.asarray(each)[:, kept]))
            assert live == pytest.approx(pixel_counts.sum(axis=1) / (5000.0 * arrivals.sum(axis=1)), rel=1e-12)
            # Nothing was counted before the first bin of the shutter.
            assert whole[0] == 1.0 and np.all((live > 0) & (live < 1))
        # Pooling leaves the loaded counts as they were.
        pair = self._pair()
        before = pair.sample_counts.copy(), pair.open_counts.copy()
        corners = np.zeros((5, 7), dtype=bool)
        corners[0, 0] = corners[4, 6] = True
        assert _core_pooled(pair, corners).pixels == 2
        assert np.array_equal(pair.sample_counts, before[0])
        assert np.array_equal(pair.open_counts, before[1])

    def _first_hit_pair(self, arrivals_per_trigger, triggers=500.0, shape=(6, 3, 4)):
        # Each pixel records only its first arrival of a trigger, the same mean arrivals in every bin.
        bins = np.arange(shape[0])
        recorded = triggers * np.exp(-arrivals_per_trigger * bins) * -np.expm1(-arrivals_per_trigger)
        counts = np.broadcast_to(recorded[:, None, None], shape).copy()
        edges = 100.0 + 10.0 * np.arange(shape[0] + 1)
        shutter = [(float(edges[0]), float(edges[-1]), triggers)]
        return oracle._Pair(
            sample_counts=counts,
            open_counts=counts.copy(),
            time_edges_us=edges,
            sample_shutters=shutter,
            open_shutters=shutter,
            charge_ratio=1.0,
            bad=np.zeros(shape[1:], dtype=bool),
            chunks=("1", "2"),
        )

    def test_the_pooled_live_fraction_carries_the_first_hit_count_law(self):
        pair = self._first_hit_pair(0.02)
        pooled = _core_pooled(pair, np.ones((3, 4), dtype=bool))
        arrivals = pooled.pixels * 500.0 * 0.02
        assert pooled.open_counts == pytest.approx(arrivals * pooled.open_live, rel=1e-12)
        assert pooled.sample_counts == pytest.approx(arrivals * pooled.sample_live, rel=1e-12)

        # Pixels of different rates pool their own first-hit losses.
        pair = self._first_hit_pair(0.01, shape=(6, 1, 2))
        busy = self._first_hit_pair(0.04, shape=(6, 1, 2))
        pair.sample_counts[:, 0, 1] = busy.sample_counts[:, 0, 1]
        pair.open_counts[:, 0, 1] = busy.open_counts[:, 0, 1]
        pooled = _core_pooled(pair, np.ones((1, 2), dtype=bool))
        # Each pixel receives 500 λ arrivals in every bin, live or not.
        assert pooled.open_counts == pytest.approx(500.0 * (0.01 + 0.04) * pooled.open_live, rel=1e-12)

        # Pixels whose live fractions and rates both differ pool to counts over arrivals.
        rates = np.array([[0.002, 0.007, 0.012], [0.02, 0.03, 0.045]])
        pair = self._first_hit_pair(0.0, shape=(8, 2, 3))
        for counts, scale in ((pair.sample_counts, 0.6), (pair.open_counts, 1.0)):
            for (row, col), rate in np.ndenumerate(rates):
                counts[:, row, col] = self._first_hit_pair(scale * rate, shape=(8, 1, 1)).open_counts[:, 0, 0]
        pooled = _core_pooled(pair, np.ones((2, 3), dtype=bool))
        for counts, live, scale in (
            (pooled.sample_counts, pooled.sample_live, 0.6),
            (pooled.open_counts, pooled.open_live, 1.0),
        ):
            assert live == pytest.approx(counts / (500.0 * scale * rates.sum()), rel=1e-12)

        # A bin straddling the shutter's close takes its triggers.
        pair = self._first_hit_pair(0.02)
        # The last bin, 150–160 µs, opens inside the shutter and its centre lies at the close.
        shutter = [(100.0, 155.0, 500.0)]
        pair = dataclasses.replace(pair, sample_shutters=shutter, open_shutters=shutter)
        pooled = _core_pooled(pair, np.ones((3, 4), dtype=bool))
        assert pooled.open_counts == pytest.approx(pooled.pixels * 500.0 * 0.02 * pooled.open_live, rel=1e-12)

    def test_a_region_that_cannot_be_pooled_is_refused(self):
        pair = self._first_hit_pair(2.0 * thermometry.MAX_ARRIVALS_PER_TRIGGER)
        _refused("busy region", lambda: _core_pooled(pair, np.ones((3, 4), dtype=bool)), match="first-hit")

        pair = self._first_hit_pair(0.001, shape=(6, 4, 5))
        hot = self._first_hit_pair(2.0, shape=(6, 4, 5))
        for counts, busy in ((pair.sample_counts, hot.sample_counts), (pair.open_counts, hot.open_counts)):
            counts[:, 0, 0] = busy[:, 0, 0]
        # The region's mean hit fraction in the first bin reads about 0.045 arrivals per trigger, inside the limit.
        mean_q = pair.sample_counts[0].mean() / 500.0
        assert -math.log1p(-mean_q) < thermometry.MAX_ARRIVALS_PER_TRIGGER
        _refused(
            "one busy pixel",
            lambda: _core_pooled(pair, np.ones((4, 5), dtype=bool)),
            match=r"pixel 0 of the region holds 2 mean arrivals per trigger in bin \d.*first-hit",
        )

        pair = self._pair()
        _refused("another shape", lambda: _core_pooled(pair, np.ones((5, 6), dtype=bool)), match="region is")
        _refused("no pixel", lambda: _core_pooled(pair, pair.bad), match="no pixel is left")

    def test_the_core_pools_as_the_reference_does(self):
        def outcome(pool, pair, mask):
            try:
                return pool(pair, mask)
            except ValueError as refusal:
                text = str(refusal)
                if pool is oracle._pooled:
                    # The reference names the kind of each refusal of the live fractions; the core gives its text alone.
                    text = re.sub(r"^(Invalid parameter|Shape mismatch): ", "", text)
                return "ValueError", text
            except Exception as refusal:
                return type(refusal).__name__, ""

        def bits(values):
            return np.asarray(values, dtype=np.float64).tobytes()

        def refused(label, pair, mask, tied=False):
            ours, theirs = outcome(_core_pooled, pair, mask), outcome(oracle._pooled, pair, mask)
            assert isinstance(ours, tuple) and isinstance(theirs, tuple), f"{label}: not refused by both"
            if tied:
                # Equal arrivals in every bin: the last digit of each decides the bin named.
                ours, theirs = (tuple(re.sub(r"in bin \d+", "in bin", part) for part in each) for each in (ours, theirs))
            assert ours == theirs, label

        def same(label, pair, mask):
            ours, theirs = outcome(_core_pooled, pair, mask), outcome(oracle._pooled, pair, mask)
            assert not isinstance(ours, tuple) and not isinstance(theirs, tuple), f"{label}: refused, {ours}, {theirs}"
            for name in ("time_edges_us", "open_counts", "sample_counts", "charge_ratio", "pixels"):
                assert np.shape(getattr(ours, name)) == np.shape(getattr(theirs, name)), f"{label}: {name}"
                assert bits(getattr(ours, name)) == bits(getattr(theirs, name)), f"{label}: {name}"
            assert ours.chunks == theirs.chunks, label
            steps = 0
            for name in ("open_live", "sample_live"):
                mine, reference = (np.asarray(getattr(each, name), dtype=np.float64) for each in (ours, theirs))
                assert mine.shape == reference.shape, f"{label}: {name}"
                for values in (mine, reference):
                    assert np.all(np.isfinite(values) & (values > 0) & (values <= 1)), f"{label}: {name} outside (0, 1]"
                # Positive doubles in order are their bit patterns in order, so this counts doubles between the two.
                steps = max(steps, int(np.abs(mine.view(np.int64) - reference.view(np.int64)).max()))
            # numpy and the core may take log1p from different libraries.
            assert steps <= 4, f"{label}: live fractions {steps} doubles apart"
            return steps

        pair = self._pair()
        mask = np.zeros((5, 7), dtype=bool)
        mask[1:4, 2:6] = True
        mask[1, 2] = False
        corners = np.zeros((5, 7), dtype=bool)
        corners[0, 0] = corners[4, 6] = True
        same("a box with a hole and a bad pixel", pair, mask)
        same("two corners", pair, corners)
        same("a mask of numbers", pair, mask.astype(float))
        same("a mask whose true bytes are 255", pair, (mask * np.uint8(255)).view(bool))
        same("every pixel", self._first_hit_pair(0.02), np.ones((3, 4), dtype=bool))

        rng = np.random.default_rng(5)
        shape = (9, 14, 13)
        edges = 100.0 + 10.0 * np.arange(shape[0] + 1)
        # Two shutters with a gap, the second with other triggers; the fourth bin ends as the second opens.
        shutters = [(100.0, 138.0, 4000.0), (140.0, 185.0, 2500.5)]
        fractions = oracle._Pair(
            sample_counts=3.0 * rng.random(shape),
            open_counts=5.0 * rng.random(shape),
            time_edges_us=edges,
            sample_shutters=shutters,
            open_shutters=shutters[:1] + [(140.0, 190.0, 3000.0)],
            charge_ratio=1.25,
            bad=rng.random(shape[1:]) < 0.05,
            chunks=("3", "11"),
        )
        ragged = rng.random(shape[1:]) < 0.9
        assert (ragged & ~fractions.bad).sum() > 128
        same("counts that are not whole, more pixels than one run of a pairwise sum", fractions, ragged)
        whole = dataclasses.replace(fractions, sample_counts=rng.poisson(30.0, shape).astype(float))
        same("whole and fractional counts", whole, ragged)

        busy = self._first_hit_pair(0.02)
        busy.sample_counts[3, 1, 2] *= 4.0
        refused("one pixel busy in one bin", busy, np.ones((3, 4), dtype=bool))
        refused("a busy region", self._first_hit_pair(0.1), np.ones((3, 4), dtype=bool), tied=True)
        # Two shutters of one bin each give one pixel the same arrivals twice: the first bin is named.
        twice = oracle._Pair(
            sample_counts=np.full((2, 1, 1), 10.0),
            open_counts=np.full((2, 1, 1), 10.0),
            time_edges_us=np.array([100.0, 110.0, 120.0]),
            sample_shutters=[(100.0, 110.0, 100.0), (110.0, 120.0, 100.0)],
            open_shutters=[(100.0, 110.0, 100.0), (110.0, 120.0, 100.0)],
            charge_ratio=1.0,
            bad=np.zeros((1, 1), dtype=bool),
            chunks=("1", "2"),
        )
        refused("equal arrivals in two bins", twice, np.ones((1, 1), dtype=bool))
        with pytest.raises(ValueError, match="pixel 0 of the region holds 0.105 mean arrivals per trigger in bin 0, "):
            _core_pooled(twice, np.ones((1, 1), dtype=bool))
        refused("another shape", pair, np.ones((5, 6), dtype=bool))
        refused("no mask", pair, None)
        refused("counts that are not float64", dataclasses.replace(pair, sample_counts=pair.sample_counts.astype(np.float32)), mask)
        refused("a mask of one dimension", pair, np.ones(5, dtype=bool))
        refused("no pixel", pair, pair.bad)
        full = self._pair()
        full.open_counts[:, 1, 3] = 2000.0
        refused("counts that reach the triggers", full, mask)
        full.open_counts[2, 1, 3] = -1.0
        refused("a negative count", full, mask)
        for label, shutter in (
            ("a bin outside the shutter", [(100.0, 140.0, 5000.0)]),
            ("shutters that overlap", [(100.0, 140.0, 5000.0), (130.0, 160.0, 5000.0)]),
            ("a shutter without triggers", [(100.0, 160.0, 0.0)]),
        ):
            refused(label, dataclasses.replace(pair, sample_shutters=shutter), mask)
        refused("too few edges", dataclasses.replace(pair, time_edges_us=pair.time_edges_us[:-1]), mask)

class TestCalibration:
    FOIL = {
        "material": "Ta",
        "z": 73,
        "isotopes": ("resonances",),
        "stated": (7.0e-4,),
        "names": ("Ta-181",),
        "left_out": ("Ta-180",),
        "debye_k": 224.2,
        "lattice": "spectrum",
    }

    @staticmethod
    def _fields(**changes):
        """A calibration's fields as the core returns them: all but the isotopes, the lattice and the region."""
        calibration = _calibration(temperature_k=301.79, chunks=("118", "7"), temperature_sd_k=2.0)
        left = ("isotopes", "lattice", "region")
        fields = {f.name: getattr(calibration, f.name) for f in dataclasses.fields(calibration) if f.name not in left}
        fields.update(changes)
        return fields

    def test_a_calibration_gives_the_core_the_foil_and_the_rules_and_warns_of_a_pulled_density(self, monkeypatch):
        given = []

        def calibrate_pooled(*args):
            given.append(args)
            nearby = self._fields(values={**_calibration().values, "flight_path_m": 3.0004})
            reference = TestReading._fields(density_pulls=(-3.5,), pulled=("Ta-181",))
            return self._fields(density_pulls=(4.0,), pulled=("Ta-181",), nearby=nearby, reference=reference)

        loaded = []
        monkeypatch.setattr(thermometry, "_foil", lambda *args: loaded.append(args) or self.FOIL)
        monkeypatch.setattr(thermometry._native, "_calibrate_pooled", calibrate_pooled)
        pair, region = _pair(), SimpleNamespace(pixels=np.ones((2, 2), dtype=bool))
        with pytest.warns(UserWarning) as warned:
            result = thermometry.calibrate_pooled(pair, "Ta", 0.127, 301.79, temperature_sd_k=2.0, region=region)
        assert [str(warning.message) for warning in warned] == [
            "calibration: the fitted density of Ta-181 is +4.00 prior sd from its stated value",
            "reference reading: the fitted density of Ta-181 is -3.50 prior sd from its stated value",
        ]
        assert warned[0].filename == __file__
        assert loaded == [("Ta", 0.127, "jendl5")]
        rules = (
            thermometry.FLIGHT_PATH_M,
            thermometry.UPPER_ENERGY_EV,
            thermometry.READ_UPPER_ENERGY_EV,
            thermometry.DENSITY_SD,
            "zero_gap",
            2.0,
            None,
        )
        assert given == [(pair, self.FOIL, "jendl5", 301.79, *rules)]
        # The foil's isotopes and lattice and the region are kept with the calibration and its nearby trial.
        for calibration in (result, result.nearby):
            assert isinstance(calibration, FoilCalibration)
            assert (calibration.isotopes, calibration.lattice) == (("resonances",), "spectrum")
            assert calibration.region is region and calibration.chunks == ("118", "7")
            assert calibration.temperature_k == 301.79 and calibration.temperature_sd_k == 2.0
        assert result.nearby.values["flight_path_m"] == 3.0004 and result.nearby.nearby is None
        assert isinstance(result.reference, Reading) and result.reference.density_pulls == (-3.5,)
        assert result.pulled == ("Ta-181",) and result.density_pulls == (4.0,)

        # The raw call gives the core the runs, the region, the flight path, the rule, the sd, the library and the
        # thermocouples, and keeps the isotopes, the lattice and the region the core returns.
        mask = np.zeros((2, 2), dtype=bool)
        found = {"pixels": mask, "foil": mask, "depth": np.zeros((2, 2), dtype=np.int64), "margin": 3, "cuts": (0.2, 0.4)}
        found.update(levels=(0.1, 0.5, 0.9), plateau=(0.3, 0.98), tolerance=0.01)
        raw = []
        monkeypatch.setattr(
            thermometry._native, "_calibrate", lambda *args: raw.append(args) or (self._fields(), ["resonances"], "spectrum", found)
        )
        runs = (("frames", "log"), ("open frames", "open log"))
        rules = {"flight_path_m": 12.5, "flight_path_rule": "fitted", "temperature_sd_k": 0.0}
        result = thermometry.calibrate(*runs, "Ta", 0.127, 300.0, region=mask, **rules)
        assert raw[-1][:5] == (*runs, "Ta", 0.127, 300.0) and raw[-1][5].dtype == np.uint8
        assert raw[-1][6:] == (12.5, "fitted", 0.0, "jendl5", list(thermometry.FOIL_THERMOCOUPLES))
        assert isinstance(result.region, FoilRegion) and result.region.margin == 3 and result.reference is None
        assert (result.isotopes, result.lattice) == (("resonances",), "spectrum")
        thermometry.calibrate(*runs, "Ta", 0.127, 300.0)
        assert raw[-1][5:9] == (None, thermometry.FLIGHT_PATH_M, "zero_gap", None)
        assert len(thermometry.FOIL_THERMOCOUPLES) == 4 and thermometry.FLIGHT_PATH_M == 25.0
        # Each public constant of the reference is a name of the module, with the reference's value and type.
        constants = {
            name: value
            for reference in (oracle, reading_oracle, calibration_oracle, runs_oracle)
            for name, value in vars(reference).items()
            if name.isupper() and not name.startswith("_")
        }
        for name, value in constants.items():
            ours = getattr(thermometry, name)
            assert (type(ours), ours) == (type(value), value), name
        assert len(constants) == 31 and thermometry.THERMAL_EXPANSION == {"Ta": (300.0, 6.60e-6, 5.2e-10)}
        assert thermometry.foil_region is nereids._region.foil_region

        # A search may be started at a flight path given.
        monkeypatch.setattr(thermometry._native, "_calibrate_pooled", lambda *args: given.append(args) or self._fields())
        thermometry._calibrate_pooled(
            pair,
            "Ta",
            0.127,
            300.0,
            flight_path_m=25.0,
            upper_energy_ev=200.0,
            read_upper_energy_ev=44.0,
            density_sd=0.05,
            flight_path_rule="zero_gap",
            temperature_sd_k=0.0,
            region=None,
            search_start_m=25.03,
        )
        assert given[-1][3:] == (300.0, 25.0, 200.0, 44.0, 0.05, "zero_gap", 0.0, 25.03)

    def test_rules_no_calibration_can_follow_are_refused_before_the_foil_is_loaded(self, monkeypatch):
        monkeypatch.setattr(thermometry, "_foil", lambda *args: pytest.fail("the foil was loaded"))
        with pytest.raises(ValueError, match="temperature's sd must be finite and 0 or more, got -1.0"):
            thermometry.calibrate_pooled(_pair(), "Ta", 0.127, 301.79, temperature_sd_k=-1.0)
        with pytest.raises(ValueError, match=r"flight_path_rule must be one of \('zero_gap', 'fitted'\), got 'guessed'"):
            thermometry.calibrate_pooled(_pair(), "Ta", 0.127, 301.79, flight_path_rule="guessed")
        with pytest.raises(ValueError, match="fitted rule holds the reference temperature exact"):
            thermometry.calibrate_pooled(_pair(), "Ta", 0.127, 301.79, flight_path_rule="fitted", temperature_sd_k=2.0)
        for energy in (math.nan, 0.0, 250.0):
            for rule in thermometry.FLIGHT_PATH_RULES:
                with pytest.raises(ValueError, match="reading energy must be above 0 and at most the fitted 200 eV"):
                    thermometry.calibrate_pooled(
                        _pair(), "Ta", 0.127, 301.79, read_upper_energy_ev=energy, flight_path_rule=rule
                    )
        rules = {
            "flight_path_m": 25.0,
            "upper_energy_ev": 200.0,
            "read_upper_energy_ev": 44.0,
            "density_sd": 0.05,
            "flight_path_rule": "zero_gap",
            "temperature_sd_k": 0.0,
            "region": None,
        }
        with pytest.raises(ValueError, match="the search's start must be finite and above 0 m, got inf"):
            thermometry._calibrate_pooled(_pair(), "Ta", 0.127, 301.79, **rules, search_start_m=math.inf)


class SearchNotClosed(Exception):
    """The zero-gap search ended without a trial within its tolerance."""


class TestZeroGap:
    """The flight path at which the reference foil, read with T free, reads its own temperature."""

    START = 24.98
    SD = 2.8

    def _search(self, gap, start=START):
        calls = []

        def gap_of(length):
            calls.append(length)
            result = gap(length)
            return result if isinstance(result, str) else (result, self.SD)

        trials, chosen, reason, line = thermometry._zero_gap(gap_of, start)
        assert [trial[0] for trial in trials] == calls
        reach = thermometry.LENGTH_REACH * start
        assert all(abs(length - start) <= reach * (1 + 1e-12) for length in calls)
        assert len(calls) <= thermometry.MAX_TRIALS
        if chosen is None:
            assert line is None
        for k, length in enumerate(calls):
            pair = self._bracket(trials[:k], start)
            if pair is not None:
                (low, low_gap, _), (high, high_gap, _) = pair
                anchor = low if abs(low_gap) <= abs(high_gap) else high
                assert low < length < high, f"trial {k} at {length} leaves the bracket {low}..{high}"
                assert abs(length - anchor) <= thermometry.GAP_LINE_HALF_WIDTH_M * (1 + 1e-9)
        self.line = line
        return calls, trials, chosen, reason

    @staticmethod
    def _bracket(trials, start):
        """The read neighbours whose gaps change sign, nearest the start, or None."""
        ordered = sorted((t for t in trials if math.isfinite(t[1])), key=lambda t: t[0])
        pairs = [(a, b) for a, b in zip(ordered, ordered[1:]) if a[1] * b[1] <= 0]
        return min(pairs, key=lambda p: abs(p[0][0] + p[1][0] - 2 * start), default=None)

    def _found(self, trials, chosen, reason):
        assert reason is None and chosen is not None
        length, gap, sd = trials[chosen]
        assert sd == self.SD
        if abs(gap) > thermometry.GAP_TOLERANCE * sd:
            # Only a trial at the line's root, with the line's scatter from enough trials, is kept on noise.
            line = self.line
            assert line is not None and line["trials"] >= thermometry.GAP_NOISE_TRIALS
            assert abs(gap) <= thermometry.GAP_NOISE_FACTOR * line["noise_k"]
            assert line["curvature_f"] <= thermometry.GAP_CURVATURE_F[int(line["trials"]) - 4]
            resolution = thermometry.LENGTH_RESOLUTION * self.START
            assert abs(length - line["root_m"]) <= max(resolution, line["root_sd_m"]) * (1 + 1e-9)
        return length

    def _closed(self, trials, chosen, reason):
        if chosen is None and reason is not None:
            raise SearchNotClosed(reason)
        return self._found(trials, chosen, reason)

    def _each(self, cases):
        """Run each case with the class's reading sd; a failure names the case."""
        for case in cases:
            label = getattr(case, "__name__", None) or f"{case.func.__name__}{case.args}"
            self.SD, self.line = TestZeroGap.SD, None
            try:
                case()
            except AssertionError as error:
                raise AssertionError(f"{label}: {error}") from error

    def test_a_smooth_gap_with_a_root_in_reach_is_closed(self):
        self._each([
            self._a_gap_linear_in_the_flight_path_is_brought_within_its_tolerance,
            self._a_gap_that_flattens_is_bracketed_and_closed,
            self._a_gap_that_falls_with_the_flight_path_is_found_below_the_start,
            self._a_start_within_the_tolerance_is_kept_after_one_probe_gives_the_slope,
            self._a_steep_convex_gap_is_closed_within_a_millimetre,
            self._a_trial_within_its_own_tolerance_is_kept_though_another_gap_is_smaller,
            self._a_smooth_curved_gap_is_not_closed_on_its_curvature,
            partial(self._a_gap_curved_on_a_few_millimetres_is_closed_within_tolerance, 0.006, 25.012, 25.0),
            partial(self._a_gap_curved_on_a_few_millimetres_is_closed_within_tolerance, 0.004, 25.00351, self.START),
            partial(self._a_gap_curved_on_a_few_millimetres_is_closed_within_tolerance, 0.004, 25.00351, 25.0),
            partial(
                self._a_curved_gap_inside_a_bracket_is_closed_on_the_bracket_s_secant,
                lambda length: 8.2 * math.expm1((length - 25.067) / 0.010),
            ),
            partial(
                self._a_curved_gap_inside_a_bracket_is_closed_on_the_bracket_s_secant,
                lambda length: 800.0 * (length - 25.0978) + 0.6 * math.sin(1200.0 * (length - 25.0) + 2.0),
            ),
        ])

    def test_a_gap_whose_reads_fail_is_closed_past_the_failures(self):
        self._each([
            self._reads_that_fail_beside_the_root_are_stepped_around,
            self._a_newton_point_that_failed_is_moved_toward_the_anchor,
            self._a_failed_read_beside_an_anchor_with_an_equal_neighbour_steps_on_the_bracket,
            self._a_step_back_from_a_failure_is_mirrored_rather_than_halved_between_failures,
            self._a_start_whose_probes_all_fail_reaches_an_end_of_the_reach,
            self._a_newton_point_that_failed_before_a_bracket_is_moved_toward_the_best_trial,
            self._a_start_read_alone_is_followed_by_reads_halfway_to_its_failures,
            self._a_newton_point_that_failed_inside_a_bracket_is_moved_toward_the_anchor,
            partial(self._isolated_failures_either_side_of_the_root_do_not_wall_it_off, 25.0025),
            partial(self._isolated_failures_either_side_of_the_root_do_not_wall_it_off, 25.0035),
            self._a_bracket_secant_that_reaches_a_readable_root_is_followed,
            self._a_start_read_alone_beside_its_root_is_bracketed_before_the_large_steps,
            self._a_start_that_cannot_be_read_is_stepped_past,
            self._reads_that_fail_on_one_side_of_the_start_are_stepped_past,
            self._a_read_that_fails_inside_the_bracket_is_stepped_past,
        ])

    def test_a_noisy_gap_is_closed_on_its_line(self):
        self._each([
            self._a_gap_noisier_than_its_tolerance_is_closed_at_its_line_s_root,
            self._a_noisy_gap_is_read_again_where_its_line_reaches_zero,
            self._a_trial_is_not_kept_on_noise_while_its_line_s_root_lies_beyond_its_sd_of_the_bracket,
            self._a_gap_with_a_step_beside_its_root_is_closed_within_a_millimetre,
            self._the_line_returned_is_the_one_that_kept_the_trial,
            self._any_trial_at_the_line_s_root_within_the_noise_is_kept,
            self._a_read_beyond_the_far_end_does_not_scale_the_far_end_s_gap,
            self._a_step_before_a_bracket_from_a_trial_with_no_near_neighbour_reaches_the_slope_line_s_root,
            partial(
                self._a_noisy_line_is_closed_within_a_millimetre_of_its_root,
                24.9066,
                [0.26, -0.45, -0.43, -0.35, 0.07, 0.53, -0.33, 0.56, 0.60, 0.55],
                0.0,
            ),
            # A slope of 800 + 1500 cos K/m about the root.
            partial(self._a_noisy_line_is_closed_within_a_millimetre_of_its_root, 25.039, [], 0.6),
            self._a_newton_point_before_a_bracket_is_not_passed_for_an_imprecise_line_s_root,
            self._a_near_linear_gap_before_a_bracket_is_stepped_to_its_line_s_root,
            self._a_trial_kept_on_the_gap_s_scatter_lies_inside_the_last_bracket,
            self._a_trial_kept_on_its_own_sd_on_a_noisy_line_is_kept,
        ])

    def test_a_gap_without_a_root_in_reach_is_not_closed(self):
        self._each([
            self._a_gap_that_does_not_change_has_no_root,
            self._a_root_beyond_the_reach_is_not_found_after_both_ends_are_tried,
            self._a_gap_that_never_reaches_zero_names_the_flight_paths_it_tried,
            self._a_secant_that_runs_away_from_the_root_turns_to_the_far_end,
            self._a_gap_of_one_sign_is_not_closed_on_its_curvature,
            self._a_search_whose_reads_all_fail_names_every_failure,
        ])

    def test_the_slope_and_flight_path_sd_at_the_kept_trial_are_the_gap_s(self):
        self._each([
            self._the_slope_at_a_trial_kept_on_a_sharply_curved_gap_is_within_a_quarter_of_the_gap_s_there,
            partial(self._the_slope_on_a_noisy_line_is_near_the_gap_s, 25.006, [-0.380, 0.386, 0.170, -0.070]),
            partial(self._the_slope_on_a_noisy_line_is_near_the_gap_s, 24.9271, [-0.25, 0.15, 0.35, 0.52, 0.04, -0.21]),
            # A three-trial line beside the kept trial is nearly flat.
            partial(
                self._the_flight_path_sd_on_a_noisy_line_is_the_reading_sd_over_the_gap_s_slope,
                24.9444,
                [0.20, -0.35, -0.41, -0.26, 0.43, None, -0.59],
            ),
            # Three close trials give a slope over three times the gap's.
            partial(
                self._the_flight_path_sd_on_a_noisy_line_is_the_reading_sd_over_the_gap_s_slope,
                24.928,
                [0.28, -0.43, 0.11, -0.34, 0.44, -0.12],
            ),
            # Four or five trials give a parabola far flatter than the gap.
            partial(
                self._the_flight_path_sd_on_a_noisy_line_is_the_reading_sd_over_the_gap_s_slope,
                25.0233,
                [0.20, None, -0.56, 0.46, 0.19, -0.19, -0.01],
            ),
            partial(
                self._the_flight_path_sd_on_a_noisy_line_is_the_reading_sd_over_the_gap_s_slope,
                24.9985,
                [None, None, -0.22, None, 0.48, 0.51, 0.20, 0.03],
            ),
            self._the_slope_at_a_trial_kept_on_a_noisy_line_ignores_a_secant_within_the_noise,
        ])

    def test_the_gap_line_gives_the_slope_root_scatter_and_curvature_of_its_trials(self):
        self._each([
            self._the_slope_line_counts_trials_by_rank_when_two_lie_at_one_distance,
            self._a_near_exact_line_shows_no_curvature,
            self._a_line_exact_to_rounding_shows_no_curvature_at_any_offset,
            self._a_trial_a_half_width_from_the_center_is_in_the_line,
            self._the_line_gives_the_slope_root_and_scatter_of_the_trials_near_its_center,
        ])

    # Each table of curvature quantiles with the reference's own.
    QUANTILES = (
        (thermometry.GAP_CURVATURE_F, calibration_oracle.GAP_CURVATURE_F),
        (thermometry.GAP_SLOPE_CURVATURE_F, calibration_oracle.GAP_SLOPE_CURVATURE_F),
    )

    def test_the_core_searches_as_the_reference_does(self):
        def same(ours, theirs, label):
            if ours is None or theirs is None:
                assert ours is theirs, label
                return
            assert list(ours) == list(theirs) and ours["trials"] == theirs["trials"], label
            for name in ("slope_k_per_m", "slope_sd_k_per_m", "root_m", "noise_k", "root_sd_m"):
                assert ours[name] == pytest.approx(theirs[name], rel=1e-6, abs=1e-9), (label, name)
            # The decision is compared, not F: where the trials lie on a parabola F's denominator is rounding.
            f = theirs["curvature_f"]
            n = int(theirs["trials"])
            for quantiles, reference in self.QUANTILES:
                # An F within 1e-3 of its quantile can fall on either side.
                if n > 3 and abs(f / quantiles[min(n, 10) - 4] - 1) > 1e-3:
                    assert thermometry._curved(ours, quantiles) == calibration_oracle._curved(theirs, reference), label

        kept = 0
        for seed in range(400):
            rng = np.random.default_rng(seed)
            start = float(rng.choice([24.98, 25.0, 12.5]))
            root = start * (1 + rng.uniform(-5e-3, 5e-3))
            slope = float(rng.choice([-1, 1])) * 10 ** rng.uniform(1.5, 3.7)
            curve = float(rng.choice([0.0, 0.0, 1e3, 1e5, 1e6])) * rng.normal()
            wave = float(rng.choice([0.0, 0.0, 0.05, 0.3, 1.0]))
            step = float(rng.choice([0.0, 0.0, 0.5, 1.5]))
            fails = [(start * (1 + rng.uniform(-4e-3, 4e-3)), float(rng.choice([1e-5, 1e-4, 1e-3]))) for _ in range(rng.integers(0, 3))]
            sd, flat = float(rng.choice([0.5, 2.8, 6.0])), rng.random() < 0.04

            def gap(length):
                if any(abs(length - center) <= width for center, width in fails):
                    return "the reference reading failed"
                if flat:
                    return (1.7, sd)
                from_root = length - root
                # The wave stands in for noise: it moves by 1e-10 K where a flight path moves in its last digit.
                return (slope * from_root + curve * from_root**2 + wave * math.sin(length * 7.3e4) + math.copysign(step, from_root), sd)

            ours, theirs = thermometry._zero_gap(gap, start), calibration_oracle._zero_gap(gap, start)
            label = f"seed {seed}"
            assert ours[1] == theirs[1] and ours[2] == theirs[2], label
            assert np.allclose(ours[0], theirs[0], rtol=1e-9, atol=1e-7, equal_nan=True), label
            same(ours[3], theirs[3], label)
            kept += theirs[1] is not None
            trials = theirs[0]
            for chosen, (length, gap_k, _) in enumerate(trials):
                if not math.isfinite(gap_k) or sum(math.isfinite(trial[1]) for trial in trials) < 2:
                    continue
                same(thermometry._slope_line(trials, length), calibration_oracle._slope_line(trials, length), label)
                same(thermometry._gap_line(trials, length, math.inf), calibration_oracle._gap_line(trials, length, math.inf), label)
                for sd_k in (0.0, 2.0):
                    sd_m, their_sd_m = (f(trials, chosen, sd_k) for f in (thermometry._flight_path_sd, calibration_oracle._flight_path_sd))
                    # A flat gap gives no sd.
                    assert (sd_m is None) == (their_sd_m is None), label
                    assert sd_m is None or sd_m == pytest.approx(their_sd_m, rel=1e-6), label
                slope_k_per_m = thermometry._gap_slope(trials, chosen)
                assert slope_k_per_m == pytest.approx(calibration_oracle._gap_slope(trials, chosen), rel=1e-6), label
        # Searches of both kinds are among the cases.
        assert 150 < kept < 350
        # A start that is no flight path is refused, and an error of the gap's own is raised as it is.
        with pytest.raises(ValueError, match="the search's start must be finite and above 0 m, got nan"):
            thermometry._zero_gap(lambda length: (1.0, 1.0), math.nan)
        with pytest.raises(SearchNotClosed, match="the gap's own"):
            thermometry._zero_gap(lambda length: (_ for _ in ()).throw(SearchNotClosed("the gap's own")), 25.0)

    def _a_gap_linear_in_the_flight_path_is_brought_within_its_tolerance(self):
        root = 25.01016
        calls, trials, chosen, reason = self._search(lambda length: 1000.0 * (length - root))
        length = self._found(trials, chosen, reason)
        assert abs(length - root) <= thermometry.GAP_TOLERANCE * self.SD / 1000.0
        assert calls[:2] == [self.START, pytest.approx(self.START * (1 + thermometry.LENGTH_PROBE))]
        assert len(calls) == 3

    def _a_gap_that_flattens_is_bracketed_and_closed(self):
        root = 25.01016

        def gap(length):
            return 26.0 * math.tanh((length - root) / 0.03)

        calls, trials, chosen, reason = self._search(gap)
        length = self._found(trials, chosen, reason)
        assert abs(gap(length)) <= thermometry.GAP_TOLERANCE * self.SD
        assert min(trial[1] for trial in trials) < 0 < max(trial[1] for trial in trials) or len(calls) <= 3

    def _a_gap_that_falls_with_the_flight_path_is_found_below_the_start(self):
        calls, trials, chosen, reason = self._search(lambda length: -1000.0 * (length - 24.95))
        assert abs(self._found(trials, chosen, reason) - 24.95) <= thermometry.GAP_TOLERANCE * self.SD / 1000.0

    def _a_start_within_the_tolerance_is_kept_after_one_probe_gives_the_slope(self):
        calls, trials, chosen, reason = self._search(lambda length: 1000.0 * (length - 24.98005))
        assert self._found(trials, chosen, reason) == self.START
        assert chosen == 0 and len(calls) == 2

    def _a_gap_that_does_not_change_has_no_root(self):
        calls, trials, chosen, reason = self._search(lambda length: -20.0)
        assert chosen is None
        assert "did not change" in reason

    def _a_root_beyond_the_reach_is_not_found_after_both_ends_are_tried(self):
        calls, trials, chosen, reason = self._search(lambda length: 1000.0 * (length - 25.3))
        assert chosen is None
        assert "kept its sign" in reason and f"{self.START * (1 + thermometry.LENGTH_REACH):.6f}" in reason
        assert max(calls) == pytest.approx(self.START * (1 + thermometry.LENGTH_REACH))
        assert min(calls) == pytest.approx(self.START * (1 - thermometry.LENGTH_REACH))

    def _a_gap_that_never_reaches_zero_names_the_flight_paths_it_tried(self):
        self.SD = 0.1
        calls, trials, chosen, reason = self._search(lambda length: 0.5 + 2000.0 * (length - 24.96) ** 2)
        assert chosen is None and "kept its sign" in reason
        assert f"from {min(calls):.6f} to {max(calls):.6f} m" in reason

    def _a_secant_that_runs_away_from_the_root_turns_to_the_far_end(self):
        def gap(length):
            return 100.0 * (length - 24.94) * math.exp(-40.0 * (length - self.START))

        self.SD = 0.1
        calls, trials, chosen, reason = self._search(gap)
        assert min(calls) == pytest.approx(self.START * (1 - thermometry.LENGTH_REACH))
        assert any(trial[1] < 0 for trial in trials) and any(trial[1] > 0 for trial in trials)
        assert chosen is None and "no trial came within" in reason

    def _a_steep_convex_gap_is_closed_within_a_millimetre(self):
        def gap(length):
            return 20.0 * (math.exp(80.0 * (length - 25.0)) - 1.0)

        calls, trials, chosen, reason = self._search(gap)
        assert abs(self._found(trials, chosen, reason) - 25.0) < 1e-3

    @staticmethod
    def _jitter(length):
        # A deterministic +-0.4 K scatter, wider than 0.1 of a 2.8 K sd.
        return 0.4 * math.sin(length * 7.3e4)

    def _a_gap_noisier_than_its_tolerance_is_closed_at_its_line_s_root(self):
        root = 25.021
        def gap(length):
            # Every gap is at least 0.35 K from 0, more than 0.1 of its sd.
            return 820.0 * (length - root) + math.copysign(0.45, length - root) + 0.25 * self._jitter(length)

        calls, trials, chosen, reason = self._search(gap)
        length = self._found(trials, chosen, reason)
        assert abs(trials[chosen][1]) > thermometry.GAP_TOLERANCE * self.SD
        assert abs(length - self.line["root_m"]) <= self.line["root_sd_m"]
        assert abs(length - root) <= 3 * self.line["root_sd_m"] + 1e-5
        assert 0 < self.line["root_sd_m"] < 1e-3

    def _stepped(self, root, scatter):
        # A gap at least 0.45 K from 0 near its root, scattered as `scatter` times `_jitter`.
        return lambda length: 820.0 * (length - root) + math.copysign(0.45, length - root) + scatter * self._jitter(length)

    def _a_noisy_gap_is_read_again_where_its_line_reaches_zero(self):
        errors = iter([-0.36, -0.48, 0.5, -0.32, -0.38, 0.15, -0.15, 0.39])
        calls, trials, chosen, reason = self._search(lambda length: 800.0 * (length - 25.0275) + next(errors, 0.0))
        length = self._found(trials, chosen, reason)
        assert abs(trials[chosen][1]) > thermometry.GAP_TOLERANCE * self.SD
        before = trials[:chosen]
        anchor = min(self._bracket(before, self.START), key=lambda t: abs(t[1]))
        assert length == pytest.approx(thermometry._gap_line(before, anchor[0])["root_m"], abs=1e-12)

    def _a_trial_is_not_kept_on_noise_while_its_line_s_root_lies_beyond_its_sd_of_the_bracket(self):
        calls, trials, chosen, reason = self._search(self._stepped(25.000058, 1.0))
        self._found(trials, chosen, reason)
        if abs(trials[chosen][1]) > thermometry.GAP_TOLERANCE * self.SD:
            (low, _, _), (high, _, _) = self._bracket(trials, self.START)
            reach = max(thermometry.LENGTH_RESOLUTION * self.START, self.line["root_sd_m"])
            assert low - reach <= self.line["root_m"] <= high + reach

    def _a_gap_with_a_step_beside_its_root_is_closed_within_a_millimetre(self):
        root = 25.021

        def gap(length):
            return 820.0 * (length - root) + (0.67 if abs(length - 25.0195) < 7e-4 else 0.0) + self._jitter(length)

        calls, trials, chosen, reason = self._search(gap)
        assert abs(self._found(trials, chosen, reason) - root) <= 1e-3

    def _a_gap_of_one_sign_is_not_closed_on_its_curvature(self):
        calls, trials, chosen, reason = self._search(lambda length: 0.5 + 1e5 * (length - self.START - 0.004) ** 2)
        assert chosen is None and "kept its sign" in reason

    def _a_trial_within_its_own_tolerance_is_kept_though_another_gap_is_smaller(self):
        def gap(length):
            return 1.0 + (length - self.START)

        def gap_of(length):
            return (gap(length), 11.0 if length > self.START else 2.8)

        trials, chosen, reason, line = thermometry._zero_gap(gap_of, self.START)
        assert chosen == 1 and len(trials) == 2 and abs(trials[1][1]) <= thermometry.GAP_TOLERANCE * 11.0

    def _reads_that_fail_beside_the_root_are_stepped_around(self):
        root = self.START + 0.003

        def gap(length):
            x = (length - self.START) * 1e3
            return "the calibration did not converge" if 0 < x < 2.5 else (x - 3.0) * (1.0 + x)

        calls, trials, chosen, reason = self._search(gap)
        assert abs(self._found(trials, chosen, reason) - root) <= 1e-4
        assert any(math.isnan(t[1]) for t in trials)

    def _a_newton_point_that_failed_is_moved_toward_the_anchor(self):
        root = 25.01016
        failed = []

        def gap(length):
            if abs(length - root) < 1e-7 and not failed:
                failed.append(length)
                return "the calibration did not converge"
            return 1000.0 * (length - root)

        calls, trials, chosen, reason = self._search(gap, start=24.995)
        assert abs(self._found(trials, chosen, reason) - root) <= thermometry.GAP_TOLERANCE * self.SD / 1000.0

    def _a_failed_read_beside_an_anchor_with_an_equal_neighbour_steps_on_the_bracket(self):
        gaps = iter([1.0, 1.0, -10.0])
        calls, trials, chosen, reason = self._search(lambda length: next(gaps, "the calibration did not converge"), start=25.0)
        assert math.isnan(trials[3][1]) and len(calls) > 4

    def _the_line_returned_is_the_one_that_kept_the_trial(self):
        calls, trials, chosen, reason = self._search(self._stepped(25.000111, 0.5))
        self._found(trials, chosen, reason)
        assert abs(trials[chosen][1]) > thermometry.GAP_TOLERANCE * self.SD
        anchor = min(self._bracket(trials, self.START), key=lambda t: abs(t[1]))
        assert self.line == thermometry._gap_line(trials, anchor[0])
        assert self.line != thermometry._gap_line(trials, trials[chosen][0])

    def _a_smooth_curved_gap_is_not_closed_on_its_curvature(self):
        def gap(length):
            return 16.4 * math.expm1((length - 25.017) / 0.020)

        calls, trials, chosen, reason = self._search(gap, start=25.0)
        if chosen is not None:
            assert abs(trials[chosen][1]) <= thermometry.GAP_TOLERANCE * self.SD

    def _a_step_back_from_a_failure_is_mirrored_rather_than_halved_between_failures(self):
        def gap(length):
            return "the calibration did not converge" if 25.001 <= length <= 25.020 else 820.0 * (length - 25.011)

        calls, trials, chosen, reason = self._search(gap, start=25.0)
        # Halving toward the start would land between the failures at 25.005 and 25.011 m; the step is mirrored.
        k = calls.index(25.011)
        assert calls[k + 1] == pytest.approx(24.9945, abs=1e-12)

    def _a_start_whose_probes_all_fail_reaches_an_end_of_the_reach(self):
        def gap(length):
            if length == 25.0:
                return 0.0
            far = abs(length - 25.0) >= thermometry.LENGTH_REACH * 25.0 * (1 - 1e-12)
            return 1000.0 * (length - 25.0) if far else "the calibration did not converge"

        calls, trials, chosen, reason = self._search(gap, start=25.0)
        assert chosen == 0 and reason is None
        reach = thermometry.LENGTH_REACH * 25.0
        assert any(abs(abs(length - 25.0) - reach) <= 1e-9 for length in calls)

    def _any_trial_at_the_line_s_root_within_the_noise_is_kept(self):
        gaps = iter([0.4, 2.0, 2.0, 0.4, 1.0, 8.0, -0.6])
        calls, trials, chosen, reason = self._search(lambda length: next(gaps), start=25.0)
        self._found(trials, chosen, reason)
        at_root = [t for t in trials if abs(t[0] - self.line["root_m"]) <= self.line["root_sd_m"]]
        nearest = min(at_root, key=lambda t: abs(t[0] - self.line["root_m"]))
        assert abs(nearest[1]) > thermometry.GAP_NOISE_FACTOR * self.line["noise_k"]

    def _a_gap_curved_on_a_few_millimetres_is_closed_within_tolerance(self, scale, root, start):
        # A bracket secant alone keeps one end for every read on a convex gap.
        calls, trials, chosen, reason = self._search(
            lambda length: 820.0 * scale * math.expm1((length - root) / scale), start=start
        )
        self._found(trials, chosen, reason)
        assert abs(trials[chosen][1]) <= thermometry.GAP_TOLERANCE * self.SD

    def _a_read_beyond_the_far_end_does_not_scale_the_far_end_s_gap(self):
        errors = iter([0.33, 0.06, 0.38, -0.33, 0.45, 0.54, 0.15, -0.41, -0.29, 0.37])
        calls, trials, chosen, reason = self._search(
            lambda length: 800.0 * (length - 24.9643) + next(errors, 0.0), start=25.0
        )
        self._found(trials, chosen, reason)

    def _a_curved_gap_inside_a_bracket_is_closed_on_the_bracket_s_secant(self, gap):
        # A line through trials up to 15 mm away misplaces the root of a curved gap.
        calls, trials, chosen, reason = self._search(gap, start=25.0)
        self._found(trials, chosen, reason)

    @pytest.mark.xfail(strict=True, raises=SearchNotClosed, reason="the curved-line switch takes the secant on noise that the line would close")
    def test_a_gap_with_alternating_noise_is_closed_within_tolerance(self):
        errors = iter([-0.5, 0.5] * 5)
        calls, trials, chosen, reason = self._search(
            lambda length: 800.0 * (length - 25.0045) + next(errors, 0.0), start=25.0
        )
        self._closed(trials, chosen, reason)

    @pytest.mark.xfail(strict=True, raises=SearchNotClosed, reason="the bracket's secant creeps on a smooth gap whose slope changes near its root")
    def test_a_smooth_gap_with_a_slope_step_near_its_root_is_closed_within_tolerance(self):
        def gap(length):
            x = length - 24.9147
            return 200.0 * x + 64.0 * (math.atan((x + 0.006) / 0.003) - math.atan(2.0))

        calls, trials, chosen, reason = self._search(gap, start=25.0)
        self._closed(trials, chosen, reason)

    def _a_step_before_a_bracket_from_a_trial_with_no_near_neighbour_reaches_the_slope_line_s_root(self):
        errors = iter([0.3, -0.4, 0.3])
        calls, trials, chosen, reason = self._search(
            lambda length: 800.0 * (length - 25.072) + next(errors, 0.0), start=25.0
        )
        # Reads at 25, 25.005 and 25.045 m; the nearest-trial secant alone stops at 25.07106 m.
        assert calls[:3] == pytest.approx([25.0, 25.005, 25.045], abs=1e-12)
        assert calls[3] == pytest.approx(thermometry._slope_line(trials[:3], 25.045)["root_m"], abs=1e-9)

    def _the_slope_line_counts_trials_by_rank_when_two_lie_at_one_distance(self):
        trials = [(25.0, 0.0, 2.8), (25.001, 0.84, 2.8), (24.995, -3.0, 2.8), (25.005, 5.0, 2.8)]
        line = thermometry._slope_line(trials, 25.0)
        assert line is not None and line["trials"] == 3.0
        assert line["slope_k_per_m"] == pytest.approx(thermometry._gap_line(trials[:3], 25.0)["slope_k_per_m"])

    def _the_slope_at_a_trial_kept_on_a_sharply_curved_gap_is_within_a_quarter_of_the_gap_s_there(self):
        def gap(length):
            return 1.64 * math.expm1((length - 24.999) / 0.002)

        calls, trials, chosen, reason = self._search(gap, start=25.0)
        length = self._found(trials, chosen, reason)
        # The local slope at the kept trial is 820 exp(x / 2 mm) K/m; a line through trials on one side is steeper.
        local = 820.0 * math.exp((length - 24.999) / 0.002)
        assert 0.95 * local <= thermometry._gap_slope(trials, chosen) <= 1.25 * local

    def _the_slope_on_a_noisy_line_is_near_the_gap_s(self, root, errors):
        scatter = iter(errors)
        calls, trials, chosen, reason = self._search(lambda length: 800.0 * (length - root) + next(scatter, 0.0), start=25.0)
        self._found(trials, chosen, reason)
        assert 600.0 <= thermometry._gap_slope(trials, chosen) <= 1000.0

    def _the_flight_path_sd_on_a_noisy_line_is_the_reading_sd_over_the_gap_s_slope(self, root, errors):
        scatter = iter(errors)

        def gap(length):
            error = next(scatter, 0.0)
            return "the calibration did not converge" if error is None else 800.0 * (length - root) + error

        calls, trials, chosen, reason = self._search(gap, start=25.0)
        self._found(trials, chosen, reason)
        sd = thermometry._flight_path_sd(trials, chosen, 0.0)
        assert 0.8 * self.SD / 800.0 <= sd <= 1.5 * self.SD / 800.0

    def _a_noisy_line_is_closed_within_a_millimetre_of_its_root(self, root, errors, wave):
        scatter = iter(errors)

        def gap(length):
            return 800.0 * (length - root) + next(scatter, 0.0) + wave * math.sin(2500.0 * (length - 25.0) + 1.0)

        calls, trials, chosen, reason = self._search(gap, start=25.0)
        assert abs(self._found(trials, chosen, reason) - root) <= 1e-3

    def _a_newton_point_before_a_bracket_is_not_passed_for_an_imprecise_line_s_root(self):
        def gap(length):
            return 800.0 * (length - 25.076) + 0.6 * math.sin(25000.0 * (length - 25.0) + 0.5)

        calls, trials, chosen, reason = self._search(gap, start=25.0)
        assert abs(self._found(trials, chosen, reason) - 25.076) <= 1e-3

    def _the_slope_at_a_trial_kept_on_a_noisy_line_ignores_a_secant_within_the_noise(self):
        def gap(length):
            return 800.0 * (length - 25.024) + 0.4 * math.sin(16000.0 * (length - 25.0) + 4.6)

        calls, trials, chosen, reason = self._search(gap, start=25.0)
        self._found(trials, chosen, reason)
        assert 600.0 <= thermometry._gap_slope(trials, chosen) <= 1000.0

    def _a_newton_point_that_failed_before_a_bracket_is_moved_toward_the_best_trial(self):
        def gap(length):
            if abs(length - 24.999) < 1e-7 or abs(length - 24.900) < 1e-7:
                return "the calibration did not converge"
            return 820.0 * (length - 24.999)

        calls, trials, chosen, reason = self._search(gap, start=25.0)
        assert abs(self._found(trials, chosen, reason) - 24.999) <= thermometry.GAP_TOLERANCE * self.SD / 820.0

    def _a_start_read_alone_is_followed_by_reads_halfway_to_its_failures(self):
        def gap(length):
            return 820.0 * (length - 25.0) if abs(length - 25.0) <= 0.003 else "the calibration did not converge"

        calls, trials, chosen, reason = self._search(gap, start=25.0)
        assert chosen == 0 and reason is None
        assert sum(math.isfinite(t[1]) for t in trials) >= 2

    def _a_newton_point_that_failed_inside_a_bracket_is_moved_toward_the_anchor(self):
        root = 24.98071

        def gap(length):
            return "the calibration did not converge" if abs(length - root) < 1e-7 else 900.0 * (length - root)

        calls, trials, chosen, reason = self._search(gap)
        assert abs(self._found(trials, chosen, reason) - root) <= thermometry.GAP_TOLERANCE * self.SD / 900.0
        assert len(calls) <= 5

    def _isolated_failures_either_side_of_the_root_do_not_wall_it_off(self, root):
        def gap(length):
            if abs(length - 25.000) < 1e-9 or abs(length - 25.005) < 1e-9:
                return "the calibration did not converge"
            return 800.0 * (length - root) + 0.3 * math.sin(1000.0 * (length - 25.0))

        calls, trials, chosen, reason = self._search(gap, start=25.0)
        assert abs(self._found(trials, chosen, reason) - root) <= 1e-3
        reach = thermometry.LENGTH_REACH * 25.0
        assert all(abs(abs(length - 25.0) - reach) > 1e-9 for length in calls), "the search went to the ends of its reach"

    def _a_near_linear_gap_before_a_bracket_is_stepped_to_its_line_s_root(self):
        def gap(length):
            d = length - 25.0243
            return 800.0 * d + 0.4 * math.sin(7000.0 * d)

        calls, trials, chosen, reason = self._search(gap, start=25.0)
        assert abs(self._found(trials, chosen, reason) - 25.0243) <= 1e-3
        reach = thermometry.LENGTH_REACH * 25.0
        assert all(abs(abs(length - 25.0) - reach) > 1e-9 for length in calls), "the search went to the ends of its reach"

    def _a_trial_kept_on_the_gap_s_scatter_lies_inside_the_last_bracket(self):
        errors = iter([0.07, -0.16, -0.38, 0.23, -0.19, 0.23, 0.38, 0.16, -0.51])
        calls, trials, chosen, reason = self._search(lambda length: 800.0 * (length - 24.967) + next(errors, 0.0), start=25.0)
        self._found(trials, chosen, reason)
        if abs(trials[chosen][1]) > thermometry.GAP_TOLERANCE * self.SD:
            (low, _, _), (high, _, _) = self._bracket(trials, 25.0)
            assert low <= trials[chosen][0] <= high

    def _a_near_exact_line_shows_no_curvature(self):
        lengths = [25.0 + x for x in (0.0, 0.00003, 0.00010, 0.00021)]
        trials = [(length, 0.7 + 820.0 * (length - 25.0), 2.8) for length in lengths]
        trials[1] = (trials[1][0], trials[1][1] + 1e-11, 2.8)
        assert thermometry._gap_line(trials, 25.0001)["curvature_f"] < 1.0

    def _a_trial_kept_on_its_own_sd_on_a_noisy_line_is_kept(self):
        errors = iter([-0.6, -0.6, 0.6, -0.3, -0.3])

        def gap(length):
            return 820.0 * (length - 24.9997) + next(errors, 0.0)

        calls, trials, chosen, reason = self._search(gap, start=25.0)
        assert abs(self._found(trials, chosen, reason) - 24.9997) <= 1e-3

    def _a_bracket_secant_that_reaches_a_readable_root_is_followed(self):
        def gap(length):
            return "the calibration did not converge" if 24.994 <= length <= 25.014 else 820.0 * (length - 25.015)

        calls, trials, chosen, reason = self._search(gap, start=25.0)
        assert abs(self._found(trials, chosen, reason) - 25.015) <= thermometry.GAP_TOLERANCE * self.SD / 820.0

    def _a_start_read_alone_beside_its_root_is_bracketed_before_the_large_steps(self):
        def gap(length):
            return 820.0 * (length - 25.001) if abs(length - 25.0) <= 0.003 else "the calibration did not converge"

        calls, trials, chosen, reason = self._search(gap, start=25.0)
        assert abs(self._found(trials, chosen, reason) - 25.001) <= thermometry.GAP_TOLERANCE * self.SD / 820.0

    def _a_line_exact_to_rounding_shows_no_curvature_at_any_offset(self):
        for offset in (0.0, 128.0):
            trials = [
                (25.0 + i / 1024, offset + 820.0 * (i / 1024) + v * 2.0**-45, 2.8) for i, v in enumerate([-8, -4, -5, -7, -9])
            ]
            assert thermometry._gap_line(trials, 25.002)["curvature_f"] == 0.0

    def _a_trial_a_half_width_from_the_center_is_in_the_line(self):
        center = 25.008
        trials = [(center, 1.0, 2.8), (center - thermometry.GAP_LINE_HALF_WIDTH_M, -11.0, 2.8)]
        assert abs(trials[1][0] - center) > thermometry.GAP_LINE_HALF_WIDTH_M
        assert thermometry._gap_line(trials, center)["trials"] == 2

    def _the_line_gives_the_slope_root_and_scatter_of_the_trials_near_its_center(self):
        trials = [(25.00, -8.0, 2.8), (25.01, 0.5, 2.8), (25.02, 8.0, 2.8), (25.05, 40.0, 2.8), (25.03, math.nan, math.nan)]
        line = thermometry._gap_line(trials, 25.01)
        assert line["trials"] == 3 and line["slope_k_per_m"] == pytest.approx(800.0)
        assert line["root_m"] == pytest.approx(25.01 - 0.1667 / 800.0, abs=1e-6)
        assert line["noise_k"] == pytest.approx(math.sqrt(1 / 6), rel=1e-6)
        assert thermometry._gap_line(trials[:1], 25.0) is None

    def _a_start_that_cannot_be_read_is_stepped_past(self):
        root = 25.01016

        def gap(length):
            return "the reference reading failed: a step needs more grid points" if length == self.START else 1000.0 * (length - root)

        calls, trials, chosen, reason = self._search(gap)
        assert abs(self._found(trials, chosen, reason) - root) <= thermometry.GAP_TOLERANCE * self.SD / 1000.0
        assert calls[0] == self.START and math.isnan(trials[0][1])

    def _reads_that_fail_on_one_side_of_the_start_are_stepped_past(self):
        root = 24.97

        def gap(length):
            return "the calibration ended with r on a bound" if length > self.START else 1000.0 * (length - root)

        calls, trials, chosen, reason = self._search(gap)
        assert abs(self._found(trials, chosen, reason) - root) <= thermometry.GAP_TOLERANCE * self.SD / 1000.0
        assert math.isnan(trials[1][1]) and calls[2] == pytest.approx(self.START * (1 - thermometry.LENGTH_PROBE))

    def _a_read_that_fails_inside_the_bracket_is_stepped_past(self):
        root = 25.01016
        refused = []

        seen = []

        def gap(length):
            value = 26.0 * math.tanh((length - root) / 0.03)
            # The first trial after the gap has changed sign cannot be read.
            if not refused and seen and min(seen) < 0 < max(seen):
                refused.append(length)
                return "the reference reading did not converge off its bounds"
            seen.append(value)
            return value

        calls, trials, chosen, reason = self._search(gap)
        assert refused and refused[0] in calls
        k = calls.index(refused[0])
        assert self._bracket(trials[:k], self.START) is not None
        assert abs(26.0 * math.tanh((self._found(trials, chosen, reason) - root) / 0.03)) <= thermometry.GAP_TOLERANCE * self.SD

    def _a_search_whose_reads_all_fail_names_every_failure(self):
        calls, trials, chosen, reason = self._search(lambda length: f"refused at {length:.6f}")
        assert chosen is None and len(calls) > 2 and len(set(calls)) == len(calls)
        assert all(math.isnan(trial[1]) for trial in trials)
        assert f"0 of {len(calls)} trials read the reference" in reason
        assert all(f"refused at {length:.6f}" in reason for length in calls)


class TestReading:
    def test_a_calibration_that_is_not_usable_is_refused_before_the_runs_are_read(self, monkeypatch):
        monkeypatch.setattr(thermometry._native, "_read_temperature", lambda *args: pytest.fail("the runs were read"))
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

    @staticmethod
    def _fields(**changes):
        """A reading's fields as the core returns them."""
        fields = {field.name: field.default for field in dataclasses.fields(Reading) if field.default is not dataclasses.MISSING}
        fields.update(
            converged=True, unconverged=None, temperature_k=640.0, sigma_k=2.0, on_bound=(), densities=(7.1e-4,),
            density_pulls=(0.3,), pulled=(), normalization=0.98, deviance=390.0, overdispersion=(1.0, 1.1), bins=392, region=None,
            predicted_sample=np.full(392, 900.5), sigma_fit_k=2.0,
        )  # fmt: skip
        fields.update(changes)
        return fields

    def test_a_reading_gives_the_core_what_the_calibration_holds_and_leaves_a_pulled_density_s_warning_to_it(self, fitted, monkeypatch):
        calls = []

        def read_pooled(held, pair, evaluations, covariance, nearby):
            calls.append((held, evaluations, covariance, nearby))
            return self._fields()

        def endf_text(data, library):
            fitted["calls"].append(("endf_text", (data, library), {}))
            if data == "no evaluation":
                raise ValueError("MAT number not found for Z=73 A=180; provide mat= explicitly")
            return f"{library} text of {data}"

        monkeypatch.setattr(thermometry._native, "_read_pooled", read_pooled)
        monkeypatch.setattr(thermometry._native, "_endf_text", endf_text)
        # The reading energy is below the fitted one, so the two windows start at different bins.
        defaults = {**_calibration().defaults, "read_upper_energy_ev": 30.0}
        calibration = _calibration(isotopes=("resonances", "no evaluation"), defaults=defaults)
        region = SimpleNamespace(pixels=np.ones((2, 2), dtype=bool))
        pair = _pair()
        reading = thermometry.read_pooled(calibration, pair, region=region)
        # The window's energy grid is checked before an evaluation is fetched.
        order = [call[0] for call in fitted["calls"] if call[0] in ("grid_energy_span", "endf_text")]
        assert order == ["grid_energy_span", "endf_text", "endf_text"]
        checked = next(call for call in fitted["calls"] if call[0] == "grid_energy_span")[1][0]
        read_from, fitted_from = (thermometry._window(pair, energy, 25.0).start for energy in (30.0, 200.0))
        assert read_from > fitted_from
        assert checked == [float(t) for t in pair.time_edges_us[read_from:]]
        # An array has no single truth value, so the fields are compared one by one.
        expected = {**self._fields(), "region": region}
        assert {field.name for field in dataclasses.fields(reading)} == set(expected)
        for name, value in expected.items():
            got = getattr(reading, name)
            assert np.array_equal(got, value) if isinstance(value, np.ndarray) else got == value, name
        held, evaluations, covariance, nearby = calls.pop()
        assert held == {
            "values": calibration.values,
            "temperature_k": 300.0,
            "names": ("Ta-181",),
            "isotopes": ("resonances", "no evaluation"),
            "stated_densities": (7.0e-4,),
            "lattice": "spectrum",
            "library": "jendl5",
            "density_sd": 0.05,
            "read_upper_energy_ev": 30.0,
            "window_flight_path_m": 25.0,
            "unusable": None,
        }
        assert evaluations == [
            (True, "jendl5 text of resonances"),
            (False, "MAT number not found for Z=73 A=180; provide mat= explicitly"),
        ]
        # A calibration without an instrument covariance or a nearby trial gives neither.
        assert covariance is None and nearby is None

        # A calibration that names no reading energy reads where it was fitted.
        defaults = {k: v for k, v in _calibration().defaults.items() if k != "read_upper_energy_ev"}
        matrix = np.array([[0.04, 0.01], [0.01, 0.09]])
        there = _calibration(values={**_calibration().values, "flight_path_m": 3.0004})
        calibration = _calibration(
            defaults={**defaults, "upper_energy_ev": 100.0},
            instrument_names=("t0_us", "alpha0"),
            instrument_covariance=matrix,
            nearby=there,
            sd={**_calibration().sd, "flight_path_m": 3e-4},
        )
        thermometry.read_pooled(calibration, _pair())
        held, _, covariance, nearby = calls.pop()
        assert held["read_upper_energy_ev"] == 100.0
        assert covariance[0] == ["t0_us", "alpha0"] and np.array_equal(covariance[1], matrix)
        assert nearby[0]["values"]["flight_path_m"] == 3.0004 and nearby[1] == 3e-4
        # Without the flight path's sd the nearby trial is not read.
        thermometry.read_pooled(dataclasses.replace(calibration, sd=_calibration().sd | {"flight_path_m": None}), _pair())
        assert calls.pop()[3] is None

        # The core warns of a pulled density at its central read; the wrapper adds no warning of its own.
        monkeypatch.setattr(thermometry._native, "_read_pooled", lambda *args: self._fields(density_pulls=(4.0,), pulled=("Ta-181",)))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            reading = thermometry.read_pooled(_calibration(), _pair())
        assert reading.pulled == ("Ta-181",)

        # A grid the calibration cannot read is refused before a fetch that fails can hide it.
        def no_grid(time_edges_us, calibration):
            raise ValueError("the grid lies outside the pulse's energy span")

        def no_fetch(data, library):
            raise RuntimeError("the evaluation could not be fetched")

        monkeypatch.setattr(thermometry.nereids, "grid_energy_span", no_grid)
        monkeypatch.setattr(thermometry._native, "_endf_text", no_fetch)
        with pytest.raises(ValueError, match="outside the pulse's energy span"):
            thermometry.read_pooled(_calibration(), _pair())

    def test_a_reading_from_runs_names_its_region_s_shift_from_the_calibration_s(self, monkeypatch):
        there = np.zeros((9, 9), dtype=bool)
        there[2:5, 1:4] = True
        here = np.zeros((9, 9), dtype=bool)
        here[2:5, 3:8] = True
        found = {"pixels": here, "foil": here, "depth": np.zeros((9, 9), dtype=np.int64), "margin": 2, "cuts": (0.2, 0.4)}
        found.update(levels=(0.1, 0.5, 0.9), plateau=(0.3, 0.98), tolerance=0.01)
        given = []

        def read_temperature(*args):
            given.append(args)
            shift = None if args[3] is None else (0.0, 3.0)
            return self._fields(chunks=("118", "7"), density_pulls=(3.2,)), found, shift

        monkeypatch.setattr(thermometry._native, "_read_temperature", read_temperature)
        calibration = _calibration(region=SimpleNamespace(pixels=there))
        runs = (("frames", "log"), ("open frames", "open log"))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            reading = thermometry.read_temperature(calibration, *runs)
        # The core takes what the calibration holds, its region as bytes, the runs and no region given.
        held, covariance, nearby, calibrated, sample, open_beam, region = given[-1]
        assert held == thermometry._held(calibration) and (covariance, nearby) == (None, None)
        assert calibrated.dtype == np.uint8 and np.array_equal(calibrated.astype(bool), there)
        assert (sample, open_beam, region) == (*runs, None)
        assert reading.region_shift == (0.0, 3.0)
        assert isinstance(reading.region, FoilRegion) and reading.region.pixels is here
        assert reading.chunks == ("118", "7")
        assert len(reading.predicted_sample) == reading.bins
        # A calibration from pooled counts has no region to measure from.
        assert thermometry.read_temperature(_calibration(), *runs, region=here).region_shift is None
        assert given[-1][3] is None and given[-1][6].dtype == np.uint8


ENDF_FILE = Path(__file__).parent / "data" / "endf" / "Ta-181-file32.endf"


def _reading_case():
    """A calibration at a known instrument, and Poisson counts of a 700 K foil drawn with it, on 2 us bins."""
    data = nereids.load_endf_file(str(ENDF_FILE))
    truth = {"t0_us": 0.99, "flight_path_m": 24.98, "alpha0": 0.72, "beta0": 0.046, "r": 0.19, "fwhm_squared_us2": 0.35}
    stated = 7.0e-4
    lattice = nereids.PhononSpectrum.debye(nereids.debye_temperature(73), 1000)
    known = nereids.Value.known
    # 102 bins lie below the case's reading energy of 16.5 eV at 25 m, with the resonances at 10.3 and 14.0 eV.
    edges = 440.0 + 2.0 * np.arange(106)
    bins = len(edges) - 1
    material = nereids.Material(
        isotopes=[(data, known(1.01 * stated * thermometry._density_scale(("Ta-181",), 700.0)))],
        temperature_k=known(700.0),
        library="jendl5",
        lattice=lattice,
    )
    region = nereids.Region(
        open_counts=[0.0] * bins,
        sample_counts=[0.0] * bins,
        pixels=34000.0,
        background=[known(0.0)] * 3,
        gamma_transmission=known(1.0),
        material=material,
    )
    measurement = nereids.Measurement(
        time_edges_us=[float(v) for v in edges], charge_ratio=1.0, normalization=known(0.98), regions=[region]
    )
    pulse = nereids.Pulse(
        alpha0=known(truth["alpha0"]),
        alpha1=known(0.0),
        beta0=known(truth["beta0"]),
        beta1=known(0.0),
        r=known(truth["r"]),
        fwhm_squared_us2=known(truth["fwhm_squared_us2"]),
        energy_span_ev=thermometry.PULSE_SPAN_EV,
    )
    instrument = nereids.Calibration(t0_us=known(truth["t0_us"]), flight_path_m=known(truth["flight_path_m"]), pulse=pulse)
    beam = nereids.Beam(knot_span_us=(100.0, 700.0), coefficients=list(np.linspace(15.2, 14.6, 8)))
    expected = nereids.expected_counts(measurement, instrument, [beam])
    with pytest.raises(ValueError, match="at least one interval"):
        thermometry._native._fit_counts_with_beam_at_most(measurement, instrument, 0)
    rng = np.random.default_rng(20261205)
    pair = Pooled(
        time_edges_us=edges,
        open_counts=rng.poisson(np.asarray(expected.open[0])).astype(float),
        sample_counts=rng.poisson(np.asarray(expected.sample[0])).astype(float),
        charge_ratio=1.0,
        pixels=34000.0,
        chunks=("118", "7"),
    )
    names = ("t0_us", "alpha0", "r")
    sd = np.array([0.004, 0.01, 0.006])
    covariance = np.outer(sd, sd) * 0.3 ** np.abs(np.subtract.outer(np.arange(3), np.arange(3)))
    calibration = _calibration(
        values={"normalization": 0.97, **truth},
        sd={name: 0.01 for name in ("density[Ta-181]", "normalization", *truth)} | {"flight_path_m": 3e-4},
        densities=(stated,),
        stated_densities=(stated,),
        defaults={
            "library": "jendl5",
            "isotopes": ("Ta-181",),
            "density_sd": thermometry.DENSITY_SD,
            "upper_energy_ev": thermometry.UPPER_ENERGY_EV,
            "read_upper_energy_ev": 16.5,
            "flight_path_start_m": thermometry.FLIGHT_PATH_M,
        },
        isotopes=(data,),
        lattice=lattice,
        instrument_names=names,
        instrument_covariance=covariance,
    )
    nearby = dataclasses.replace(calibration, values={**calibration.values, "flight_path_m": truth["flight_path_m"] + 4e-4})
    return dataclasses.replace(calibration, nearby=nearby), pair


def _signed_eigh(matrix):
    """`numpy.linalg.eigh` with each axis signed so that its largest component, the first of equal ones, is positive."""
    values, axes = _signed_eigh.eigh(matrix)
    for k in range(axes.shape[1]):
        size = np.abs(axes[:, k])
        if axes[np.flatnonzero(size >= (1 - 1e-8) * size.max())[0], k] < 0:
            axes[:, k] = -axes[:, k]
    return values, axes


_signed_eigh.eigh = np.linalg.eigh


def _reading_pair(monkeypatch):
    """Two readings of `_reading_case`, the core's and the reference's, with the evaluation read from the test file."""
    calibration, pair = _reading_case()
    load = nereids.load_resonance_covariance
    monkeypatch.setattr(
        nereids, "load_resonance_covariance", lambda data, window_ev, library: load(data, window_ev, path=str(ENDF_FILE))
    )
    monkeypatch.setattr(thermometry, "_evaluations", lambda calibration: [(True, ENDF_FILE.read_text())])
    monkeypatch.setattr(np.linalg, "eigh", _signed_eigh)
    return thermometry.read_pooled(calibration, pair), reading_oracle.read_pooled(calibration, pair)


class TestReadingParity:
    # Largest difference of a fitted quantity between two fits of one problem, in its own sd: 2 sqrt(2 x 1e-6),
    # the fit's stopping rule.
    FIT = 2.83e-3

    def test_the_core_reads_as_the_reference_does(self, monkeypatch):
        ours, theirs = _reading_pair(monkeypatch)
        assert ours.converged and theirs.converged
        for name in ("unconverged", "on_bound", "bins", "chunks", "pulled", "nuclear_data_included", "nuclear_data_note"):
            assert getattr(ours, name) == getattr(theirs, name), name
        assert ours.bins == 102 and ours.sigma_instrument_k > 0 and ours.sigma_flight_path_k > 0
        assert ours.nuclear_data_included and ours.sigma_nuclear_k > 0
        sd = theirs.sigma_fit_k
        assert abs(ours.temperature_k - theirs.temperature_k) <= self.FIT * sd
        assert abs(ours.density_prior_temperature_k - theirs.density_prior_temperature_k) <= self.FIT * sd
        # A square taken by pow and one taken by a product can differ in the last digit.
        assert ours.density_prior_scale == pytest.approx(theirs.density_prior_scale, rel=4e-16, abs=0.0)
        for name in ("normalization", "deviance", "densities", "density_pulls", "predicted_open", "predicted_sample", "overdispersion"):
            assert getattr(ours, name) == pytest.approx(getattr(theirs, name), rel=1e-6, abs=0.0), name
        for name in ("sigma_fit_k", "sigma_k", "sigma_instrument_k", "sigma_flight_path_k", "slope_k_per_m"):
            assert getattr(ours, name) == pytest.approx(getattr(theirs, name), rel=1e-3), name
        assert ours.sigma_nuclear_k == pytest.approx(theirs.sigma_nuclear_k, rel=1e-3)

        # A pulled density is warned of before the reads for the sd's other shares: the warning outlives a refusal
        # of the read at the nearby flight path and, raised as an error, ends the reading.
        calibration, pair = _reading_case()
        nowhere = dataclasses.replace(calibration.nearby, usable=False)
        off = dataclasses.replace(calibration, stated_densities=(0.8 * 7.0e-4,), instrument_covariance=None, nearby=nowhere)
        seen = []
        for read in (thermometry.read_pooled, reading_oracle.read_pooled):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with pytest.raises(ValueError) as refused:
                    read(off, pair)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                with pytest.raises(UserWarning) as raised:
                    read(off, pair)
            told = [(w.category, str(w.message), w.filename) for w in caught if w.category is UserWarning]
            seen.append((told, str(refused.value), str(raised.value)))
        assert seen[0] == seen[1]
        (warned,), refusal, raised = seen[0]
        assert warned[2] == __file__ and raised == warned[1]
        assert re.fullmatch(r"reading: the fitted density of Ta-181 is \+\d\.\d\d prior sd from its stated value", warned[1])
        assert refusal.startswith("the reading at the nearby flight path failed: the calibration does not fix the instrument")


def _calibration_counts():
    """Poisson counts of a 300 K reference foil on 2 us bins, the instrument they were drawn with, and the foil."""
    data = nereids.load_endf_file(str(ENDF_FILE))
    truth = {"t0_us": 0.99, "flight_path_m": 24.98, "alpha0": 0.72, "beta0": 0.046, "r": 0.19, "fwhm_squared_us2": 0.35}
    theta = nereids.debye_temperature(73)
    foil = {
        "material": "Ta",
        "z": 73,
        "isotopes": (data,),
        "stated": (7.0e-4,),
        "names": ("Ta-181",),
        "left_out": ("Ta-180",),
        "debye_k": theta,
        "lattice": nereids.PhononSpectrum.debye(theta, thermometry.DEBYE_POINTS),
    }
    known = nereids.Value.known
    # 174 bins lie below the case's fitted energy of 36 eV at 25 m, 103 of them below its reading energy of 16.5 eV.
    edges = 297.0 + 2.0 * np.arange(178)
    bins = len(edges) - 1
    material = nereids.Material(
        isotopes=[(data, known(1.02 * 7.0e-4))], temperature_k=known(300.0), library="jendl5", lattice=foil["lattice"]
    )
    region = nereids.Region(
        open_counts=[0.0] * bins,
        sample_counts=[0.0] * bins,
        pixels=34000.0,
        background=[known(0.0)] * 3,
        gamma_transmission=known(1.0),
        material=material,
    )
    measurement = nereids.Measurement(
        time_edges_us=[float(v) for v in edges], charge_ratio=1.0, normalization=known(0.97), regions=[region]
    )
    pulse = nereids.Pulse(
        alpha0=known(truth["alpha0"]),
        alpha1=known(0.0),
        beta0=known(truth["beta0"]),
        beta1=known(0.0),
        r=known(truth["r"]),
        fwhm_squared_us2=known(truth["fwhm_squared_us2"]),
        energy_span_ev=thermometry.PULSE_SPAN_EV,
    )
    instrument = nereids.Calibration(t0_us=known(truth["t0_us"]), flight_path_m=known(truth["flight_path_m"]), pulse=pulse)
    beam = nereids.Beam(knot_span_us=(100.0, 700.0), coefficients=list(np.linspace(15.2, 14.6, 8)))
    expected = nereids.expected_counts(measurement, instrument, [beam])
    rng = np.random.default_rng(20261206)
    pair = Pooled(
        time_edges_us=edges,
        open_counts=rng.poisson(np.asarray(expected.open[0])).astype(float),
        sample_counts=rng.poisson(np.asarray(expected.sample[0])).astype(float),
        charge_ratio=1.0,
        pixels=34000.0,
        chunks=("118", "7"),
    )
    return pair, truth, foil


def _calibration_case(monkeypatch):
    """The counts and the instrument of `_calibration_counts`, with the foil's evaluation read from the test file."""
    pair, truth, foil = _calibration_counts()
    monkeypatch.setattr(thermometry, "_foil", lambda material, thickness_mm, library: foil)
    monkeypatch.setattr(calibration_oracle, "_foil", lambda material, thickness_mm, library: foil)
    return pair, truth


class TestCalibrationParity:
    # Largest difference of a fitted quantity between two fits of one problem, in its own sd: 2 sqrt(2 x 1e-6),
    # the fit's stopping rule.
    FIT = 2.83e-3
    RULES = {"upper_energy_ev": 36.0, "read_upper_energy_ev": 16.5, "temperature_sd_k": 0.5}

    def _same(self, ours, theirs):
        """The checks that one calibration fit's result is the other's."""
        for name in ("converged", "unconverged", "usable", "on_bound", "pulled", "bins", "chunks", "instrument_names"):
            assert getattr(ours, name) == getattr(theirs, name), name
        assert list(ours.sd) == list(theirs.sd) and list(ours.values) == list(theirs.values)
        assert ours.temperature_k == theirs.temperature_k and ours.temperature_sd_k == theirs.temperature_sd_k
        assert ours.stated_densities == theirs.stated_densities
        sd = {name: value for name, value in theirs.sd.items() if value is not None}
        assert {name for name, value in ours.sd.items() if value is None} == set(theirs.sd) - set(sd)
        for name, value in theirs.values.items():
            assert abs(ours.values[name] - value) <= self.FIT * sd.get(name, 0.0) + 1e-12 * abs(value), name
        for mine, value in zip(ours.densities, theirs.densities, strict=True):
            assert abs(mine - value) <= self.FIT * sd["density[Ta-181]"]
        for name, value in sd.items():
            assert ours.sd[name] == pytest.approx(value, rel=1e-3), name
        for name in ("deviance", "density_pulls", "overdispersion", "predicted_open", "predicted_sample"):
            assert getattr(ours, name) == pytest.approx(getattr(theirs, name), rel=1e-6, abs=1e-9), name
        assert ours.instrument_covariance == pytest.approx(theirs.instrument_covariance, rel=1e-3, abs=1e-12)
        mine, own = ours.defaults, theirs.defaults
        assert list(mine) == list(own)
        for name, value in own.items():
            if name in ("aligned_start", "free_fit"):
                assert list(mine[name]) == list(value), name
                assert [type(v) for v in mine[name].values()] == [type(v) for v in value.values()], name
                assert mine[name] == pytest.approx(value, rel=1e-9), name
            else:
                assert mine[name] == value and type(mine[name]) is type(value), name

    def test_the_core_calibrates_as_the_reference_does(self, monkeypatch):
        pair, truth = _calibration_case(monkeypatch)
        native, given = thermometry._native._calibrate_pooled, []
        monkeypatch.setattr(thermometry._native, "_calibrate_pooled", lambda *args: given.append(native(*args)) or given[-1])
        ours = thermometry.calibrate_pooled(pair, "Ta", 0.127, 300.0, **self.RULES)
        theirs = calibration_oracle.calibrate_pooled(pair, "Ta", 0.127, 300.0, **self.RULES)
        assert ours.usable and theirs.usable and len(theirs.gap_trials) >= 3
        # The core names every field of a calibration but the three the wrapper holds, and every field of a reading.
        names = {field.name for field in dataclasses.fields(FoilCalibration)} - {"isotopes", "lattice", "region"}
        assert set(given[0]) == set(given[0]["nearby"]) == names
        assert set(given[0]["reference"]) == {field.name for field in dataclasses.fields(Reading)}
        self._same(ours, theirs)
        self._same(ours.nearby, theirs.nearby)
        for name, value in truth.items():
            assert abs(ours.values[name] - value) <= 5.0 * ours.sd[name], name
        # The same flight paths are tried, and the reference reads the same gap at each.
        assert len(ours.gap_trials) == len(theirs.gap_trials)
        for (length, gap, sd), (their_length, their_gap, their_sd) in zip(ours.gap_trials, theirs.gap_trials):
            assert length == pytest.approx(their_length, rel=1e-12)
            assert abs(gap - their_gap) <= 2 * self.FIT * their_sd and sd == pytest.approx(their_sd, rel=1e-3)
        assert ours.values["flight_path_m"] == pytest.approx(theirs.values["flight_path_m"], rel=1e-12)
        assert ours.nearby.values["flight_path_m"] == pytest.approx(theirs.nearby.values["flight_path_m"], rel=1e-12)
        assert abs(ours.gap_k - theirs.gap_k) <= 2 * self.FIT * theirs.reference.sigma_k
        assert (ours.gap_line is None) == (theirs.gap_line is None)
        if theirs.gap_line is not None:
            assert list(ours.gap_line) == list(theirs.gap_line)
            assert ours.gap_line["trials"] == theirs.gap_line["trials"]
            for name in ("slope_k_per_m", "root_m"):
                assert ours.gap_line[name] == pytest.approx(theirs.gap_line[name], rel=1e-3), name
            for quantiles, reference in TestZeroGap.QUANTILES:
                assert thermometry._curved(ours.gap_line, quantiles) == calibration_oracle._curved(theirs.gap_line, reference)
        mine, reference = ours.reference, theirs.reference
        assert ours.bins == 174 and mine.converged and mine.bins == reference.bins == 103 and mine.region is None
        within_fit = ("temperature_k", "density_prior_temperature_k")
        sigmas = ("sigma_k", "sigma_fit_k")
        for field in dataclasses.fields(Reading):
            got, value = getattr(mine, field.name), getattr(reference, field.name)
            if field.name in within_fit:
                assert abs(got - value) <= self.FIT * reference.sigma_k, field.name
            elif field.name in sigmas:
                assert got == pytest.approx(value, rel=1e-3), field.name
            elif isinstance(value, (float, np.ndarray)) or (isinstance(value, tuple) and value and isinstance(value[0], float)):
                assert got == pytest.approx(value, rel=1e-6, abs=1e-9), field.name
            else:
                assert got == value, field.name

        # A reading takes the calibration's instrument covariance, its nearby trial and the flight path's sd.
        taken = {}
        monkeypatch.setattr(thermometry, "_evaluations", lambda calibration: [(True, "text")])
        monkeypatch.setattr(
            thermometry._native,
            "_read_pooled",
            lambda held, pair, evaluations, covariance, nearby: taken.update(held=held, covariance=covariance, nearby=nearby)
            or TestReading._fields(),
        )
        thermometry.read_pooled(ours, pair)
        assert taken["held"]["values"] == ours.values and taken["held"]["unusable"] is None
        assert taken["held"]["read_upper_energy_ev"] == 16.5 and taken["held"]["window_flight_path_m"] == thermometry.FLIGHT_PATH_M
        assert taken["covariance"][0] == list(ours.instrument_names) == ["t0_us", "alpha0", "beta0", "r", "fwhm_squared_us2"]
        assert np.array_equal(taken["covariance"][1], ours.instrument_covariance)
        there, sd_m = taken["nearby"]
        assert there["values"] == ours.nearby.values and sd_m == ours.sd["flight_path_m"] > 0


def _write_logs(path, logs, duration_s=100.0):
    """Write a NeXus file that holds each log of `logs`, a name with its times in s and its values."""
    import h5py

    with h5py.File(path, "w") as file:
        entry = file.create_group("entry")
        entry.create_dataset("duration", data=duration_s)
        das = entry.create_group("DASlogs")
        for name, (times, values) in logs.items():
            log = das.create_group(name)
            log.create_dataset("time", data=np.asarray(times, dtype=float))
            log.create_dataset("value", data=np.asarray(values, dtype=float))


def _charge(values, start=0.0):
    """A proton-charge log of one entry per pulse at 60 Hz."""
    return {
        "proton_charge": (np.arange(len(values)) / 60.0, values),
        "BL10:Det:PIXELMAN:ACQ:ACTIVE": ([0.0, start], [0.0, 1.0]),
        "BL10:Det:PIXELMAN:ACQ:NUM": ([start], [1.0]),
    }


class TestRawRunParity:
    @staticmethod
    def _outcome(call, *args, **kwargs):
        try:
            return call(*args, **kwargs)
        except Exception as refusal:
            return type(refusal).__name__, str(refusal)

    def test_the_core_pools_raw_runs_and_refuses_them_as_the_reference_does(self, tmp_path, monkeypatch):
        pytest.importorskip("h5py")
        rng = np.random.default_rng(20261205)
        mask = np.ones((6, 6), dtype=bool)
        mask[0, :] = False

        def run(name, frames=None, triggers=1000, charge=None, logs=None, starts_s=None, start=0.0):
            folder, log = tmp_path / name, tmp_path / f"{name}.nxs.h5"
            if frames is not None:
                _write_tpx1_run(folder, frames, triggers=triggers, starts_s=starts_s)
            if logs is not None or charge is not None:
                _write_logs(log, logs if logs is not None else _charge(charge, start))
            return str(folder), str(log)

        def frames(shape=(4, 6, 6)):
            # One count a pixel: a pixel without counts is a bad one, and one count is 0.04 of the fewest triggers.
            counts = np.zeros(shape, dtype=int)
            rows, columns = np.indices(shape[1:])
            counts[rng.integers(0, shape[0], shape[1:]), rows, columns] = 1
            return counts

        def charged(entries, with_charge):
            # Charges that no sum order adds alike, and entries without beam after them.
            return np.r_[rng.uniform(1.0, 3.0e7, with_charge), np.zeros(entries - with_charge)]

        good = run("open", frames(), charge=charged(1100, 1100), start=100 / 60)
        backwards = {"proton_charge": (np.r_[np.arange(999) / 60.0, 0.0], charged(1000, 1000))}
        cases = {
            # Sums of 25, 129, 1000 and 60001 charges: in one block of 8 and its rest, past a run of 128, and halved.
            **{f"{n} pulses": run(f"s{n}", frames(), triggers=n, charge=charged(n + 5, n + 5), start=5 / 60) for n in (25, 129, 1000, 60001)},
            "a negative charge": run("negative", frames(), charge=np.r_[charged(999, 999), -1.0]),
            "no charge": run("none", frames(), charge=np.zeros(1000)),
            "fewer entries than triggers": run("few", frames(), charge=charged(900, 900)),
            "more pulses than triggers": run("many", frames(), charge=charged(1001, 1001)),
            "a time that goes back": run("back", frames(), logs=backwards),
            "no charge log": run("unlogged", frames(), logs={"other": ([0.0], [1.0])}),
            "no log file": run("unwritten", frames()),
            "no frames": run("frameless", charge=charged(1000, 1000)),
            "other pixels": run("wide", frames((4, 6, 7)), charge=charged(1000, 1000)),
            "other bins": run("late", frames(), charge=charged(1000, 1000), starts_s=[2e-6 * (k + 1) for k in range(4)]),
        }
        pooled, refusals = 0, set()
        for label, sample in cases.items():
            for region in (mask, np.ones((5, 6), dtype=bool), np.zeros((6, 6), dtype=bool)) if label == "1000 pulses" else (mask,):
                ours = self._outcome(thermometry.pool, sample, good, region)
                theirs = self._outcome(workflow_oracle.pool, sample, good, region)
                if isinstance(theirs[0], str):
                    assert ours == theirs, label
                    # What the file system and the HDF5 library say of a missing file is theirs to word.
                    refusals.add(re.sub(r": (H\w+\(\)|No such file).*$", "", re.sub(str(tmp_path) + r"/|\d+", "", theirs[1])))
                    continue
                pooled += 1
                assert ours[1] is None and theirs[1] is None, label
                for name in ("time_edges_us", "open_counts", "sample_counts", "charge_ratio", "pixels"):
                    mine, reference = (np.asarray(getattr(each[0], name), dtype=np.float64) for each in (ours, theirs))
                    assert mine.shape == reference.shape and mine.tobytes() == reference.tobytes(), (label, name)
                for name in ("open_live", "sample_live"):
                    # The log of the first-hit share comes from two libraries.
                    assert getattr(ours[0], name) == pytest.approx(getattr(theirs[0], name), rel=1e-15), (label, name)
                assert ours[0].chunks == theirs[0].chunks == ("114", "114"), label
        # A folder that holds a chunk twice warns when its run is loaded. The warning outlives a later refusal, and
        # one raised as an error ends the call where the reference ends it.
        twice = run("twice", frames(), charge=charged(1100, 1100), start=100 / 60)
        for file in list((tmp_path / "twice").iterdir()):
            shutil.copy(file, file.with_name(file.name.replace("_114_", "_115_")))

        def warned(call, *args, **kwargs):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                outcome = self._outcome(call, *args, **kwargs)
            refusal = outcome if isinstance(outcome[0], str) else None
            return [(w.category.__name__, str(w.message)) for w in caught], refusal, [w.filename for w in caught]

        for label, open_beam in (("pooled", good), ("refused", cases["other pixels"])):
            ours, theirs = (warned(pool, twice, open_beam, mask) for pool in (thermometry.pool, workflow_oracle.pool))
            assert ours[1] == theirs[1] and (ours[1] is None) == (label == "pooled")
            assert ours[0][:1] == theirs[0] and len(ours[0]) == 3
            for (category, message), (folder, log) in zip(ours[0][1:], (twice, open_beam), strict=True):
                assert category == "UserWarning" and message.startswith(f"{log}, frames {folder}: Up to 999 exposed pulses")
                assert re.search(r"The fit uses 1000 beam pulses and the window charge of [\d.]+; beam pulses lie in \[1, 1000\]", message)
            assert 'chunks ["115"] hold the same frames' in ours[0][0][1], ours
            # The workflow's warning names its caller's file; the reference names the module that loads the run.
            assert ours[2] == [__file__] * 3 and theirs[2] != [__file__], (ours[2], theirs[2])
        # An evaluation with a range that is not evaluated warns when it is fetched, before a fit.
        cache = tmp_path / "endf" / "JENDL-5"
        cache.mkdir(parents=True)
        shutil.copy(Path(__file__).parent / "data" / "sammy-ta181" / "Ta-181-mf2.endf", cache / "Ta-181.endf")
        monkeypatch.setenv("NEREIDS_ENDF_CACHE", str(tmp_path / "endf"))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            stopped = [self._outcome(pool, twice, good, mask) for pool in (thermometry.pool, workflow_oracle.pool)]
            warnings.filterwarnings("ignore", message=r".*, frames .*: Up to 999 exposed pulses")
            unevaluated = [
                self._outcome(calibrate, good, good, "Ta", 0.127, 300.0, region=mask, temperature_sd_k=0.4)
                for calibrate in (thermometry.calibrate, workflow_oracle.calibrate)
            ]
        assert stopped[0] == stopped[1] and stopped[0][0] == "UserWarning", stopped
        assert unevaluated[0] == unevaluated[1] and unevaluated[0][0] == "UserWarning", unevaluated
        assert "1 of 2 resonance range(s) are parsed but NOT evaluated" in unevaluated[0][1], unevaluated
        # Not raised, that warning outlives the refusal of a window of too few bins, and names the caller's file.
        ours, theirs = (
            warned(calibrate, good, good, "Ta", 0.127, 300.0, region=mask, temperature_sd_k=0.4)
            for calibrate in (thermometry.calibrate, workflow_oracle.calibrate)
        )
        assert ours[1] == theirs[1] and ours[1] is not None
        first, second = ours[0][:2]
        assert first == second and first[0] == "UserWarning"
        assert re.search(r"The fit uses 1000 beam pulses and the window charge of [\d.]+; beam pulses lie in \[1, 1000\]", first[1])
        assert ours[0][2:] == theirs[0] and len(theirs[0]) == 1 and "NOT evaluated" in theirs[0][0][1]
        assert ours[2] == [__file__] * 3 and theirs[2] != [__file__]
        # The runs of the open beam, in the other order, are refused alike.
        assert self._outcome(thermometry.pool, good, cases["no log file"], mask) == self._outcome(
            workflow_oracle.pool, good, cases["no log file"], mask
        )
        assert pooled == 5 and refusals == {
            "File not found: frameless",
            "the exposure cannot be placed in unwritten.nxs.h: cannot read proton_charge: File not found: unwritten.nxs.h",
            "the exposure cannot be placed in unlogged.nxs.h: cannot read proton_charge: Invalid parameter: Missing /entry/DASlogs/proton_charge group",
            "the exposure cannot be placed in back.nxs.h: lost  corrupt proton-charge entries",
            "the exposure cannot be placed in few.nxs.h: the window holds  proton-charge entries for  camera triggers in few",
            "the exposure cannot be placed in negative.nxs.h: a proton charge is negative or not finite",
            "no pixel is left in the region",
            "the exposure cannot be placed in none.nxs.h: the log holds no proton charge",
            "region is (, ) and the detector (, )",
            "the sample and open-beam runs do not share time bins and pixels",
        }, "\n".join(sorted(refusals))

        # Foil thermocouples that cannot give the reference sd, or disagree with its temperature, are refused before the frames.
        pvs = thermometry.FOIL_THERMOCOUPLES
        steady = {pv: ([0.0], [26.5 + 0.1 * k]) for k, pv in enumerate(pvs)}
        unread = {
            "no thermocouple log": {pv: steady[pv] for pv in pvs[:2]},
            "a log that starts late": {**steady, pvs[1]: ([3.0], [26.6])},
            "a log that goes back": {**steady, pvs[2]: ([0.0, 5.0, 4.0], [26.0, 27.0, 28.0])},
            "placeholder logs": {pv: ([0.0], [2147483648.0]) for pv in pvs},
            "logs that read 10 K hot": {pv: ([0.0], [36.5 + 0.1 * k]) for k, pv in enumerate(pvs)},
        }
        texts = []
        other_way = "pass temperature_sd_k if the reference temperature was measured another way"
        for label, logs in unread.items():
            reference = run(label.replace(" ", "_"), logs={**_charge(charged(1000, 1000)), **logs})
            call = (reference, good, "Ta", 0.127, 300.0)
            ours, theirs = (self._outcome(calibrate, *call, region=mask) for calibrate in (thermometry.calibrate, workflow_oracle.calibrate))
            assert ours == theirs and ours[0] == "ValueError", label
            texts.append(re.sub(r"^.*TC\dUser", "", ours[1]))
        assert texts == [
            "; pass temperature_sd_k",
            f" of {tmp_path}/a_log_that_starts_late.nxs.h5 starts 3 s after the run, so its mean misses the start; pass temperature_sd_k",
            f" of {tmp_path}/a_log_that_goes_back.nxs.h5 is empty or corrupt",
            f" of {tmp_path}/placeholder_logs.nxs.h5 reads 2147483648 °C over the run, outside the -270 to 2500 °C that"
            f" any thermocouple reads, so it holds no reading; {other_way}",
            f"the foil thermocouples of {tmp_path}/logs_that_read_10_K_hot.nxs.h5 read 309.80 K over the run and the"
            f" given reference temperature is 300 K, more than their tolerance of 2.50 K apart; give the temperature"
            f" they read, or {other_way}",
        ]

    def test_the_core_calibrates_and_reads_raw_runs_as_the_reference_does(self, tmp_path, monkeypatch):
        pytest.importorskip("h5py")
        pair, truth, _ = _calibration_counts()
        rng = np.random.default_rng(20261207)
        # The evaluation is read from the cache, which holds the test file as the library's Ta-181.
        cache = tmp_path / "endf" / "JENDL-5"
        cache.mkdir(parents=True)
        shutil.copy(ENDF_FILE, cache / "Ta-181.endf")
        monkeypatch.setenv("NEREIDS_ENDF_CACHE", str(tmp_path / "endf"))
        # A tenth of each bin's counts is shared among 6400 pixels. Over the run a pixel then counts on about 1 % of
        # its 1,000,000 triggers, so that few of its triggers are taken by an earlier bin's count.
        share = np.full(6400, 1 / 6400)
        starts_s = [1e-6 * float(edge) for edge in pair.time_edges_us[:-1]]
        charge = rng.uniform(1.0, 3.0e7, 1_000_000)
        thermocouples = {pv: ([0.0, 40.0], [26.4 + 0.2 * k, 26.6 + 0.1 * k]) for k, pv in enumerate(thermometry.FOIL_THERMOCOUPLES)}
        runs = []
        for name, counts, logs in (("reference", pair.sample_counts, thermocouples), ("open", pair.open_counts, {})):
            thinned = rng.binomial(counts.astype(np.int64), 0.1)
            frames = np.stack([rng.multinomial(total, share).reshape(80, 80) for total in thinned])
            _write_tpx1_run(tmp_path / name, frames, triggers=1_000_000, starts_s=starts_s)
            _write_logs(tmp_path / f"{name}.nxs.h5", {**_charge(charge), **logs})
            runs.append((str(tmp_path / name), str(tmp_path / f"{name}.nxs.h5")))
        mask = np.ones((80, 80), dtype=bool)
        ours = thermometry.calibrate(*runs, "Ta", 0.127, 300.0, region=mask)
        theirs = workflow_oracle.calibrate(*runs, "Ta", 0.127, 300.0, region=mask)
        assert ours.usable and theirs.usable, (ours.unconverged, theirs.unconverged, ours.on_bound)
        # Over the 100 s run the four thermocouples' means are 26.52, 26.66, 26.80 and 26.94.
        assert ours.temperature_sd_k == theirs.temperature_sd_k == pytest.approx(np.std([26.52, 26.66, 26.8, 26.94], ddof=1))
        assert ours.region is None and theirs.region is None and ours.chunks == ("114", "114")
        same = TestCalibrationParity()._same
        same(ours, theirs)
        same(ours.nearby, theirs.nearby)
        assert len(ours.gap_trials) == len(theirs.gap_trials) >= 3
        assert ours.values["flight_path_m"] == pytest.approx(theirs.values["flight_path_m"], rel=1e-12)
        assert type(ours.isotopes[0]) is type(theirs.isotopes[0]) and ours.lattice is not None
        for name, value in truth.items():
            assert abs(ours.values[name] - value) <= 5.0 * ours.sd[name], name

        mine = thermometry.read_temperature(ours, *runs, region=mask)
        reference = workflow_oracle.read_temperature(theirs, *runs, region=mask)
        assert mine.converged and reference.converged and mine.region is None and mine.region_shift is None
        fit = TestCalibrationParity.FIT
        for field in dataclasses.fields(Reading):
            got, value = getattr(mine, field.name), getattr(reference, field.name)
            if field.name in ("temperature_k", "density_prior_temperature_k"):
                assert abs(got - value) <= 2 * fit * reference.sigma_k, field.name
            elif field.name.startswith("sigma_") or field.name == "slope_k_per_m":
                assert got == pytest.approx(value, rel=2e-2), field.name
            elif isinstance(value, (float, np.ndarray)) or (isinstance(value, tuple) and value and isinstance(value[0], float)):
                assert got == pytest.approx(value, rel=1e-6, abs=1e-9), field.name
            else:
                assert got == value, field.name
        assert abs(mine.temperature_k - 300.0) <= 5.0 * mine.sigma_k and mine.nuclear_data_included

        # From raw runs too, a pulled density is warned of before a refused read at the nearby flight path.
        seen = []
        for read, calibration in ((thermometry.read_temperature, ours), (workflow_oracle.read_temperature, theirs)):
            nowhere = dataclasses.replace(calibration.nearby, usable=False)
            lean = (0.8 * calibration.stated_densities[0],)
            off = dataclasses.replace(calibration, stated_densities=lean, instrument_covariance=None, nearby=nowhere)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with pytest.raises(ValueError) as refused:
                    read(off, *runs, region=mask)
            told = [(str(w.message), w.filename) for w in caught if w.category is UserWarning]
            if read is thermometry.read_temperature:
                for (message, filename), (folder, log) in zip(told[:2], runs, strict=True):
                    assert message.startswith(f"{log}, frames {folder}: Up to 999999 exposed pulses")
                    assert re.search(r"The fit uses 1000000 beam pulses and the window charge of [\d.]+; beam pulses lie in \[1, 1000000\]", message)
                    assert filename == __file__
                told = told[2:]
            seen.append(([text for text, _ in told], str(refused.value), told[0][1]))
        assert seen[0][:2] == seen[1][:2] and seen[0][2] == __file__
        (warned,) = seen[0][0]
        assert re.fullmatch(r"reading: the fitted density of Ta-181 is \+\d\.\d\d prior sd from its stated value", warned)

