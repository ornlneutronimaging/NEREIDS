"""Tests of the thermometry workflow's checks; no fit is run."""

import dataclasses
import math
import re
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from _fixtures import _refused, _write_tpx1_run

import nereids
from nereids import thermometry
from nereids.thermometry import FoilCalibration, Pooled
from oracle_thermometry import pooling as oracle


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


class TestChargeLog:
    @pytest.fixture
    def run(self, tmp_path):
        frames = np.ones((4, 2, 2), dtype=np.int16)
        _write_tpx1_run(tmp_path / "frames", frames, triggers=1000)
        return tmp_path / "frames"

    def _charge(self, monkeypatch, charge):
        log = SimpleNamespace(values=np.asarray(charge, dtype=float), n_dropped_corrupt=0)
        monkeypatch.setattr(nereids, "read_run_log", lambda path, pv: log)

    def test_the_beam_pulses_are_the_entries_with_charge(self, monkeypatch, run):
        for extra in (0, 120):
            self._charge(monkeypatch, np.r_[np.ones(900), np.zeros(100 + extra)])
            _, _, shutters, total, chunk = thermometry._load((str(run), "run.nxs.h5"))
            assert total == 900.0, extra
            assert chunk == "114"
            assert [s[2] for s in shutters] == [900.0]

    def test_a_run_whose_exposure_cannot_be_read_is_refused(self, monkeypatch, run):
        for values, dropped, message in (
            ([2.0, -1.0], 0, "negative or not finite"),
            ([2.0, math.nan], 0, "negative or not finite"),
            ([2.0, 3.0], 4, "lost 4 corrupt"),
            ([], 0, "no proton charge"),
            ([0.0, 0.0], 0, "no proton charge"),
        ):
            log = SimpleNamespace(values=np.array(values, dtype=float), n_dropped_corrupt=dropped)
            with monkeypatch.context() as patch:
                patch.setattr(nereids, "read_run_log", lambda path, pv: log)
                patch.setattr(nereids, "load_fits_run", lambda *args, **kwargs: pytest.fail("the frames were read"))
                _refused(f"charge {values}, {dropped} dropped", lambda: thermometry._load(("frames", "run.nxs.h5")), match=message)
        for charge, message in (
            (np.ones(900), "900 proton-charge entries for 1000 camera triggers"),
            (np.ones(1001), "1001 charged pulses for 1000 camera triggers"),
        ):
            self._charge(monkeypatch, charge)
            _refused(f"{charge.size} entries", lambda: thermometry._load((str(run), "run.nxs.h5")), match=message)
        log = SimpleNamespace(values=np.array([2.0, 3.0]), n_dropped_corrupt=0)
        monkeypatch.setattr(nereids, "read_run_log", lambda path, pv: log)
        monkeypatch.setattr(nereids, "fits_run_chunks", lambda folder: [])
        monkeypatch.setattr(nereids, "load_fits_run", lambda *args, **kwargs: pytest.fail("the frames were read"))
        _refused("no frames", lambda: thermometry._load(("empty_folder", "run.nxs.h5")), match="empty_folder holds no FITS frames")


class TestPooling:
    def _pair(self):
        rng = np.random.default_rng(11)
        shape = (6, 5, 7)
        bad = np.zeros(shape[1:], dtype=bool)
        bad[2, 3] = True
        edges = 100.0 + 10.0 * np.arange(shape[0] + 1)
        shutter = [(float(edges[0]), float(edges[-1]), 5000.0)]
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
        assert thermometry._pooled(pair, corners).pixels == 2
        assert np.array_equal(pair.sample_counts, before[0])
        assert np.array_equal(pair.open_counts, before[1])

    def _first_hit_pair(self, arrivals_per_trigger, triggers=500.0, shape=(6, 3, 4)):
        # Each pixel records only its first arrival of a trigger, the same mean arrivals in every bin.
        bins = np.arange(shape[0])
        recorded = triggers * np.exp(-arrivals_per_trigger * bins) * -np.expm1(-arrivals_per_trigger)
        counts = np.broadcast_to(recorded[:, None, None], shape).copy()
        edges = 100.0 + 10.0 * np.arange(shape[0] + 1)
        shutter = [(float(edges[0]), float(edges[-1]), triggers)]
        return thermometry._Pair(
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
        pooled = thermometry._pooled(pair, np.ones((3, 4), dtype=bool))
        arrivals = pooled.pixels * 500.0 * 0.02
        assert pooled.open_counts == pytest.approx(arrivals * pooled.open_live, rel=1e-12)
        assert pooled.sample_counts == pytest.approx(arrivals * pooled.sample_live, rel=1e-12)

        # Pixels of different rates pool their own first-hit losses.
        pair = self._first_hit_pair(0.01, shape=(6, 1, 2))
        busy = self._first_hit_pair(0.04, shape=(6, 1, 2))
        pair.sample_counts[:, 0, 1] = busy.sample_counts[:, 0, 1]
        pair.open_counts[:, 0, 1] = busy.open_counts[:, 0, 1]
        pooled = thermometry._pooled(pair, np.ones((1, 2), dtype=bool))
        # Each pixel receives 500 λ arrivals in every bin, live or not.
        assert pooled.open_counts == pytest.approx(500.0 * (0.01 + 0.04) * pooled.open_live, rel=1e-12)

        # Pixels whose live fractions and rates both differ pool to counts over arrivals.
        rates = np.array([[0.002, 0.007, 0.012], [0.02, 0.03, 0.045]])
        pair = self._first_hit_pair(0.0, shape=(8, 2, 3))
        for counts, scale in ((pair.sample_counts, 0.6), (pair.open_counts, 1.0)):
            for (row, col), rate in np.ndenumerate(rates):
                counts[:, row, col] = self._first_hit_pair(scale * rate, shape=(8, 1, 1)).open_counts[:, 0, 0]
        pooled = thermometry._pooled(pair, np.ones((2, 3), dtype=bool))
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
        pooled = thermometry._pooled(pair, np.ones((3, 4), dtype=bool))
        assert pooled.open_counts == pytest.approx(pooled.pixels * 500.0 * 0.02 * pooled.open_live, rel=1e-12)

    def test_a_region_that_cannot_be_pooled_is_refused(self):
        pair = self._first_hit_pair(2.0 * thermometry.MAX_ARRIVALS_PER_TRIGGER)
        _refused("busy region", lambda: thermometry._pooled(pair, np.ones((3, 4), dtype=bool)), match="first-hit")

        pair = self._first_hit_pair(0.001, shape=(6, 4, 5))
        hot = self._first_hit_pair(2.0, shape=(6, 4, 5))
        for counts, busy in ((pair.sample_counts, hot.sample_counts), (pair.open_counts, hot.open_counts)):
            counts[:, 0, 0] = busy[:, 0, 0]
        # The region's mean hit fraction in the first bin reads about 0.045 arrivals per trigger, inside the limit.
        mean_q = pair.sample_counts[0].mean() / 500.0
        assert -math.log1p(-mean_q) < thermometry.MAX_ARRIVALS_PER_TRIGGER
        _refused(
            "one busy pixel",
            lambda: thermometry._pooled(pair, np.ones((4, 5), dtype=bool)),
            match=r"pixel 0 of the region holds 2 mean arrivals per trigger in bin \d.*first-hit",
        )

        pair = self._pair()
        _refused("another shape", lambda: thermometry._pooled(pair, np.ones((5, 6), dtype=bool)), match="region is")
        _refused("no pixel", lambda: thermometry._pooled(pair, pair.bad), match="no pixel is left")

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

        def same(label, pair, mask, tied=False):
            ours, theirs = outcome(thermometry._pooled, pair, mask), outcome(oracle._pooled, pair, mask)
            if isinstance(ours, tuple) or isinstance(theirs, tuple):
                if tied:
                    # Equal arrivals in every bin: the last digit of each decides the bin named.
                    ours, theirs = (tuple(re.sub(r"in bin \d+", "in bin", part) for part in each) for each in (ours, theirs))
                assert ours == theirs, label
                return 0
            for name in ("time_edges_us", "open_counts", "sample_counts", "charge_ratio", "pixels"):
                assert bits(getattr(ours, name)) == bits(getattr(theirs, name)), f"{label}: {name}"
            assert ours.chunks == theirs.chunks, label
            steps = 0
            for name in ("open_live", "sample_live"):
                mine, reference = (np.asarray(getattr(each, name), dtype=np.float64) for each in (ours, theirs))
                assert mine.shape == reference.shape, f"{label}: {name}"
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
        fractions = thermometry._Pair(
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
        same("one pixel busy in one bin", busy, np.ones((3, 4), dtype=bool))
        same("a busy region", self._first_hit_pair(0.1), np.ones((3, 4), dtype=bool), tied=True)
        # Two shutters of one bin each give one pixel the same arrivals twice: the first bin is named.
        twice = thermometry._Pair(
            sample_counts=np.full((2, 1, 1), 10.0),
            open_counts=np.full((2, 1, 1), 10.0),
            time_edges_us=np.array([100.0, 110.0, 120.0]),
            sample_shutters=[(100.0, 110.0, 100.0), (110.0, 120.0, 100.0)],
            open_shutters=[(100.0, 110.0, 100.0), (110.0, 120.0, 100.0)],
            charge_ratio=1.0,
            bad=np.zeros((1, 1), dtype=bool),
            chunks=("1", "2"),
        )
        same("equal arrivals in two bins", twice, np.ones((1, 1), dtype=bool))
        with pytest.raises(ValueError, match="pixel 0 of the region holds 0.105 mean arrivals per trigger in bin 0, "):
            thermometry._pooled(twice, np.ones((1, 1), dtype=bool))
        same("another shape", pair, np.ones((5, 6), dtype=bool))
        same("no mask", pair, None)
        same("counts that are not float64", dataclasses.replace(pair, sample_counts=pair.sample_counts.astype(np.float32)), mask)
        same("a mask of one dimension", pair, np.ones(5, dtype=bool))
        same("no pixel", pair, pair.bad)
        full = self._pair()
        full.open_counts[:, 1, 3] = 2000.0
        same("counts that reach the triggers", full, mask)
        full.open_counts[2, 1, 3] = -1.0
        same("a negative count", full, mask)
        for label, shutter in (
            ("a bin outside the shutter", [(100.0, 140.0, 5000.0)]),
            ("shutters that overlap", [(100.0, 140.0, 5000.0), (130.0, 160.0, 5000.0)]),
            ("a shutter without triggers", [(100.0, 160.0, 0.0)]),
        ):
            same(label, dataclasses.replace(pair, sample_shutters=shutter), mask)
        same("too few edges", dataclasses.replace(pair, time_edges_us=pair.time_edges_us[:-1]), mask)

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
        result = thermometry.calibrate_pooled(_pair(), "Ta", 0.127, 300.0, flight_path_rule="fitted")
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
        centre = 7.0e-4 * thermometry._density_scale(("Ta-181",), 300.0)
        [(kind, (source, mean, sd))] = material["isotopes"]
        assert (kind, source) == ("resonances", "measured")
        assert (mean, sd) == pytest.approx((centre, thermometry.DENSITY_SD * centre), rel=1e-12)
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
        assert result.defaults["flight_path_rule"] == "fitted"
        assert (result.gap_k, result.gap_trials, result.reference) == (None, (), None)
        assert result.defaults["isotopes_left_out"] == ("Ta-180",)
        assert result.bins == len(result.predicted_open) == len(result.predicted_sample) == 392
        assert result.chunks is None

    def test_the_raw_call_passes_the_flight_path_and_keeps_the_chunks(self, fitted, foil, monkeypatch):
        pair = _pair(first_us=60.0, chunks=("118", "7"))
        monkeypatch.setattr(thermometry, "pool", lambda sample, open_beam, region: (pair, None))
        fitted["fits"] = [self._fit(0.5, 12.4), self._fit(0.4, 12.5)]
        result = thermometry.calibrate(
            ("frames", "log"),
            ("frames", "log"),
            "Ta",
            0.127,
            300.0,
            flight_path_m=12.5,
            flight_path_rule="fitted",
            temperature_sd_k=0.0,
        )
        first = next(call[2] for call in fitted["calls"] if call[0] == "Calibration")
        assert first["flight_path_m"] == ("fitted", 12.5)
        assert result.defaults["flight_path_start_m"] == 12.5
        assert result.chunks == ("118", "7")
        # The window is placed with the same flight path: 200 eV at 12.5 m is 63.9 us.
        assert result.bins == 396

    def test_only_the_zero_gap_rule_needs_bins_below_the_reading_energy(self, fitted, foil):
        short = _pair(bins=200)
        with pytest.raises(ValueError, match="below 44 eV"):
            thermometry.calibrate_pooled(short, "Ta", 0.127, 300.0)
        fitted["fits"] = [self._fit(1.02, 24.93), self._fit(0.99, 24.98)]
        assert thermometry.calibrate_pooled(short, "Ta", 0.127, 300.0, flight_path_rule="fitted").usable

    def test_r_on_a_bound_drops_the_storage_term_where_that_fits_as_well_and_is_not_usable_otherwise(self, fitted, foil):
        on_bound = [False] * 8
        on_bound[6] = True

        def counted(fit, half_deviances, weights=(1.0, 1.0)):
            fit.regions[0].likelihood_weights = list(weights)
            fit.deviance = sum(w * d for w, d in zip(weights, half_deviances))
            fit.half_deviances = lambda other: [tuple(half_deviances)]
            return fit

        full = counted(self._fit(0.99, 24.98, on_bound), (190.0, 200.0))
        full.r = 0.0
        prompt = counted(self._fit(0.99, 24.98, (False,) * 6), (190.0, 202.0))
        prompt.covariance = np.diag([1e-12, 1e-8, 1e-4, 1e-6, 4e-4, 9e-4])
        prompt.r = 0.0
        fitted["fits"] = [self._fit(1.02, 24.93), full, prompt]
        result = thermometry.calibrate_pooled(_pair(), "Ta", 0.127, 300.0, flight_path_rule="fitted")
        held = [call[2] for call in fitted["calls"] if call[0] == "Pulse"][-1]
        assert (held["r"], held["beta0"]) == (("known", 0.0), ("known", thermometry.PULSE_START[1]))
        assert result.usable and result.on_bound == () and not result.defaults["storage_term"]
        assert result.values["r"] == 0.0 and "r" not in result.sd and "beta0" not in result.sd
        assert result.instrument_names == ("t0_us", "flight_path_m", "alpha0", "fwhm_squared_us2")
        # Over the threshold, also where the prompt fit's own larger dispersion would hide it.
        for half_deviances, weights in (((190.0, 202.5), (1.0, 1.0)), ((190.0, 220.0), (1.0, 1 / 1.1))):
            counted(prompt, half_deviances, weights)
            fitted["fits"] = [self._fit(1.02, 24.93), full, prompt]
            result = thermometry.calibrate_pooled(_pair(), "Ta", 0.127, 300.0, flight_path_rule="fitted")
            assert result.converged and not result.usable
            assert result.on_bound == ("r",) and result.defaults["storage_term"]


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


class TestZeroGapCalibration:
    """The default calibration holds L at the zero gap; the fits are replaced by ones prepared from L."""

    ROOT = 25.0103
    SD = 2.8

    @pytest.fixture
    def foil(self, monkeypatch):
        parts = {
            "isotopes": ("resonances",),
            "stated": (7.0e-4,),
            "names": ("Ta-181",),
            "left_out": (),
            "debye_k": 224.2,
            "lattice": "spectrum",
        }
        monkeypatch.setattr(thermometry, "_foil", lambda material, thickness_mm, library: parts)

    def _free(self, t0_us, flight_path_m):
        return TestCalibration._fit(None, t0_us, flight_path_m)

    def _trial(self, flight_path_m):
        return SimpleNamespace(
            converged=True,
            unconverged=None,
            covariance=np.diag([1e-12, 1e-8, 1e-4, 4e-4, 1e-6, 1e-4, 9e-4]),
            on_bound=[False] * 7,
            normalization=0.96,
            t0_us=0.95,
            flight_path_m=flight_path_m,
            alpha=[1.2, 0.0],
            beta=[0.051, 0.0],
            r=0.21,
            fwhm_squared_us2=0.6,
            deviance=395.0,
            regions=[
                SimpleNamespace(
                    densities=[7.0e-4], overdispersion=[1.0, 1.2], predicted_open=[1.0] * 392, predicted_sample=[1.0] * 392
                )
            ],
        )

    def _respond(self, fitted, reading_k):
        """Fits that depend on the calibration given; a reading at flight path L gives `reading_k(L)`."""
        log = {"trials": [], "reads": []}

        def respond(measurement, calibration):
            material = measurement[2]["regions"][0][2]["material"][2]
            settings = calibration[2]
            kind, length = settings["flight_path_m"]
            if material["temperature_k"][0] == "fitted":
                log["reads"].append((length, measurement[2]["time_edges_us"][0], material))
                fit = _fake_fit(variances=(1e-12, self.SD**2, 1e-8))
                fit.regions[0].temperature_k = reading_k(length)
                return fit
            if kind == "fitted":
                held = settings["pulse"][2]["alpha0"][0] == "known"
                return self._free(1.02, 24.93) if held else self._free(0.99, 24.98)
            log["trials"].append((settings, material))
            return self._trial(length)

        fitted["respond"] = respond
        return log

    def test_the_default_calibration_holds_the_flight_path_where_the_reference_reads_its_temperature(
        self, fitted, foil, monkeypatch
    ):
        log = self._respond(fitted, lambda length: 301.79 + 1000.0 * (length - self.ROOT))
        read, calls = thermometry._read, []

        def spy(calibration, pair, region, warn, *, nuclear, prior_k=None):
            reading = read(calibration, pair, region, warn, nuclear=nuclear, prior_k=prior_k)
            calls.append((calibration.values["flight_path_m"], prior_k, reading, calibration.defaults["isotopes"]))
            return reading

        monkeypatch.setattr(thermometry, "_read", spy)
        pair = _pair()
        result = thermometry.calibrate_pooled(pair, "Ta", 0.127, 301.79, temperature_sd_k=2.0)
        assert result.converged and result.usable and result.unconverged is None
        moved = [
            (length, reading.temperature_k)
            for length, prior_k, reading, isotopes in calls
            if prior_k is None
            and abs(thermometry._density_scale(isotopes, reading.temperature_k) / reading.density_prior_scale - 1)
            > thermometry.PRIOR_SCALE_TOLERANCE
        ]
        # The first trial reads tens of kelvin from the reference's temperature.
        assert moved
        again = [(length, prior_k) for length, prior_k, _, _ in calls if prior_k is not None]
        assert all(trial in again for trial in moved)
        assert result.defaults["flight_path_rule"] == "zero_gap"
        tolerance = thermometry.GAP_TOLERANCE * self.SD
        assert abs(result.values["flight_path_m"] - self.ROOT) <= tolerance / 1000.0
        assert abs(result.gap_k) <= tolerance
        line = result.gap_line
        root_sd, offset = (line["root_sd_m"], result.values["flight_path_m"] - line["root_m"]) if line else (0.0, 0.0)
        # Every slope the trials give is the line's 1000 K/m.
        expected = math.hypot(math.hypot(self.SD, 2.0) / 1000.0, root_sd, offset)
        assert result.sd["flight_path_m"] == pytest.approx(expected, rel=1e-6)
        assert result.temperature_sd_k == 2.0
        assert result.nearby.values["flight_path_m"] in [trial[0] for trial in result.gap_trials]
        assert result.nearby.values["flight_path_m"] != result.values["flight_path_m"]
        assert result.values["alpha0"] == 1.2 and result.values["t0_us"] == 0.95
        assert result.reference.temperature_k == pytest.approx(301.79 + result.gap_k)
        assert result.reference.sigma_k == self.SD
        assert result.gap_trials[0][0] == 24.98
        # A trial whose reading moves its density priors' scale is read again at the same flight path.
        reads = [read[0] for read in log["reads"]]
        assert [trial[0] for trial in result.gap_trials] == [L for k, L in enumerate(reads) if k == 0 or reads[k - 1] != L]
        for settings, material in log["trials"]:
            assert settings["flight_path_m"][0] == "known"
            assert settings["t0_us"] == ("fitted", 0.99)
            pulse = settings["pulse"][2]
            assert [pulse[name] for name in ("alpha0", "beta0", "r", "fwhm_squared_us2")] == [
                ("fitted", 0.7),
                ("fitted", 0.05),
                ("fitted", 0.2),
                ("fitted", 0.3),
            ]
            assert material["temperature_k"] == ("known", 301.79)
        read_start = thermometry._window(pair, thermometry.READ_UPPER_ENERGY_EV, 25.0).start
        assert {read[1] for read in log["reads"]} == {float(pair.time_edges_us[read_start])}
        assert result.bins == pair.time_edges_us.size - 1 - thermometry._window(pair, 200.0, 25.0).start
        assert result.defaults["read_upper_energy_ev"] == thermometry.READ_UPPER_ENERGY_EV

    def test_a_calibration_closed_on_the_gap_s_scatter_carries_its_line_in_the_flight_path_s_sd(self, fitted, foil):
        root = 25.000274

        def reading(length):
            # Every gap lies at least 0.35 K from 0, more than 0.1 of the reading's sd.
            return 301.79 + 820.0 * (length - root) + math.copysign(0.45, length - root) + 0.2 * math.sin(length * 7.3e4)

        self._respond(fitted, reading)
        result = thermometry.calibrate_pooled(_pair(), "Ta", 0.127, 301.79, temperature_sd_k=2.0)
        assert result.converged and result.usable
        assert abs(result.gap_k) > thermometry.GAP_TOLERANCE * self.SD
        line = result.gap_line
        assert line is not None and line["trials"] >= thermometry.GAP_NOISE_TRIALS and line["root_sd_m"] > 0
        assert abs(result.gap_k) <= thermometry.GAP_NOISE_FACTOR * line["noise_k"]
        every = thermometry._gap_line(list(result.gap_trials), result.values["flight_path_m"], math.inf)
        assert not thermometry._curved(line) and not thermometry._curved(every)
        # No parabola fits the trials beyond chance, so the slope line passes through every read trial.
        slope_line = thermometry._slope_line(list(result.gap_trials), result.values["flight_path_m"])
        assert slope_line == every
        offset = result.values["flight_path_m"] - every["root_m"]
        expected = math.hypot(math.hypot(self.SD, 2.0) / abs(every["slope_k_per_m"]), every["root_sd_m"], offset)
        assert result.sd["flight_path_m"] == pytest.approx(expected, rel=1e-9)

    def test_a_flight_path_sd_on_a_noisy_line_is_the_reading_sd_over_the_gap_s_slope(self, fitted, foil):
        errors = iter([0.0, 0.0, 0.3, -0.3, 0.0])
        self._respond(fitted, lambda length: 301.79 + 800.0 * (length - 24.970) + next(errors, 0.0))
        result = thermometry.calibrate_pooled(_pair(), "Ta", 0.127, 301.79, temperature_sd_k=0.0)
        assert result.converged and result.usable
        assert 0.8 * self.SD / 800.0 <= result.sd["flight_path_m"] <= 1.5 * self.SD / 800.0

    def test_the_calibration_and_a_reading_carry_the_flight_path_s_sd_through_their_own_slopes(self, fitted, foil):
        self._respond(fitted, lambda length: 301.79 + 1000.0 * (length - self.ROOT))
        trials = fitted["respond"]

        def moving(measurement, calibration_):
            fit = trials(measurement, calibration_)
            kind, length = calibration_[2]["flight_path_m"]
            if kind == "known" and measurement[2]["regions"][0][2]["material"][2]["temperature_k"][0] == "known":
                fit.alpha = [1.2 + 30.0 * (length - self.ROOT), 0.0]
            return fit

        fitted["respond"] = moving
        calibration = thermometry.calibrate_pooled(_pair(), "Ta", 0.127, 301.79, temperature_sd_k=2.0)
        sd_m = calibration.sd["flight_path_m"]
        assert calibration.sd["alpha0"] == pytest.approx(math.hypot(0.02, 30.0 * sd_m))
        assert calibration.sd["t0_us"] == pytest.approx(0.01)
        assert calibration.instrument_covariance[1, 1] == pytest.approx(4e-4)
        respond = fitted["respond"]

        def hotter(measurement, calibration_):
            fit = respond(measurement, calibration_)
            if measurement[2]["regions"][0][2]["material"][2]["temperature_k"][0] == "fitted":
                length = calibration_[2]["flight_path_m"][1]
                fit.regions[0].temperature_k = 700.0 + 2500.0 * (length - self.ROOT)
            return fit

        fitted["respond"] = hotter
        reading = thermometry.read_pooled(calibration, _pair())
        sd_m = calibration.sd["flight_path_m"]
        assert reading.slope_k_per_m == pytest.approx(2500.0)
        assert reading.sigma_flight_path_k == pytest.approx(2500.0 * sd_m)
        assert reading.sigma_fit_k == self.SD
        assert reading.sigma_k == pytest.approx(math.hypot(self.SD, 2500.0 * sd_m))

        def nearby_fails(measurement, calibration_):
            fit = hotter(measurement, calibration_)
            if calibration_[2]["flight_path_m"][1] == calibration.nearby.values["flight_path_m"]:
                fit.covariance = None
            return fit

        fitted["respond"] = nearby_fails
        with pytest.raises(ValueError, match="nearby flight path failed"):
            thermometry.read_pooled(calibration, _pair())

    def test_a_calibration_that_cannot_close_says_why(self, fitted, foil):
        # No flight path reads the reference at its temperature.
        self._respond(fitted, lambda length: 280.0)
        result = thermometry.calibrate_pooled(_pair(), "Ta", 0.127, 301.79)
        assert not result.converged and not result.usable
        assert "without a zero gap" in result.unconverged
        assert len(result.gap_trials) >= 2
        with pytest.raises(ValueError, match="did not converge"):
            thermometry.read_pooled(result, _pair())

        # A free fit that does not fix the instrument ends the calibration.
        self._respond(fitted, lambda length: 301.79)
        respond = fitted["respond"]

        def free_on_bound(measurement, calibration):
            fit = respond(measurement, calibration)
            if calibration[2]["flight_path_m"][0] == "fitted" and calibration[2]["pulse"][2]["alpha0"][0] == "fitted":
                fit.on_bound[6] = True
            return fit

        fitted["respond"] = free_on_bound
        result = thermometry.calibrate_pooled(_pair(), "Ta", 0.127, 301.79)
        assert not result.converged and not result.usable
        assert result.unconverged.startswith("the free fit does not fix the instrument") and "r" in result.on_bound
        assert result.gap_trials == ()

        # A reference reading without an sd ends the search as a failed trial.
        self._respond(fitted, lambda length: 301.79 + 1000.0 * (length - self.ROOT))
        respond = fitted["respond"]

        def no_sd(measurement, calibration):
            fit = respond(measurement, calibration)
            if measurement[2]["regions"][0][2]["material"][2]["temperature_k"][0] == "fitted":
                fit.covariance = None
            return fit

        fitted["respond"] = no_sd
        result = thermometry.calibrate_pooled(_pair(), "Ta", 0.127, 301.79)
        assert not result.converged
        assert "the reference reading failed" in result.unconverged and "no standard deviation" in result.unconverged
        assert len(result.gap_trials) > 2 and all(math.isnan(trial[1]) for trial in result.gap_trials)

        # A trial calibration that the fitter refuses is a failed trial.
        self._respond(fitted, lambda length: 301.79 + 1000.0 * (length - self.ROOT))
        respond = fitted["respond"]

        def refuse_held(measurement, calibration):
            if calibration[2]["flight_path_m"][0] == "known" and measurement[2]["regions"][0][2]["material"][2][
                "temperature_k"
            ][0] == "known":
                raise ValueError("the step limit")
            return respond(measurement, calibration)

        fitted["respond"] = refuse_held
        result = thermometry.calibrate_pooled(_pair(), "Ta", 0.127, 301.79)
        assert not result.converged and "the calibration failed: the step limit" in result.unconverged
        assert result.values["flight_path_m"] == 24.98

    def test_an_unknown_rule_or_reading_energy_is_refused(self, fitted, foil):
        with pytest.raises(ValueError, match="temperature's sd"):
            thermometry.calibrate_pooled(_pair(), "Ta", 0.127, 301.79, temperature_sd_k=-1.0)
        with pytest.raises(ValueError, match="flight_path_rule"):
            thermometry.calibrate_pooled(_pair(), "Ta", 0.127, 301.79, flight_path_rule="guessed")
        with pytest.raises(ValueError, match="fitted rule holds the reference temperature exact"):
            thermometry.calibrate_pooled(_pair(), "Ta", 0.127, 301.79, flight_path_rule="fitted", temperature_sd_k=2.0)
        for energy in (math.nan, 0.0, 250.0):
            for rule in thermometry.FLIGHT_PATH_RULES:
                with pytest.raises(ValueError, match="reading energy"):
                    thermometry.calibrate_pooled(
                        _pair(), "Ta", 0.127, 301.79, read_upper_energy_ev=energy, flight_path_rule=rule
                    )


class TestThermocouples:
    def _logs(self, monkeypatch, logs):
        def read_run_log(path, pv):
            if pv not in logs:
                raise ValueError(f"no PV {pv}")
            times, values = logs[pv]
            return SimpleNamespace(times=times, values=values, duration_s=10.0, n_dropped_corrupt=0)

        monkeypatch.setattr(thermometry.nereids, "read_run_log", read_run_log)

    def test_the_reference_sd_is_the_spread_of_the_foil_thermocouples_time_weighted_means(self, monkeypatch):
        pvs = thermometry.FOIL_THERMOCOUPLES
        # Over the 10 s run: 27 for 2 s then 29 for 8 s (28.6); 0 before the run counts for nothing (29.0);
        # 30 (30.0); 31 until 9 s, then 41 (32.0).
        logs = {pvs[0]: ([0.0, 2.0], [27.0, 29.0]), pvs[1]: ([-10.0, 0.0], [0.0, 29.0]), pvs[2]: ([0.0], [30.0])}
        logs[pvs[3]] = ([0.0, 9.0], [31.0, 41.0])
        self._logs(monkeypatch, logs)
        assert thermometry._thermocouple_sd("run.nxs.h5") == pytest.approx(np.std([28.6, 29.0, 30.0, 32.0], ddof=1))
        logs[pvs[2]] = ([-5.0], [30.0])
        assert thermometry._thermocouple_sd("run.nxs.h5") == pytest.approx(np.std([28.6, 29.0, 30.0, 32.0], ddof=1))
        for late in (3.0, 12.0):
            logs[pvs[2]] = ([late], [30.0])
            with pytest.raises(ValueError, match=f"TC2User of run.nxs.h5 starts {late:.3g} s after the run"):
                thermometry._thermocouple_sd("run.nxs.h5")
        del logs[pvs[2]]
        with pytest.raises(ValueError, match="no foil thermocouple log .*TC2User; pass temperature_sd_k"):
            thermometry._thermocouple_sd("run.nxs.h5")

    def test_the_raw_calibration_reads_the_spread_unless_it_is_given(self, monkeypatch):
        seen = {}
        monkeypatch.setattr(thermometry, "_thermocouple_sd", lambda log: seen.setdefault("log", log) and 0.4)
        monkeypatch.setattr(thermometry, "pool", lambda sample, open_beam, region: ("pair", None))
        monkeypatch.setattr(
            thermometry, "calibrate_pooled", lambda pair, *args, **kwargs: seen.setdefault("sd", kwargs["temperature_sd_k"])
        )
        thermometry.calibrate(("frames", "ref.nxs.h5"), ("open", "open.nxs.h5"), "Ta", 0.127, 301.79)
        assert seen == {"log": "ref.nxs.h5", "sd": 0.4}
        seen.clear()
        thermometry.calibrate(("frames", "ref.nxs.h5"), ("open", "open.nxs.h5"), "Ta", 0.127, 301.79, temperature_sd_k=1.5)
        assert seen == {"sd": 1.5}
        seen.clear()
        thermometry.calibrate(
            ("frames", "ref.nxs.h5"), ("open", "open.nxs.h5"), "Ta", 0.127, 301.79, flight_path_rule="fitted"
        )
        assert seen == {"sd": 0.0}


class TestReading:
    def test_the_reading_window_is_placed_by_its_own_upper_energy(self, fitted):
        pair = _pair()
        calibration = _calibration(defaults={**_calibration().defaults, "read_upper_energy_ev": 30.0})
        reading = thermometry.read_pooled(calibration, pair)
        assert reading.bins == pair.time_edges_us.size - 1 - thermometry._window(pair, 30.0, 25.0).start
        measurement = next(call for call in fitted["calls"] if call[0] == "Measurement")
        assert measurement[2]["time_edges_us"][0] == float(pair.time_edges_us[-reading.bins - 1])
        # A calibration that names no reading energy reads where it was fitted.
        defaults = {k: v for k, v in _calibration().defaults.items() if k != "read_upper_energy_ev"}
        older = thermometry.read_pooled(_calibration(defaults={**defaults, "upper_energy_ev": 100.0}), pair)
        assert older.bins == pair.time_edges_us.size - 1 - thermometry._window(pair, 100.0, 25.0).start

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

    def test_a_reading_carries_the_calibration_s_instrument_covariance(self, fitted):
        covariance = np.array([[0.04, 0.01], [0.01, 0.09]])
        calibration = _calibration(instrument_names=("t0_us", "alpha0"), instrument_covariance=covariance)
        calibration = dataclasses.replace(calibration, values={**calibration.values, "r": 0.5})
        held = calibration.values

        def linear(measurement, calibration_):
            fit = _fake_fit()
            t0 = calibration_[2]["t0_us"][1]
            alpha0 = calibration_[2]["pulse"][2]["alpha0"][1]
            fit.regions[0].temperature_k = 640.0 + 30.0 * (t0 - held["t0_us"]) + 50.0 * (alpha0 - held["alpha0"])
            return fit

        fitted["respond"] = linear
        reading = thermometry.read_pooled(calibration, _pair())
        slopes = np.array([30.0, 50.0])
        expected = math.sqrt(slopes @ covariance @ slopes)
        assert reading.temperature_k == 640.0
        assert reading.sigma_instrument_k == pytest.approx(expected, rel=1e-9)
        assert reading.sigma_k == pytest.approx(math.hypot(2.0, expected), rel=1e-9)
        assert reading.sigma_fit_k == 2.0

    def test_the_reading_names_the_fit_s_quantities_in_its_order(self, fitted):
        reading = thermometry.read_pooled(_calibration(), _pair())
        assert reading.converged and reading.on_bound == ()
        assert reading.temperature_k == 640.0
        assert reading.sigma_k == 2.0
        assert reading.sigma_fit_k == 2.0 and reading.sigma_flight_path_k is None
        assert reading.normalization == 0.98
        centre = 7.0e-4 * thermometry._density_scale(("Ta-181",), 640.0)
        assert reading.density_pulls == pytest.approx(((7.1e-4 - centre) / (0.05 * centre),))
        materials = [call for call in fitted["calls"] if call[0] == "Material"]
        assert materials[0][2]["temperature_k"] == ("fitted", 300.0)
        first = 7.0e-4 * thermometry._density_scale(("Ta-181",), 300.0)
        assert materials[0][2]["isotopes"] == [("resonances", ("measured", first, 0.05 * first))]
        assert materials[-1][2]["isotopes"] == [("resonances", ("measured", centre, 0.05 * centre))]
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

    def test_a_fit_without_an_sd_for_the_temperature_or_of_another_shape_is_refused(self, fitted):
        for fit in (
            _fake_fit(variances=None),
            _fake_fit(variances=(1e-12, math.nan, 1e-8)),
            _fake_fit(variances=(1e-12, 0.0, 1e-8)),
            _fake_fit(on_bound=(False, True, False)),
        ):
            fitted["fit"] = fit
            with pytest.raises(ValueError, match="no standard deviation"):
                thermometry.read_pooled(_calibration(), _pair())
        fitted["fit"] = _fake_fit(variances=(1.0, 1.0), on_bound=(False, False))
        with pytest.raises(RuntimeError, match="2 fitted quantities and the workflow names 3"):
            thermometry.read_pooled(_calibration(), _pair())
        fitted["fit"] = _fake_fit(variances=(1.0, 1.0))
        with pytest.raises(RuntimeError, match="covariance"):
            thermometry.read_pooled(_calibration(), _pair())

    def test_a_fit_that_did_not_converge_is_returned_as_such(self, fitted):
        fitted["fit"] = _fake_fit(converged=False, variances=None)
        reading = thermometry.read_pooled(_calibration(), _pair())
        assert not reading.converged
        assert reading.unconverged == "the step limit"
        assert math.isnan(reading.sigma_k)

    def test_a_density_far_from_its_stated_value_warns(self, fitted):
        fitted["fit"].regions[0].densities = [7.0e-4 * thermometry._density_scale(("Ta-181",), 640.0) * (1 + 4 * 0.05)]
        with pytest.warns(UserWarning, match=r"Ta-181 is \+4.00 prior sd"):
            reading = thermometry.read_pooled(_calibration(), _pair())
        assert reading.pulled == ("Ta-181",)

    def test_a_reading_without_a_file_32_says_its_sd_leaves_the_nuclear_data_out(self, fitted):
        reading = thermometry.read_pooled(_calibration(), _pair())
        assert not reading.nuclear_data_included and reading.sigma_nuclear_k is None
        assert "Ta-181: the jendl5 evaluation has no resonance-parameter covariance (File 32)" in reading.nuclear_data_note
        assert reading.sigma_k == 2.0 and reading.sigma_fit_k == 2.0
        material = next(call for call in fitted["calls"] if call[0] == "Material")
        assert material[2]["covariances"] == []
        loaded = next(call for call in fitted["calls"] if call[0] == "load_resonance_covariance")
        assert loaded[1][0] == "resonances" and loaded[2] == {"library": "jendl5"}
        assert loaded[1][1] == pytest.approx((0.9 * 5.0, 1.1 * 50.0))
        spans = [call for call in fitted["calls"] if call[0] == "grid_energy_span"]
        instrument = next(call for call in fitted["calls"] if call[0] == "Calibration")
        assert spans[0][1][1] == instrument
        assert spans[0][1][0] == [float(t) for t in _pair().time_edges_us[-reading.bins - 1 :]]

    def test_a_reading_with_a_file_32_carries_it_into_its_sd(self, fitted):
        fitted["covariance"] = "file 32"
        fit = _fake_fit(variances=(1e-12, 4.0, 1e-8))
        fit.nuclear_covariance = np.diag((0.0, 1.44, 0.0))
        fitted["fit"] = fit
        reading = thermometry.read_pooled(_calibration(), _pair())
        assert reading.nuclear_data_included and reading.nuclear_data_note is None
        assert reading.sigma_k == 2.0
        assert reading.sigma_fit_k == pytest.approx(1.6)
        assert reading.sigma_nuclear_k == pytest.approx(1.2)
        material = next(call for call in fitted["calls"] if call[0] == "Material")
        assert material[2]["covariances"] == [(0, "file 32")]

        # The File 32 term comes from the fit, not from its unbounded covariance.
        fit = _fake_fit(variances=(1e-12, 4.0, 1e-8))
        # A bound released in the unbounded covariance can make it larger than the bounded one.
        fit.unbounded_covariance = np.diag((1e-12, 9.0, 1e-8))
        fit.nuclear_covariance = np.diag((0.0, 1.44, 0.0))
        fitted["fit"] = fit
        reading = thermometry.read_pooled(_calibration(), _pair())
        assert reading.sigma_nuclear_k == pytest.approx(1.2)
        assert reading.sigma_fit_k == pytest.approx(1.6)

    def test_a_file_32_the_fit_cannot_use_is_named_and_left_out(self, fitted, monkeypatch):
        def refuse(data, window_ev, library):
            raise ValueError("File 32 is read for one isotope's resolved Reich-Moore ranges")

        monkeypatch.setattr(thermometry.nereids, "load_resonance_covariance", refuse)
        reading = thermometry.read_pooled(_calibration(), _pair())
        assert not reading.nuclear_data_included
        assert "not one the fit can use" in reading.nuclear_data_note and "Reich-Moore" in reading.nuclear_data_note


class TestNuclearData:
    """`_nuclear_data` on real evaluation files, one with a File 32 and the same file without it."""

    FILE = Path(__file__).parent / "data" / "endf" / "Ta-181-file32.endf"

    def _read(self, monkeypatch, path):
        real = nereids.load_resonance_covariance
        monkeypatch.setattr(
            thermometry.nereids, "load_resonance_covariance", lambda data, window_ev, library: real(data, window_ev, path=str(path))
        )
        data = nereids.load_endf_file(str(path))
        return thermometry._nuclear_data((data,), ("Ta-181",), (10.0, 25.0), "test")

    def test_an_evaluation_gives_its_file_32_or_names_its_absence(self, monkeypatch, tmp_path):
        carried, note = self._read(monkeypatch, self.FILE)
        assert note is None and [index for index, _ in carried] == [0]
        covariance = np.asarray(carried[0][1].covariance)
        assert covariance.shape == (12, 12) and np.all(np.diag(covariance) > 0)

        stripped = tmp_path / "Ta-181-no-file32.endf"
        lines = self.FILE.read_text().splitlines(keepends=True)
        stripped.write_text("".join(line for line in lines if line[70:72] != "32"))
        monkeypatch.undo()
        carried, note = self._read(monkeypatch, stripped)
        assert carried == []
        assert note == "Ta-181: the test evaluation has no resonance-parameter covariance (File 32) in 10-25 eV"


class TestInstrumentShift:
    def test_a_step_out_of_the_domain_either_way_is_halved_until_one_lies_inside(self):
        values = {"flight_path_m": 25.0, "alpha0": 0.7, "beta0": 0.05, "r": 0.5, "fwhm_squared_us2": 0.3}
        moved, fraction = thermometry._instrument_shift(values, ("r",), np.array([0.625]))
        assert fraction == 0.5 and moved["r"] == pytest.approx(0.8125)
        moved, fraction = thermometry._instrument_shift({**values, "r": 0.9}, ("r",), np.array([0.3]))
        assert fraction == 1.0 and moved["r"] == pytest.approx(0.6)
        with pytest.raises(ValueError, match="no shift along an instrument covariance axis"):
            thermometry._instrument_shift({**values, "flight_path_m": -1.0}, ("r",), np.array([0.1]))

    def test_the_instrument_sd_scales_a_shortened_step_back_to_one_sd(self, monkeypatch):
        @dataclasses.dataclass(frozen=True)
        class Held:
            values: dict
            instrument_names: tuple
            instrument_covariance: np.ndarray

        seen = []

        def read(calibration, pair, region, warn, *, nuclear, prior_k=None):
            seen.append(calibration.values["r"])
            return SimpleNamespace(converged=True, unconverged=None, temperature_k=1000.0 + 20.0 * calibration.values["r"])

        monkeypatch.setattr(thermometry, "_read", read)
        held = Held(
            values={"flight_path_m": 25.0, "alpha0": 0.7, "beta0": 0.05, "r": 0.5, "fwhm_squared_us2": 0.3},
            instrument_names=("r",),
            instrument_covariance=np.array([[0.625**2]]),
        )
        sd = thermometry._instrument_sd(held, None, 1010.0)
        assert all(0.0 <= r <= 1.0 for r in seen)
        assert sd == pytest.approx(20.0 * 0.625, rel=1e-12)


class TestSettledRead:
    def _reads(self, monkeypatch, temperature_k):
        calls = []

        def read(calibration, pair, region, warn, *, nuclear, prior_k=None):
            prior = 301.79 if prior_k is None else prior_k
            calls.append(prior_k)
            return SimpleNamespace(
                converged=True,
                temperature_k=temperature_k,
                density_prior_temperature_k=prior,
                density_prior_scale=thermometry._density_scale(("Ta-181",), prior),
            )

        monkeypatch.setattr(thermometry, "_read", read)
        return calls

    def test_a_reading_is_read_again_only_when_far_from_the_calibration(self, monkeypatch):
        calls = self._reads(monkeypatch, 1100.0)
        calibration = SimpleNamespace(defaults={"isotopes": ("Ta-181",)})
        reading = thermometry._settled_read(calibration, None, None, nuclear=False)
        assert calls == [None, 1100.0] and reading.density_prior_temperature_k == 1100.0

        calls = self._reads(monkeypatch, 301.79)
        thermometry._settled_read(SimpleNamespace(defaults={"isotopes": ("Ta-181",)}), None, None, nuclear=False)
        assert calls == [None]


class TestThermalExpansion:
    """Density priors follow the foil's thermal expansion from its room-temperature thickness."""

    @staticmethod
    def _worthing(t):
        # Worthing (1926), as tabulated by Hidnert (1929), Table 1: dL/L from 300 K.
        return 6.60e-6 * (t - 300.0) + 5.2e-10 * (t - 300.0) ** 2

    def test_the_areal_density_scales_by_the_inverse_square_of_the_linear_expansion(self):
        for t in (293.15, 301.79, 640.0, 1095.0):
            expected = ((1 + self._worthing(293.15)) / (1 + self._worthing(t))) ** 2
            assert thermometry._density_scale(("Ta-181",), t) == pytest.approx(expected, rel=1e-12)
        assert thermometry._density_scale(("Ta-181",), 293.15) == pytest.approx(1.0, abs=1e-15)
        assert thermometry._density_scale(("Ta-181",), 1095.0) == pytest.approx(0.98886, abs=1e-5)
        assert thermometry._density_scale(("W-184",), 1095.0) is None

    def test_a_hot_reading_centres_its_density_prior_at_its_own_temperature(self, fitted):
        fit = _fake_fit()
        fit.regions[0].temperature_k = 1095.0
        fit.regions[0].densities = [7.0e-4 * thermometry._density_scale(("Ta-181",), 1095.0)]
        fitted["fit"] = fit
        reading = thermometry.read_pooled(_calibration(), _pair())
        materials = [call for call in fitted["calls"] if call[0] == "Material"]
        assert len(materials) == 2
        scale_300 = thermometry._density_scale(("Ta-181",), 300.0)
        scale_hot = thermometry._density_scale(("Ta-181",), 1095.0)
        assert materials[0][2]["isotopes"] == [("resonances", ("measured", 7.0e-4 * scale_300, 0.05 * 7.0e-4 * scale_300))]
        assert materials[1][2]["isotopes"] == [("resonances", ("measured", 7.0e-4 * scale_hot, 0.05 * 7.0e-4 * scale_hot))]
        assert reading.density_prior_temperature_k == 1095.0
        assert reading.density_prior_scale == pytest.approx(scale_hot)
        assert reading.density_pulls == pytest.approx((0.0,), abs=1e-12)

    def test_an_element_without_an_expansion_law_keeps_its_stated_density(self, fitted):
        calibration = _calibration(defaults={**_calibration().defaults, "isotopes": ("W-184",)})
        reading = thermometry.read_pooled(calibration, _pair())
        materials = [call for call in fitted["calls"] if call[0] == "Material"]
        assert len(materials) == 1
        assert materials[0][2]["isotopes"] == [("resonances", ("measured", 7.0e-4, 0.05 * 7.0e-4))]
        assert reading.density_prior_temperature_k is None and reading.density_prior_scale == 1.0
