"""Closure of the thermometry workflow on counts drawn from its own count model.

A 300 K reference calibrates the instrument at its zero gap; three foils of known
temperature are read, from Poisson counts and from expected counts rounded. Runs only with
``NEREIDS_VALIDATION=1``; ``-s`` shows the readings; ``NEREIDS_CLOSURE_BIN_US`` sets the bin width.
"""

import os

import numpy as np
import pytest

if os.environ.get("NEREIDS_VALIDATION") != "1":
    pytest.skip("scientific validation only: set NEREIDS_VALIDATION=1", allow_module_level=True)

import nereids
from nereids import thermometry

MATERIAL = "Ta"
THICKNESS_MM = 0.127
REFERENCE_K = 300.0
# Each foil's temperature in K, its density over the stated one, and its normalization.
SAMPLES = {"400 K": (400.0, 0.99, 1.01), "700 K": (700.0, 1.01, 0.98), "1100 K": (1100.0, 0.98, 1.02)}
# The instrument the counts are drawn with.
TRUTH = {"t0_us": 0.99, "flight_path_m": 24.98, "alpha0": 0.72, "beta0": 0.046, "r": 0.19, "fwhm_squared_us2": 0.35}
# Time-bin width in us; the VENUS runs have 0.16.
BIN_US = float(os.environ.get("NEREIDS_CLOSURE_BIN_US", "0.16"))
# First and last time-bin edge in us: 200 eV to 7.7 eV at 25 m.
SPAN_US = (127.84, 649.6)
# Pixels pooled.
PIXELS = 34000.0
SEED = 20261202


def _edges():
    bins = int(round((SPAN_US[1] - SPAN_US[0]) / BIN_US))
    return SPAN_US[0] + BIN_US * np.arange(bins + 1)


def _draw(rng, temperature_k, density_ratio, normalization, exponent=0.5):
    """Counts of one pair from the count model at the true instrument; Poisson draws, or rounded expectations for no `rng`."""
    foil = thermometry._foil(MATERIAL, THICKNESS_MM, thermometry.LIBRARY)
    known = nereids.Value.known
    edges = _edges()
    bins = len(edges) - 1
    material = nereids.Material(
        isotopes=[(data, known(density_ratio * n)) for data, n in zip(foil["isotopes"], foil["stated"])],
        temperature_k=known(temperature_k),
        library=thermometry.LIBRARY,
        lattice=foil["lattice"],
    )
    region = nereids.Region(
        open_counts=[0.0] * bins,
        sample_counts=[0.0] * bins,
        pixels=PIXELS,
        background=[known(0.0)] * 3,
        gamma_transmission=known(1.0),
        material=material,
    )
    measurement = nereids.Measurement(
        time_edges_us=[float(v) for v in edges],
        charge_ratio=1.0,
        normalization=known(normalization),
        regions=[region],
    )
    pulse = nereids.Pulse(
        alpha0=known(TRUTH["alpha0"]),
        alpha1=known(0.0),
        beta0=known(TRUTH["beta0"]),
        beta1=known(0.0),
        r=known(TRUTH["r"]),
        fwhm_squared_us2=known(TRUTH["fwhm_squared_us2"]),
        energy_span_ev=thermometry.PULSE_SPAN_EV,
        exponents=(known(exponent), known(exponent)),
    )
    calibration = nereids.Calibration(
        t0_us=known(TRUTH["t0_us"]), flight_path_m=known(TRUTH["flight_path_m"]), pulse=pulse
    )
    # About 5e5 open-beam counts in a 0.16 us bin, falling with flight time, as in the VENUS runs.
    beam = nereids.Beam(knot_span_us=(100.0, 700.0), coefficients=list(np.linspace(15.2, 14.6, 8)))
    expected = nereids.expected_counts(measurement, calibration, [beam])
    return thermometry.Pooled(
        time_edges_us=edges,
        open_counts=_counts(rng, expected.open[0]),
        sample_counts=_counts(rng, expected.sample[0]),
        charge_ratio=1.0,
        pixels=PIXELS,
    )


def _counts(rng, expected):
    expected = np.asarray(expected, dtype=float)
    return np.round(expected) if rng is None else rng.poisson(expected).astype(float)


def _calibrate(rng, exponent=0.5, search_start_m=None):
    result = thermometry._calibrate_pooled(
        _draw(rng, REFERENCE_K, 1.02, 0.97, exponent),
        MATERIAL,
        THICKNESS_MM,
        REFERENCE_K,
        flight_path_m=thermometry.FLIGHT_PATH_M,
        upper_energy_ev=thermometry.UPPER_ENERGY_EV,
        read_upper_energy_ev=thermometry.READ_UPPER_ENERGY_EV,
        density_sd=thermometry.DENSITY_SD,
        flight_path_rule="zero_gap",
        temperature_sd_k=0.0,
        region=None,
        search_start_m=search_start_m,
    )
    print(f"calibration ({'Poisson' if rng is not None else 'rounded expected'} counts): converged {result.converged}, "
          f"on bound {result.on_bound}, bins {result.bins}, unconverged {result.unconverged}")
    for length, gap, sd in result.gap_trials:
        print(f"  L {length:.6f} m: reference reads {gap:+.3f} ± {sd:.3f} K from {REFERENCE_K} K")
    for name, truth in TRUTH.items():
        print(f"  {name}: {result.values[name]:.6g} ± {result.sd[name]}, truth {truth}")
    print(
        f"  densities {result.densities} ± {result.sd['density[Ta-181]']}, pulls {result.density_pulls}, "
        f"deviance {result.deviance:.1f}, overdispersion {result.overdispersion}"
    )
    return result


def _zero_gap(calibration):
    assert calibration.defaults["flight_path_rule"] == "zero_gap"
    assert len(calibration.gap_trials) >= 2
    assert calibration.reference.converged and not calibration.reference.on_bound
    assert abs(calibration.gap_k) <= thermometry.GAP_TOLERANCE * calibration.reference.sigma_k


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(SEED)


@pytest.fixture(scope="module")
def calibration(rng):
    return _calibrate(rng)


@pytest.fixture(scope="module")
def exact():
    return _calibrate(None)


@pytest.fixture(scope="module")
def displaced():
    """Rounded expected counts, the flight-path search started 30 mm above the true flight path."""
    return _calibrate(None, search_start_m=TRUTH["flight_path_m"] + 0.030)


@pytest.fixture(scope="module")
def misspecified():
    """Rounded expected counts drawn with pulse exponents 0.4, read by a model that holds them at 0.5."""
    return _calibrate(None, exponent=0.4)


def test_the_calibration_recovers_the_instrument(calibration):
    assert calibration.usable
    _zero_gap(calibration)
    for name, truth in TRUTH.items():
        assert abs(calibration.values[name] - truth) <= 4.0 * calibration.sd[name], name
        assert calibration.sd[name] <= 0.02 * abs(truth), name
    assert calibration.values["normalization"] == pytest.approx(0.97, abs=4.0 * calibration.sd["normalization"])
    density, stated = calibration.densities[0], calibration.stated_densities[0]
    assert abs(density - 1.02 * stated) <= 4.0 * calibration.sd["density[Ta-181]"]
    assert not calibration.pulled


@pytest.mark.parametrize("name", list(SAMPLES))
def test_each_temperature_is_read_back(calibration, name):
    temperature_k, density_ratio, normalization = SAMPLES[name]
    # Each case draws from its own stream, so it sees the same counts run alone or with the others.
    own = np.random.default_rng([SEED, round(temperature_k)])
    reading = thermometry.read_pooled(calibration, _draw(own, temperature_k, density_ratio, normalization))
    residual = reading.temperature_k - temperature_k
    print(
        f"{name}: {reading.temperature_k:.2f} ± {reading.sigma_k:.2f} K, residual {residual:+.2f} K, "
        f"density pulls {reading.density_pulls}, normalization {reading.normalization:.5f}, "
        f"overdispersion {reading.overdispersion}"
    )
    assert reading.converged and not reading.on_bound
    assert 0 < reading.sigma_k < 10.0
    assert abs(residual) <= 3.0 * reading.sigma_k
    assert reading.densities[0] == pytest.approx(density_ratio * calibration.stated_densities[0], rel=0.01)
    assert not reading.pulled


def test_on_rounded_expected_counts_the_zero_gap_is_the_true_instrument(exact):
    assert exact.usable
    _zero_gap(exact)
    for name, truth in TRUTH.items():
        assert abs(exact.values[name] - truth) <= exact.sd[name], name
        assert exact.sd[name] <= 0.02 * abs(truth), name
    assert exact.sd["normalization"] <= 0.02
    assert exact.values["normalization"] == pytest.approx(0.97, abs=exact.sd["normalization"])


@pytest.mark.parametrize("name", list(SAMPLES))
def test_on_rounded_expected_counts_each_temperature_is_read_back(exact, name):
    temperature_k, density_ratio, normalization = SAMPLES[name]
    reading = thermometry.read_pooled(exact, _draw(None, temperature_k, density_ratio, normalization))
    residual = reading.temperature_k - temperature_k
    print(f"{name} (rounded expected counts): {reading.temperature_k:.3f} ± {reading.sigma_k:.3f} K, residual {residual:+.3f} K")
    assert reading.converged and not reading.on_bound
    assert 0 < reading.sigma_k < 10.0
    assert abs(residual) <= reading.sigma_k


def test_a_search_started_30_mm_off_moves_past_its_probe_and_recovers_the_true_flight_path(displaced):
    assert displaced.usable
    _zero_gap(displaced)
    start = displaced.gap_trials[0][0]
    assert start == pytest.approx(TRUTH["flight_path_m"] + 0.030)
    first_gap, first_sd = displaced.gap_trials[0][1:]
    assert abs(first_gap) > thermometry.GAP_TOLERANCE * first_sd, "the displaced start already reads the reference"
    chosen = [trial[0] for trial in displaced.gap_trials].index(displaced.values["flight_path_m"])
    assert chosen >= 2, "the search kept the start or its probe"
    for name, truth in TRUTH.items():
        assert abs(displaced.values[name] - truth) <= displaced.sd[name], name


def test_with_a_misspecified_pulse_the_zero_gap_lands_nearer_the_true_flight_path_than_the_free_fit(misspecified):
    assert misspecified.usable
    _zero_gap(misspecified)
    truth = TRUTH["flight_path_m"]
    free = misspecified.defaults["free_fit"]["flight_path_m"]
    held = misspecified.values["flight_path_m"]
    print(f"misspecified pulse: free L {free:.6f}, zero-gap L {held:.6f} +- {misspecified.sd['flight_path_m']:.6f}, truth {truth}")
    assert abs(free - truth) > misspecified.sd["flight_path_m"], "the misspecification does not move the free flight path"
    assert abs(held - truth) < abs(free - truth)
