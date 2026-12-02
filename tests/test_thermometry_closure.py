"""Closure of the thermometry workflow on counts drawn from its own count model.

A reference foil at 300 K calibrates the instrument; three foils at known
temperatures are then read. Runs only with ``NEREIDS_VALIDATION=1``; ``-s``
shows the readings. ``NEREIDS_CLOSURE_BIN_US`` sets the time-bin width.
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


def _draw(rng, temperature_k, density_ratio, normalization):
    """Poisson counts of one pair from the count model at the true instrument."""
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
    )
    calibration = nereids.Calibration(
        t0_us=known(TRUTH["t0_us"]), flight_path_m=known(TRUTH["flight_path_m"]), pulse=pulse
    )
    # About 5e5 open-beam counts in a 0.16 us bin, falling with flight time, as in the VENUS runs.
    beam = nereids.Beam(knot_span_us=(100.0, 700.0), coefficients=list(np.linspace(15.2, 14.6, 8)))
    expected = nereids.expected_counts(measurement, calibration, [beam])
    return thermometry.Pooled(
        time_edges_us=edges,
        open_counts=rng.poisson(np.asarray(expected.open[0])).astype(float),
        sample_counts=rng.poisson(np.asarray(expected.sample[0])).astype(float),
        charge_ratio=1.0,
        pixels=PIXELS,
    )


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(SEED)


@pytest.fixture(scope="module")
def calibration(rng):
    result = thermometry.calibrate_pooled(_draw(rng, REFERENCE_K, 1.02, 0.97), MATERIAL, THICKNESS_MM, REFERENCE_K)
    print(f"calibration: converged {result.converged}, on bound {result.on_bound}, bins {result.bins}")
    for name, truth in TRUTH.items():
        print(f"  {name}: {result.values[name]:.6g} ± {result.sd[name]}, truth {truth}")
    print(
        f"  densities {result.densities} ± {result.sd['density[Ta-181]']}, pulls {result.density_pulls}, "
        f"deviance {result.deviance:.1f}, overdispersion {result.overdispersion}"
    )
    return result


def test_the_calibration_recovers_the_instrument(calibration):
    assert calibration.usable
    for name, truth in TRUTH.items():
        assert abs(calibration.values[name] - truth) <= 4.0 * calibration.sd[name], name
        assert calibration.sd[name] <= 0.02 * abs(truth), name
    assert calibration.values["normalization"] == pytest.approx(0.97, abs=4.0 * calibration.sd["normalization"])
    density, stated = calibration.densities[0], calibration.stated_densities[0]
    assert abs(density - 1.02 * stated) <= 4.0 * calibration.sd["density[Ta-181]"]
    assert not calibration.pulled


@pytest.mark.parametrize("name", list(SAMPLES))
def test_each_temperature_is_read_back(calibration, rng, name):
    temperature_k, density_ratio, normalization = SAMPLES[name]
    reading = thermometry.read_pooled(calibration, _draw(rng, temperature_k, density_ratio, normalization))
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
