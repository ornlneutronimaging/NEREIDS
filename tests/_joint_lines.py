"""Generate synthetic time bins for a spin-zero target with one s-wave resonance.

References
----------
ENDF-102, Appendix D.1.1, single-level Breit-Wigner cross sections.
    The total combines hard-sphere, elastic, capture and interference terms.

Cullen, UCRL-50400 Vol. 17 Part B (1979), SIGMA1.
    The free-gas integral uses relative speed in thermal units.

Tiesinga et al., Rev. Mod. Phys. 93, 025010 (2021), CODATA 2018.
    SI constants for kinetic energy, wave number and thermal speed.

Beer, Annalen der Physik 162 (1852) 78.
    Exponential attenuation. The polynomial baseline and floor define synthetic inputs.

NIST Digital Library of Mathematical Functions, §§3.4–3.5.
    Finite differences and Gaussian quadrature.

NIST/SEMATECH e-Handbook of Statistical Methods, §1.3.6.6.19.
    Poisson count law.
"""

from functools import lru_cache
from hashlib import sha256

import numpy as np


MASS = 1.67492749804e-27
EV = 1.602176634e-19
KB = 1.380649e-23 / EV
HBAR = 6.62607015e-34 / (2 * np.pi)
AWR = 55.
EDGES = np.linspace(99.05, 105.45, 65)
EXPOSURE = 6.


def cold(energy, capture, radius_fm=1e-5):
    """Return total cross section in barns for energy and capture width in eV."""
    k = 1e-14 * np.sqrt(2 * MASS * EV * energy) / HBAR * AWR / (AWR + 1)
    phase = k * radius_fm / 10
    neutron = .15 * np.sqrt(energy / 50)
    width = capture + neutron
    detuning = energy - 50
    numerator = width * np.cos(2 * phase) + 2 * detuning * np.sin(2 * phase)
    resonance = neutron * numerator / (detuning ** 2 + (width / 2) ** 2)
    return np.pi / k ** 2 * (4 * np.sin(phase) ** 2 + resonance)


@lru_cache
def nodes(order):
    return np.polynomial.hermite.hermgauss(order)


def broaden(energy, temperature, cross_section, order):
    """Integrate the Maxwell relative-speed kernel in the high incident speed limit."""
    if temperature == 0:
        return cross_section(energy)
    if temperature < 0:
        raise ValueError("Temperature must be nonnegative.")
    alpha = KB * temperature / AWR
    y = np.sqrt(energy[..., None] / alpha)
    u, weight = nodes(order)
    if np.min(y) < 12 or np.min(y) + u[0] <= 0:
        raise ValueError("The reflected thermal tail cannot be neglected.")
    x = y + u
    return (((x / y) ** 2 * cross_section(alpha * x ** 2)) @ weight) / np.sqrt(np.pi)


def line(saturated, bins=6, thermal=128):
    """Return the mean transmission and its derivatives for uniform incident flux."""
    u, weight = np.polynomial.legendre.leggauss(bins)
    time = EDGES[:-1, None] + np.diff(EDGES)[:, None] * (1 + u) / 2
    energy = MASS * (10e6 / time) ** 2 / (2 * EV)
    z = np.log(energy / 50)
    capture = .45 if saturated else .8

    @lru_cache(maxsize=8)
    def sigma(kelvin):
        return broaden(energy, kelvin, lambda e: cold(e, capture), thermal)

    def model(row):
        density, amplitude, linear, quadratic, floor, kelvin = row
        baseline = amplitude + z * (linear + z * quadratic)
        cross_section = sigma(kelvin)
        attenuation = np.exp(-density * cross_section)
        transmitted = baseline * attenuation
        h = .01
        if kelvin < h:
            derivative = (-3 * cross_section + 4 * sigma(kelvin + h) - sigma(kelvin + 2 * h)) / (2 * h)
        else:
            derivative = (sigma(kelvin + h) - sigma(kelvin - h)) / (2 * h)
        jac = np.stack([-cross_section * transmitted, attenuation, z * attenuation,
                        z**2 * attenuation, np.ones_like(z), -density * derivative * transmitted])
        return (transmitted @ weight) / 2 + floor, (jac @ weight).T / 2

    return model


def draws(saturated, level, pixels, seed, amplitude_spread=0., temperature_spread=None):
    """Return truth, bin means and independent Poisson draws in pixel by bin order."""
    rng = np.random.Generator(np.random.PCG64(seed))
    center = [.001 if saturated else .00035, 1.02, .02, -.02, .01 if saturated else 0., 293.6]
    truth = np.tile(center, (pixels, 1))
    truth[:, 0] *= 1 + rng.uniform(-.3, .3, pixels)
    truth[:, 1] *= 1 + amplitude_spread * rng.uniform(-1, 1, pixels)
    if temperature_spread is not None:
        truth[:, 5] = 300 + temperature_spread * rng.uniform(-1, 1, pixels)
    model = line(saturated)
    mean = np.stack([model(row)[0] for row in truth])
    beam = rng.poisson(level, mean.shape)
    sample = rng.poisson(level * EXPOSURE * mean)
    return truth, mean, sample, beam


def fingerprint(*arrays):
    """Hash signed little-endian integers in row-major order."""
    digest = sha256()
    for array in arrays:
        digest.update(np.asarray(array, dtype="<i8").tobytes())
    return digest.hexdigest()


def check_line(saturated):
    """Check the analytic pole, thermal law, quadrature, derivatives and local temperatures."""
    from _joint_oracle import solve

    capture = .45 if saturated else .8
    pole = 13497.286405675 if saturated else 8524.601940426
    np.testing.assert_allclose(cold(50., capture, 0.), pole, rtol=1e-12)
    energy = np.array([47., 50., 53.])

    def inverse_speed(e):
        return 1 / np.sqrt(e)

    np.testing.assert_allclose(broaden(energy, 300., inverse_speed, 128), inverse_speed(energy),
                               rtol=1e-13)
    truth, means, sample, beam = draws(saturated, 30, 2, 20261215, .03, 60.)
    counts_hash, mean_hash = (
        ("ded206e556033905074b8ceb8dba13d3ab601e6a02fec4dab99168def2156d59",
         "306079bafe8528538a0e1666f14f71b6b8303b5600bccdab727c0e9903f8dda3")
        if saturated else
        ("151a6e9c5fa418414119c7fc724c6b319c885cbdfe1fa38439907cf4d4d96550",
         "843178e941f21646988c08395188f5bc668b2fa19af754a95084a54330378f28")
    )
    assert fingerprint(sample, beam) == counts_hash
    assert fingerprint(np.rint(means * 1e8)) == mean_hash
    model = line(saturated)
    row = truth[0]
    mean, jac = model(row)
    refined, _ = line(saturated, 12, 204)(row)
    np.testing.assert_allclose(mean, refined, rtol=0., atol=1e-11)
    increments = [1e-9, 1e-5, 1e-4, 1e-4, 1e-5, .1]
    for shift, gradient in zip(np.diag(increments), jac.T):
        delta = model(row + shift)[0] - model(row - shift)[0]
        np.testing.assert_allclose(delta, 2 * shift.max() * gradient, rtol=1e-6, atol=2e-12)

    target = truth.copy()
    target[:, 1] = 1.02
    target[:, 5] = [244., 353.]
    start = target.copy()
    start[:, 0] = .001 if saturated else .00035
    start[:, 1] = 1.
    start[:, 5] = 300.
    roles = ["pixel", "shared", "shared", "shared", "shared" if saturated else "fixed", "pixel"]
    beam = np.full_like(means, 1e8)
    sample = np.rint(EXPOSURE * beam * np.stack([model(x)[0] for x in target]))
    result = solve(sample, beam, EXPOSURE, model, start, roles,
                   [0., .5, -.05, -.05, 0., 1.], [1., 1.5, .05, .05, 1., 1000.])
    assert not result.active.any()
    np.testing.assert_allclose(result.values[:, 0], target[:, 0], rtol=1e-7)
    np.testing.assert_allclose(result.values[:, 1:5], target[:, 1:5], atol=2e-7)
    np.testing.assert_allclose(result.values[:, 5], target[:, 5], rtol=0., atol=2e-5)
    return row, mean
