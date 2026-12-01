#!/usr/bin/env python3
"""Independent expected counts of the Ta-181 count check, from SAMMY's transmission.

The open and sample counts in each VENUS bin are

    O_j = ∫ φ(u + t0) P_j(u) du,   S_j = ∫ φ(u + t0) T(E(u)) P_j(u) du,

with u the flight time in µs, E(u) = m_n (L/u)²/2, φ the beam per µs at the
detector-clock time, T SAMMY's free-gas transmission without instrument and P_j
the chance that a neutron of flight time u is recorded in bin j. A neutron's delay
is the sum of the Ikeda–Carpenter emission time (Ikeda and Carpenter 1985,
Eq. 10′), the proton pulse (a centred triangle of FWHM h) and the detector delay
(prompt with chance 1 − f, else exponential of mean τ_D). Nothing here calls
NEREIDS. Run ``counts_reference.py -h`` for the commands.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent

# CODATA 2018 neutron mass (kg) and electron volt (J).
NEUTRON_MASS_KG = 1.674_927_498_04e-27
EV_TO_JOULES = 1.602_176_634e-19
FLIGHT_PATH_M = 25.0
T0_US = 0.0
# Bin edge j is (112 + 16 j) / 100 µs.
EDGE0_CENTI_US = 112
WIDTH_CENTI_US = 16
# Scored bins: centre energy from 0.5 eV to the midpoint of the 194.8900 and
# 200.1447 eV resonances.
E_LOW_EV = 0.5
E_LAST_EV = 197.51735
# Energies in eV over which the pulse laws hold.
SPAN_EV = (0.3, 1000.0)

# The pulse numbers [α0, α1, β0, β1, R, h², R_high, f, τ_D, p_α, p_β], then t0 and L.
NAMES = ("alpha0", "alpha1", "beta0", "beta1", "r", "h2", "r_high", "f", "tau_d",
         "p_alpha", "p_beta", "t0", "flight_path")
NOMINAL = np.array([0.5, 1.0, 0.01, 0.04, 0.3, 0.1225, 0.1, 0.1, 2.0, 0.5, 0.5,
                    T0_US, FLIGHT_PATH_M])


def beam(clock_us: np.ndarray) -> np.ndarray:
    """Return the beam, neutrons per µs, at detector-clock time ``clock_us``."""
    return 1e4 * (clock_us / 100.0) ** -0.8


def energy_ev(u_us, flight_path_m: float):
    """Return the energy in eV of a neutron of flight time ``u_us`` over the path."""
    v = flight_path_m / (u_us * 1e-6)
    return 0.5 * NEUTRON_MASS_KG * v * v / EV_TO_JOULES


def flight_time_us(e_ev, flight_path_m: float):
    """Return the flight time in µs of a neutron of energy ``e_ev`` over the path."""
    v = np.sqrt(2.0 * e_ev * EV_TO_JOULES / NEUTRON_MASS_KG)
    return flight_path_m / v * 1e6


def laws(e_ev: float, p: np.ndarray) -> tuple[float, float, float]:
    """Return α and β in 1/µs and the storage fraction R at energy ``e_ev``."""
    alpha = p[0] * e_ev ** p[9] + p[1]
    beta = p[2] * e_ev ** p[10] + p[3]
    root_low, root_high = math.sqrt(SPAN_EV[0]), math.sqrt(SPAN_EV[1])
    r = p[4] + (p[6] - p[4]) * (math.sqrt(e_ev) - root_low) / (root_high - root_low)
    return alpha, beta, r


def delay_terms(alpha: float, beta: float, r: float, f: float, tau: float):
    """Return ``(c0, terms)``: the delay CDF before the proton pulse is
    ``c0 + Σ c·y^n·e^(−λy)`` for y > 0, ``terms`` a list of ``(n, λ, c)``."""
    # Eq. 10′ as a sum of c·t^n·e^(−λt).
    k = alpha * r * alpha**2 * beta / (alpha - beta) ** 3
    density = [(2, alpha, (1.0 - r) * alpha**3 / 2.0), (0, beta, k), (0, alpha, -k),
               (1, alpha, -k * (alpha - beta)), (2, alpha, -k * (alpha - beta) ** 2 / 2.0)]
    # ∫_0^y w^n e^(−λw) dw = n!/λ^(n+1) − e^(−λy) Σ_k n!/(k! λ^(n−k+1)) y^k.
    c0 = sum(c * math.factorial(n) / lam ** (n + 1) for n, lam, c in density)
    cdf = [(kk, lam, -c * math.factorial(n) / (math.factorial(kk) * lam ** (n - kk + 1)))
           for n, lam, c in density for kk in range(n + 1)]
    # The exponential delay: ∫_0^y g(y − z) e^(−z/τ)/τ dz for g = y^n e^(−λy), μ = 1/τ − λ.
    late = [(0, 1.0 / tau, -c0)]
    for n, lam, c in cdf:
        mu = 1.0 / tau - lam
        for kk in range(n + 1):
            late.append((n - kk, lam, c / tau * (-1) ** kk * math.factorial(n)
                         / (math.factorial(n - kk) * mu ** (kk + 1))))
        late.append((0, 1.0 / tau, -c / tau * (-1) ** n * math.factorial(n) / mu ** (n + 1)))
    terms = [(n, lam, (1.0 - f) * c) for n, lam, c in cdf]
    terms += [(n, lam, f * c) for n, lam, c in late]
    return c0, terms


def _exp_part(n: int, lam: float, y: float) -> float:
    """The part of ∫_0^y (y − w) w^n e^(−λw) dw that holds e^(−λy)."""
    first = sum(math.factorial(n) / (math.factorial(k) * lam ** (n - k + 1)) * y**k
                for k in range(n + 1))
    second = sum(math.factorial(n + 1) / (math.factorial(k) * lam ** (n - k + 2)) * y**k
                 for k in range(n + 2))
    return math.exp(-lam * y) * (second - y * first)


def _second_antiderivative(c0: float, terms, y: float) -> float:
    """J(y) = ∫_0^y (y − w) F(w) dw of the delay CDF F, 0 for y ≤ 0."""
    if y <= 0.0:
        return 0.0
    total = c0 * y * y / 2.0
    for n, lam, c in terms:
        linear = y * math.factorial(n) / lam ** (n + 1) - math.factorial(n + 1) / lam ** (n + 2)
        total += c * (linear + _exp_part(n, lam, y))
    return total


def arrival_cdf(s: float, c0: float, terms, h: float) -> float:
    """The chance that the whole delay is at most ``s`` µs.

    The triangle of FWHM h is two boxes of width h convolved, so the CDF is
    [J(s + h) − 2J(s) + J(s − h)]/h². For s ≥ h the linear parts of J cancel exactly.
    """
    if h == 0.0:
        if s <= 0.0:
            return 0.0
        return c0 + sum(c * y_pow(s, n) * math.exp(-lam * s) for n, lam, c in terms)
    if s <= -h:
        return 0.0
    if s < h:
        return (_second_antiderivative(c0, terms, s + h) - 2.0 * _second_antiderivative(
            c0, terms, s) + _second_antiderivative(c0, terms, s - h)) / (h * h)
    total = c0
    for n, lam, c in terms:
        if n == 0:
            # e^(−λy)/λ² second-differenced: e^(−λs)·4 sinh²(λh/2)/λ².
            total += c * math.exp(-lam * s) * (2.0 * math.sinh(lam * h / 2.0) / lam) ** 2 / h**2
        else:
            total += c * (_exp_part(n, lam, s + h) - 2.0 * _exp_part(n, lam, s)
                          + _exp_part(n, lam, s - h)) / h**2
    return total


def y_pow(y: float, n: int) -> float:
    """y to the n."""
    return y**n


def brute_cdf(s: float, e_ev: float, p: np.ndarray) -> float:
    """The same CDF by direct numerical convolution, for the self-check."""
    from scipy import integrate

    alpha, beta, r = laws(e_ev, p)
    h, f, tau = math.sqrt(p[5]), p[7], p[8]

    def psi(t):
        if t <= 0.0:
            return 0.0
        d = alpha - beta
        return alpha / 2.0 * ((1 - r) * (alpha * t) ** 2 * math.exp(-alpha * t)
                              + 2 * r * alpha**2 * beta / d**3
                              * (math.exp(-beta * t) - math.exp(-alpha * t)
                                 * (1 + d * t + d * d * t * t / 2)))

    opts = {"epsabs": 1e-14, "epsrel": 1e-13, "limit": 400}

    def moderator_cdf(y):
        return integrate.quad(psi, 0.0, y, **opts)[0] if y > 0 else 0.0

    def detected_cdf(y):
        if y <= 0:
            return 0.0
        late = integrate.quad(lambda z: moderator_cdf(y - z) * math.exp(-z / tau) / tau,
                              0.0, y, **opts)[0]
        return (1 - f) * moderator_cdf(y) + f * late

    if h == 0:
        return detected_cdf(s)
    points = [x for x in (-h, 0.0, h, s) if -h <= x <= h]
    return integrate.quad(lambda x: (h - abs(x)) / h**2 * detected_cdf(s - x), -h, h,
                          points=sorted(set(points)), **opts)[0]


def self_check() -> None:
    """Compare the closed-form CDF, in Python and in the compiled kernel the counts use, with
    direct convolution at a few energies and delays."""
    import counts_kernel as kernel

    worst = 0.0
    for e in (0.5, 4.28, 50.0, 197.0):
        alpha, beta, r = laws(e, NOMINAL)
        c0, terms = delay_terms(alpha, beta, r, NOMINAL[7], NOMINAL[8])
        k0, lam, coef = kernel.delay_terms(alpha, beta, r, NOMINAL[7], NOMINAL[8])
        h = math.sqrt(NOMINAL[5])
        for s in (-0.3, -0.1, 0.05, 0.2, 0.34, 0.36, 1.0, 3.0, 10.0, 40.0, 150.0):
            closed = arrival_cdf(s, c0, terms, h)
            compiled = kernel.arrival_cdf(s, k0, lam, coef, h)
            brute = brute_cdf(s, e, NOMINAL)
            if not all(math.isfinite(v) for v in (closed, compiled, brute)):
                raise SystemExit(f"E {e} eV, s {s} µs: a CDF value is not finite")
            worst = max(worst, abs(closed - brute), abs(compiled - brute))
            print(f"E {e:7.2f} eV  s {s:7.2f} µs  closed {closed:.15f}  compiled {compiled:.15f}"
                  f"  brute {brute:.15f}  diff {closed - brute:+.2e} {compiled - brute:+.2e}")
    print(f"largest difference {worst:.2e}")
    if worst > 1e-10:
        raise SystemExit("a closed-form CDF disagrees with direct convolution")


# Integration grid in flight time u at the nominal path: du/dw = 1/(1/(C·u²) + 1/STEP_CAP_US)
# with w uniform, so the step follows the Doppler width (∝ u²) where that is finer.
STEP_CAP_US = 0.01
STEP_COEFF_PER_US = 0.005 / 128.0**2
# The grid's flight times span 1000 eV to 0.4 eV at the nominal path.
GRID_EV = (1000.0, 0.4)
# Delays beyond 36 decay lengths hold less than e^-36 of the probability.
TAIL_LENGTHS = 36.0
NXTRA_P1B = 3
NXTRA_REFINED = 7
TEMPERATURES = ("299", "299.5", "300", "300.5", "301", "1099", "1099.5", "1100", "1100.5", "1101")


def grid_w(u_us):
    """w(u) of the integration grid."""
    return -1.0 / (STEP_COEFF_PER_US * u_us) + u_us / STEP_CAP_US


def grid_u(w):
    """u(w), the inverse of grid_w."""
    b, c = STEP_CAP_US, STEP_COEFF_PER_US
    return (b * w + np.sqrt((b * w) ** 2 + 4.0 * b / c)) / 2.0


def _actual_node_weights(energies: np.ndarray) -> np.ndarray:
    """Return transformed Simpson weights (us) at actual serialized energies.

    Integrate each three-node Lagrange polynomial in w, then multiply by
    du/dw at the same nodes. Rationalized spacings avoid subtraction of
    neighbouring large flight times or transformed coordinates.
    """
    e=np.asarray(energies,dtype=float)
    if e.ndim!=1 or len(e)<3 or len(e)%2!=1 or not np.all(np.isfinite(e)) or np.any(e<=0) or not np.all(np.diff(e)<0):
        raise ValueError('require an odd, finite, positive, strictly decreasing energy grid')
    u=flight_time_us(e,FLIGHT_PATH_M)
    root=np.sqrt(e)
    factor=FLIGHT_PATH_M*np.sqrt(NEUTRON_MASS_KG/(2*EV_TO_JOULES))/1e-6
    du=factor*(e[:-1]-e[1:])/(root[:-1]*root[1:]*(root[:-1]+root[1:]))
    dw=du*(1/STEP_CAP_US+1/(STEP_COEFF_PER_US*u[:-1]*u[1:]))
    if not np.all(np.isfinite(dw)) or not np.all(dw>0):
        raise ValueError('invalid transformed node spacing')
    h0,h1=dw[::2],dw[1::2]
    scale=(h0+h1)/6
    result=np.zeros(len(e))
    result[:-2:2]+=scale*(2-h1/h0)
    result[1::2]=scale*(h0+h1)**2/(h0*h1)
    result[2::2]+=scale*(2-h0/h1)
    jac=1/(1/(STEP_COEFF_PER_US*u*u)+1/STEP_CAP_US)
    result*=jac
    if not np.all(np.isfinite(result)) or not np.all(result>0):
        raise ValueError('grid does not admit positive three-node Simpson weights')
    return result


def nodes(level: int) -> tuple[list[str], np.ndarray]:
    """Return the grid's energies as SAMMY reads them, in time order, and each node's
    Simpson weight in µs at the nominal path, on the grid halved ``level`` times."""
    u_lo, u_hi = (flight_time_us(e, FLIGHT_PATH_M) for e in GRID_EV)
    w_lo, w_hi = grid_w(u_lo), grid_w(u_hi)
    intervals = 2 * math.ceil((w_hi - w_lo) / 2.0) * 2**level
    w = np.linspace(w_lo, w_hi, intervals + 1)
    u = grid_u(w)
    energies = [f"{e:.11e}" for e in energy_ev(u, FLIGHT_PATH_M)]
    # SAMMY evaluates these serialized nodes. The quadrature must use them too.
    weights = _actual_node_weights(np.asarray(energies, dtype=float))
    return energies, weights


def bin_edges() -> tuple[np.ndarray, np.ndarray]:
    """Return the scored bins' edges in µs and centre energies in eV, both in time order."""
    k, edges = 0, []
    while True:
        lo, hi = (EDGE0_CENTI_US + WIDTH_CENTI_US * k) / 100, (EDGE0_CENTI_US
                                                              + WIDTH_CENTI_US * (k + 1)) / 100
        centre = energy_ev((lo + hi) / 2, FLIGHT_PATH_M)
        if centre < E_LOW_EV:
            break
        if centre <= E_LAST_EV:
            edges.append(k)
        k += 1
    first, last = edges[0], edges[-1] + 1
    t = np.array([(EDGE0_CENTI_US + WIDTH_CENTI_US * j) / 100 for j in range(first, last + 1)])
    centres = energy_ev((t[:-1] + t[1:]) / 2, FLIGHT_PATH_M)
    return t, centres


def counts(energies: np.ndarray, weights: np.ndarray, transmission: np.ndarray,
           edges: np.ndarray, p: np.ndarray, tail: float = TAIL_LENGTHS) -> np.ndarray:
    """Return the expected counts in each bin for numbers ``p``."""
    from counts_kernel import fold

    u = flight_time_us(energies, p[12])
    w = weights * p[12] / FLIGHT_PATH_M
    return fold(energies, u, w, transmission, edges, p, SPAN_EV[0], SPAN_EV[1], tail)


def hdf5_reader_identity(h5dump: Path | None = None) -> dict:
    """Find the binary reader before starting SAMMY; record its exact identity."""
    candidate = h5dump if h5dump is not None else shutil.which("h5dump")
    if candidate is None:
        raise ValueError("h5dump is required; give its path with --h5dump")
    tool = Path(candidate).resolve(strict=True)
    result = subprocess.run([str(tool), "-V"], capture_output=True, text=True,
                            check=True, timeout=60)
    return {"path": str(tool), "sha256": hashlib.sha256(tool.read_bytes()).hexdigest(),
            "version": result.stdout.strip()}


def _hdf5_vector(tool: str, h5: Path, dataset: str, size: int) -> np.ndarray:
    """Read an exact one-dimensional binary64 dataset; reject schema changes."""
    with tempfile.TemporaryDirectory(prefix="sammy-hdf5-") as temporary:
        raw = Path(temporary) / "values.bin"
        result = subprocess.run([tool, "-d", dataset, "-b", "LE", "-o", str(raw), str(h5)],
                                capture_output=True, text=True, check=True, timeout=60)
        datatype = r"DATATYPE\s+H5T_IEEE_F64LE\s"
        shape = rf"DATASPACE\s+SIMPLE\s*\{{\s*\(\s*{size}\s*\)\s*/\s*\(\s*{size}\s*\)\s*\}}"
        if not re.search(datatype, result.stdout) or not re.search(shape, result.stdout):
            raise ValueError(f"{h5}: incompatible binary schema for {dataset}")
        if raw.stat().st_size != 8 * size:
            raise ValueError(f"{h5}: wrong binary size for {dataset}")
        values = np.fromfile(raw, dtype="<f8")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{h5}: non-finite values in {dataset}")
    return values


def read_binary_transmission(case: Path, energies, lst_values, kelvin,
                             reader: dict) -> tuple[np.ndarray, dict]:
    """Read initial transmission in time order after run_case validates the case.

    SAMMY ResultDataIO.cpp stores the initial theory and column-major experimental
    data. WriteLstData::writeTransmissionLstData writes that theory to LST column
    8 with ten fixed decimal places. Check both associations without interpolation.
    Missing or incompatible HDF5 output is an error; LST is not a fallback.
    """
    import generate_phase1 as g

    energy = np.asarray(energies, dtype=float)
    lst = np.asarray(lst_values, dtype=float)
    if (energy.ndim != 1 or energy.size == 0 or lst.shape != energy.shape
            or not np.all(np.isfinite(energy)) or not np.all(energy > 0)
            or not np.all(np.diff(energy) < 0) or not np.all(np.isfinite(lst))
            or not np.all((lst >= 0) & (lst <= 1))
            or not math.isfinite(float(kelvin)) or float(kelvin) <= 0):
        raise ValueError("invalid binary transmission inputs")
    tool = Path(reader["path"])
    if hashlib.sha256(tool.read_bytes()).hexdigest() != reader["sha256"]:
        raise ValueError("h5dump identity changed")
    paths = [case / name for name in ("SAMMY.H5", "SAMMY.LST", "SAMMY.LPT", "sammy.out",
                                      "case.inp", "data.dat", "sammy.md5", g.ENDF_FILE)]
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    h5 = case / "SAMMY.H5"
    attributes = {"/reaction_description": "TRANSMISSION",
                  "/experimental_data_set_0/data_column": 1,
                  "/experimental_data_set_0/num_points_per_energy": 1,
                  "/experimental_data_set_0/num_data_points": len(energy)}
    for attribute, expected in attributes.items():
        result = subprocess.run([str(tool), "-a", attribute, str(h5)],
                                capture_output=True, text=True, check=True, timeout=60)
        if isinstance(expected, str):
            value = rf'"{expected}\s*"'
            datatype = r"DATATYPE\s+H5T_STRING\s*\{"
        else:
            value = str(expected)
            datatype = r"DATATYPE\s+H5T_STD_I32LE\s"
        if (not re.search(datatype, result.stdout)
                or not re.search(rf"DATASPACE\s+SCALAR\s+DATA\s*\{{\s*\(0\):\s*{value}\s*\}}", result.stdout)):
            raise ValueError(f"{h5}: incompatible attribute {attribute}")
    prefix = "/experimental_data_set_0/initial_calculation/"
    theory = _hdf5_vector(str(tool), h5, prefix + "theory", len(energy))
    experimental = _hdf5_vector(str(tool), h5, prefix + "experimental_data", 2 * len(energy))
    conditions = _hdf5_vector(str(tool), h5, prefix + "adjustable_objects/experimental_condition_double_data", 3)
    if not np.array_equal(conditions, [g.RADIUS_FM, float(kelvin), g.THICKNESS_PER_B]):
        raise ValueError(f"{h5}: unexpected radius, temperature or thickness")
    if not np.array_equal(experimental[:len(energy)][::-1], energy):
        raise ValueError(f"{h5}: binary energies do not match requested energies")
    if not np.array_equal(experimental[len(energy):], np.ones(len(energy))):
        raise ValueError(f"{h5}: experimental data do not match the forward input")
    if not np.all((theory >= 0) & (theory <= 1)):
        raise ValueError(f"{h5}: binary transmission is outside [0, 1]")
    values = np.ascontiguousarray(theory[::-1])
    rendered = np.array([float(f"{value:.10f}") for value in values])
    if not np.array_equal(rendered, lst):
        raise ValueError(f"{h5}: binary transmission does not reproduce LST")
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if before != after or hashlib.sha256(tool.read_bytes()).hexdigest() != reader["sha256"]:
        raise ValueError(f"{case}: binary reader or case changed during extraction")
    return values, {"case": str(case), "temperature_K": float(kelvin), "points": len(energy),
                    "files_sha256": before, "dataset": prefix + "theory",
                    "lst_rendering": "fixed 10 decimal places; every value checked"}


def sammy_transmission(exe: Path, work: Path, jobs: int, keep: bool,
                       levels=(0, 1), nxtras=(NXTRA_P1B, NXTRA_REFINED),
                       temperatures=TEMPERATURES, *, h5dump: Path | None = None,
                       provenance: dict | None = None) -> dict:
    """SAMMY values at each integration grid, with separate internal-grid refinement.

    Keys are (grid level, NXTRA, temperature). Refine one axis at a time;
    interpolation of the coarse transmission cannot measure quadrature error.
    """
    import concurrent.futures
    import generate_phase1 as g

    if jobs < 1 or len(levels) < 2 or len(nxtras) < 2:
        raise ValueError("positive jobs and at least two grid/NXTRA levels are required")
    if any(b <= a for a, b in zip(levels, levels[1:])) or any(b <= a for a, b in zip(nxtras, nxtras[1:])):
        raise ValueError("refinement levels must increase")
    reader = hdf5_reader_identity(h5dump)
    awr = g.read_awr()
    grids = {level: nodes(level)[0] for level in levels}
    axes = [(level, nxtras[0]) for level in levels]
    axes.extend((levels[0], n) for n in nxtras[1:])
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {}
        for level, nxtra in axes:
            for k in temperatures:
                spec = {"kelvin": k, "model": "free", "energies": grids[level],
                        "inp": g.sammy_input(awr, k, nxtra, "free")}
                name = f"p1b_T{k}_g{level}_n{nxtra}"
                futures[(level, nxtra, k)] = pool.submit(g.run_case, exe, work, name, spec, keep)
        results = {key: future.result() for key, future in futures.items()}
    builds = {build for _, build in results.values()}
    if builds != {g.SAMMY_BUILD}:
        raise SystemExit(f"SAMMY builds: {builds}")
    transmission, records = {}, []
    for key, (values, _) in results.items():
        level, nxtra, kelvin = key
        case = work / f"p1b_T{kelvin}_g{level}_n{nxtra}"
        transmission[key], record = read_binary_transmission(case, grids[level], values, kelvin, reader)
        records.append(record)
    if provenance is not None:
        provenance.update(reader=reader, cases=records)
    return transmission


@dataclass
class DerivativeReference:
    """Per-bin derivative values and absolute numerical changes, not random errors."""
    values: np.ndarray
    step_error: np.ndarray
    grid_error: np.ndarray | None
    sammy_error: np.ndarray | None
    steps: np.ndarray


def jacobian(grids, edges, sammy_grid=None) -> DerivativeReference:
    """Return the central-difference derivative of the counts with respect to each number.

    Start at 20% of the nominal value (0.2 µs for t0). These perturbations
    stay inside the nominal parameter domain. Require agreement at three
    successive steps, and on both integration grids when available, to
    1e-3 of the largest derivative. Retain the largest observed step change.
    A large starting step avoids amplifying count-evaluation roundoff before
    the truncation error can be measured.

    Parameters
    ----------
    grids
        ``(energies, weights, transmission)`` on the grid, then on the halved grid or ``None``.
    edges
        The scored bins' edges in µs.
    """
    columns, step_errors, grid_errors, sammy_errors, steps = [], [], [], [], []
    for i, name in enumerate(NAMES):
        # Start above subtraction noise, then measure the truncation change.
        step = 0.2 if name == "t0" else 0.2 * abs(NOMINAL[i])

        def difference(h, grid=None):
            energies, weights, transmission = grids[0] if grid is None else grid
            up, down = NOMINAL.copy(), NOMINAL.copy()
            up[i] += h
            down[i] -= h
            return (counts(energies, weights, transmission, edges, up)
                    - counts(energies, weights, transmission, edges, down)) / (2.0 * h)

        coarse = difference(step)
        refined_coarse = difference(step, grids[1]) if grids[1] is not None else None
        previous_error = None
        for _ in range(14):
            step /= 2.0
            fine = difference(step)
            if not np.all(np.isfinite(fine)) or not np.all(np.isfinite(coarse)):
                raise ValueError(f"{name}: non-finite derivative")
            step_error = np.abs(fine - coarse)
            if grids[1] is not None:
                refined_fine = difference(step, grids[1])
                if not np.all(np.isfinite(refined_fine)) or not np.all(np.isfinite(refined_coarse)):
                    raise ValueError(f"{name}: non-finite refined derivative")
                step_error = np.maximum(step_error, np.abs(refined_fine - refined_coarse))
                refined_coarse = refined_fine
            if previous_error is not None:
                measured_error = np.maximum(step_error, previous_error)
                change = np.max(measured_error)
                if change <= 1e-3 * np.max(np.abs(fine)):
                    step_error = measured_error
                    break
            previous_error = step_error
            coarse = fine
        else:
            raise SystemExit(f"{name}: the central difference did not converge")
        grid_change = np.nan
        if grids[1] is not None:
            grid_error = np.abs(refined_fine - fine)
            if not np.all(np.isfinite(grid_error)):
                raise ValueError(f"{name}: non-finite grid change")
            grid_errors.append(grid_error)
            grid_change = np.max(grid_error)
            if grid_change > 1e-3 * np.max(np.abs(fine)):
                raise SystemExit(f"{name}: the derivative moves by {grid_change:.2e}"
                                 " on the halved grid")
        print(f"{name}: step {step:.3e}, step change {change:.2e}, grid change {grid_change:.2e}"
              f" of {np.max(np.abs(fine)):.3e}", flush=True)
        if sammy_grid is not None:
            sammy_error = np.abs(difference(step, sammy_grid) - fine)
            if not np.all(np.isfinite(sammy_error)):
                raise ValueError(f"{name}: non-finite SAMMY change")
            sammy_errors.append(sammy_error)
        columns.append(fine)
        step_errors.append(step_error)
        steps.append(step)
    return DerivativeReference(np.array(columns).T, np.array(step_errors).T,
                               np.array(grid_errors).T if grid_errors else None,
                               np.array(sammy_errors).T if sammy_errors else None,
                               np.array(steps))


def error_estimate(*, grid, sammy, step, tail) -> dict:
    """Sum absolute numerical-change estimates; missing precision stays missing."""
    components = {"grid": grid, "sammy": sammy, "step": step, "tail": tail}
    for name, value in components.items():
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0.0):
            raise ValueError(f"{name}: numerical errors must be finite and nonnegative")
    total = None if any(v is None for v in components.values()) else 0.0
    if total is not None:
        # Match the Rust reader's sequential addition in the schema order.
        for value in components.values():
            total += value
    if total is not None and not math.isfinite(total):
        raise ValueError("total numerical error is not finite")
    return {**components, "total": total}


def validate_precision(document: dict) -> None:
    """Require a complete, ordered set of measured count and derivative estimates."""
    if type(document.get("schema_version")) is not int or document["schema_version"] != 1:
        raise ValueError("unsupported precision schema")
    names = ["open", *TEMPERATURES]
    if list(document.get("counts", {})) != names:
        raise ValueError("count precision columns do not match the temperature stencil")
    derivatives = [f"{run}_{name}" for run in ("open", "300", "1100") for name in NAMES]
    if list(document.get("derivatives", {})) != derivatives:
        raise ValueError("derivative precision columns do not match the parameters")
    for record in [*document["counts"].values(), *document["derivatives"].values()]:
        if set(record) != {"grid", "sammy", "step", "tail", "total"}:
            raise ValueError("missing or unexpected precision components")
        expected = error_estimate(**{k: v for k, v in record.items() if k != "total"})
        if (expected["total"] is None or isinstance(record["total"], bool)
                or record["total"] != expected["total"]):
            raise ValueError("reference precision is missing or inconsistent")


def write(exe: Path, work: Path, jobs: int, keep: bool, output: Path,
          build_manifest: Path | None = None, *, h5dump: Path | None = None) -> None:
    """Generate independent values and separate precision estimates into output.

    Files are prepared in a new output directory, so existing fixture sets and
    unfinished numerical evidence cannot be overwritten by this command.
    """
    import generate_phase1 as g
    from importlib.metadata import version

    identity = g.verified_build(exe, build_manifest)
    if output.exists():
        raise ValueError(f"output directory already exists: {output}; choose a new result directory")
    binary_provenance = {}
    transmission = sammy_transmission(exe, work, jobs, keep, h5dump=h5dump,
                                      provenance=binary_provenance)
    edges, centres = bin_edges()
    grid = {level: nodes(level) for level in (0, 1)}
    energy = {level: np.array([float(e) for e in grid[level][0]]) for level in (0, 1)}

    def at(level, values, tail=TAIL_LENGTHS):
        return counts(energy[level], grid[level][1], values, edges, NOMINAL, tail=tail)

    def largest(a, b):
        return g.largest(a, b)

    ones = {level: np.ones(len(energy[level])) for level in (0, 1)}
    open_counts = at(0, ones[0])
    precision = {"schema_version": 1, "build": identity, "binary_transmission": binary_provenance,
                 "reference": {"grid_level": 0, "nxtra": NXTRA_P1B, "tail_lengths": TAIL_LENGTHS},
                 "refined": {"grid_level": 1, "nxtra": NXTRA_REFINED, "tail_lengths": 48.0},
                 "units": {"counts": "counts/bin", "derivatives": "counts/bin per parameter unit",
                           "parameters": dict(zip(NAMES, ["1/us", "1/us", "1/us", "1/us", "1", "us^2", "1", "1", "us", "1", "1", "us", "m"]))},
                 "generation": {"executable": str(exe), "work": str(work), "jobs": jobs,
                                "keep": keep, "output": str(output),
                                "build_manifest": str(build_manifest) if build_manifest else None},
                 "software": {name: version(name) for name in ("numpy", "scipy", "numba")},
                 "counts": {}, "derivatives": {}, "derivative_steps": {},
                 "sources_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (Path(__file__), HERE / "counts_kernel.py", HERE / "generate_phase1.py", HERE / "generate.py", HERE / g.ENDF_FILE)}}
    precision["counts"]["open"] = error_estimate(
        grid=largest(open_counts, at(1, ones[1])), sammy=0.0, step=0.0,
        tail=largest(open_counts, at(0, ones[0], tail=48.0)))
    sample = {}
    for k in TEMPERATURES:
        base = at(0, transmission[(0, NXTRA_P1B, k)])
        sample[k] = base
        precision["counts"][k] = error_estimate(
            grid=largest(base, at(1, transmission[(1, NXTRA_P1B, k)])),
            sammy=largest(base, at(0, transmission[(0, NXTRA_REFINED, k)])),
            step=0.0, tail=largest(base, at(0, transmission[(0, NXTRA_P1B, k)], tail=48.0)))
        print(f"T{k} count precision: {precision['counts'][k]}", flush=True)

    blocks = []
    for run in ("open", "300", "1100"):
        trans = ones if run == "open" else {level: transmission[(level, NXTRA_P1B, run)] for level in (0, 1)}
        grids = [(energy[level], grid[level][1], trans[level]) for level in (0, 1)]
        internal = None if run == "open" else (energy[0], grid[0][1], transmission[(0, NXTRA_REFINED, run)])
        reference = jacobian(grids, edges, internal)
        # Derivative truncation is measured with the same finite-difference steps.
        tail_changes = []
        for i, step in enumerate(reference.steps):
            up, down = NOMINAL.copy(), NOMINAL.copy()
            up[i] += step
            down[i] -= step
            a = counts(energy[0], grid[0][1], trans[0], edges, up, tail=48.0)
            b = counts(energy[0], grid[0][1], trans[0], edges, down, tail=48.0)
            tail_changes.append(largest((a-b)/(2*step), reference.values[:, i]))
        for i, name in enumerate(NAMES):
            key = f"{run}_{name}"
            precision["derivatives"][key] = error_estimate(
                grid=float(np.max(reference.grid_error[:, i])),
                sammy=0.0 if run == "open" else float(np.max(reference.sammy_error[:, i])),
                step=float(np.max(reference.step_error[:, i])), tail=tail_changes[i])
            precision["derivative_steps"][key] = float(reference.steps[i])
        blocks.append(reference.values)
    validate_precision(precision)
    table = np.hstack(blocks)
    labels = [f"open_{n}" for n in NAMES] + [f"T{k}_{n}" for k in ("300", "1100") for n in NAMES]
    stamp = [f"# SAMMY {g.SAMMY_BUILD}, commit {identity['source_commit']}, executable SHA256 {identity['executable_sha256']};",
             f"# free gas without instrument, NXTRA {NXTRA_P1B}. Written by counts_reference.py write."]
    rows = [" ".join([f"{c:.11e}", f"{o:.15e}", *(f"{sample[k][j]:.15e}" for k in TEMPERATURES)])
            for j, (c, o) in enumerate(zip(centres, open_counts))]
    texts = {
        "p1b_counts.txt": "\n".join([
            *stamp, "# Expected counts per bin; beam 1e4 (tau/100 us)^-0.8 per us, n=7.04e-4 atoms/b.",
            "# Pulse " + ", ".join(f"{n} {v:g}" for n, v in zip(NAMES, NOMINAL)),
            "# Columns: e_ev open " + " ".join(f"T{k}" for k in TEMPERATURES), *rows]) + "\n",
        "p1b_counts_eps.txt": "\n".join([
            *stamp, "# Sum of separate absolute grid, SAMMY-resolution and tail changes; not a random error.",
            "# Columns: run (open or temperature K), estimate (counts/bin).",
            *(f"{key} {record['total']:.15e}" for key, record in precision["counts"].items())]) + "\n",
        "p1b_jacobian.txt": "\n".join([
            *stamp, "# Central differences; beam held in clock time, energies fixed.",
            "# Columns: e_ev " + " ".join(labels),
            *(" ".join([f"{c:.11e}", *(f"{x:.12e}" for x in row)]) for c, row in zip(centres, table))]) + "\n",
    }
    precision["outputs_sha256"] = {name: hashlib.sha256(text.encode()).hexdigest() for name, text in texts.items()}
    texts["p1b_precision.json"] = json.dumps(precision, indent=2, allow_nan=False) + "\n"
    output.mkdir(parents=True)
    for name, text in texts.items():
        (output / name).write_text(text)
    print(f"Wrote independently evaluated values and precision estimates to {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="compare the closed-form CDF with direct convolution")
    run = sub.add_parser("write", help="run SAMMY and write the count references")
    run.add_argument("exe", type=Path, help="SAMMY executable")
    run.add_argument("work", type=Path, help="directory for the SAMMY runs")
    run.add_argument("--output", type=Path, required=True, help="new directory for the generated fixture set")
    run.add_argument("--build-manifest", type=Path, help="identity of an audited rebuild of the pinned SAMMY source")
    run.add_argument("--h5dump", type=Path, help="HDF5 h5dump executable; otherwise use PATH")
    run.add_argument("--jobs", type=int, default=1, help="SAMMY runs at the same time")
    run.add_argument("--keep", action="store_true", help="read again finished SAMMY runs")
    args = parser.parse_args()
    if args.command == "check":
        self_check()
    else:
        write(args.exe.resolve(), args.work.resolve(), args.jobs, args.keep,
              args.output.resolve(), args.build_manifest, h5dump=args.h5dump)


if __name__ == "__main__":
    main()
