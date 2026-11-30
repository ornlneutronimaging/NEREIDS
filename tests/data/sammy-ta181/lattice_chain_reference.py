#!/usr/bin/env python3
"""Independent counts for cold calibration followed by heated lattice thermometry.

S_j = phi integral exp[-n sigma_L(E(u))] [F(t_{j+1}-u)-F(t_j-u)] du.
O_j = phi (t_{j+1}-t_j). Here phi is constant, u and detector time are in us,
and the detector records every arrival. F is the Ikeda-Carpenter CDF without
proton or detector broadening. Its prompt term is Erlang(3, alpha); its storage
term is that density convolved with Exp(beta), as in Eq. 10' of Ikeda and
Carpenter (1985). The spectrum is continuous Debye with theta_D = 240 K.

The lattice calculation in lattice_reference.py is independent of NEREIDS's
broadening. Its input unbroadened cross section is shared with NEREIDS.
Refinement halves the flight-time step and Fourier step, doubles the Fourier
period and one-phonon quadrature, and halves the cross-section interpolation step.
These changes estimate numerical precision; they are not a rigorous error bound.
The G(t) interpolation table and its quadrature do not change on refinement.

Requires numpy and scipy. Generate sigma with the unbroadened_total example;
then run this script with the sigma file and output JSON path. No SAMMY needed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import simpson
from scipy.special import gammainc

import counts_reference
import generate
import lattice_reference as lr
from counts_reference import energy_ev
from generate import THICKNESS_PER_B, read_awr

EDGES = np.arange(800.0, 950.25, 0.5)
LEVEL = 1e7  # counts / us
ALPHA, BETA, STORAGE = 2.0, 0.5, 0.2  # 1/us, 1/us, fraction
REACH_US = 40.0


def cdf(delay):
    """CDF of the prompt/storage emission delay. Integrate Eq. 10' term by term."""
    x = np.maximum(delay, 0.0)
    delta = ALPHA - BETA
    k = ALPHA**3 * BETA / delta**3
    stored = k * (gammainc(1, BETA*x) / BETA - gammainc(1, ALPHA*x) / ALPHA
                  - delta * gammainc(2, ALPHA*x) / ALPHA**2
                  - delta**2 * gammainc(3, ALPHA*x) / ALPHA**3)
    return (1-STORAGE)*gammainc(3, ALPHA*x) + STORAGE*stored


def provenance(narrowest: float, source_commit: str):
    """Bind source files and scalar settings to the generated counts."""
    paths = [Path(__file__), Path(lr.__file__), Path(counts_reference.__file__), Path(generate.__file__)]
    return {
        'generators_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        'awr': read_awr(), 'reach_us': REACH_US, 'narrowest_width_ev': narrowest,
        'sigma_source_commit': source_commit,
        'sigma_grid': {'first_ev': lr.SIGMA_FIRST, 'step_ev': lr.SIGMA_STEP, 'count': lr.SIGMA_COUNT},
    }


def moment_errors(lattice, awr):
    """Check both Fourier levels against analytic spectrum moments at the line.

    The inherited moment helper uses the base one-phonon quadrature at both
    levels. This check does not refine that quadrature or the G(t) table.
    """
    recoil = 4.280412 / awr
    a1, a2, _, _ = lr.analytic_cumulants(lattice, recoil)
    errors = []
    for level in (1, 2):
        mass, mean, k2, _, _ = lr.kernel_moments(lattice, recoil, level)
        error = max(abs(mass-1), abs(mean/a1-1), abs(k2/a2-1))
        assert error < 1e-8, error
        errors.append(float(error))
    return errors


def write(sigma_path: Path, output: Path, narrowest: float, source_commit: str):
    """Write both numerical levels, without rounding or drawing count noise."""
    sigma0 = lr.load_sigma(sigma_path)
    assert np.isfinite(narrowest) and narrowest > 0
    lr.NARROWEST[0] = narrowest  # from the unbroadened_total output, eV
    awr = read_awr()
    # Since 0 <= transmission <= 1, omitted counts are at most
    # phi * bin_width * Pr(delay > REACH_US), for the first bin and hence all bins.
    omitted = float(LEVEL * np.max(np.diff(EDGES)) * (1-cdf(REACH_US)))
    assert 0 <= omitted < 0.01, omitted
    result = {
        'edges_us': EDGES.tolist(), 'open': (LEVEL*np.diff(EDGES)).tolist(),
        'temperature_k': [301.79, 1093.0], 'alpha_per_us': ALPHA,
        'beta_per_us': BETA, 'storage': STORAGE,
        'density_per_barn': THICKNESS_PER_B, 'beam_per_us': LEVEL,
        'flight_path_m': 25.0, 'debye_k': lr.DEBYE_K,
        'omitted_count_bound': omitted,
        'endf_sha256': hashlib.sha256((lr.HERE/'Ta-181-mf2.endf').read_bytes()).hexdigest(),
        'sigma_sha256': hashlib.sha256(sigma_path.read_bytes()).hexdigest(),
        'runs': [],
        **provenance(narrowest, source_commit),
    }
    for temp in result['temperature_k']:
        print(f'Building independent lattice at {temp} K', flush=True)
        lattice = lr.Lattice(temp)
        case = {'temperature_k': temp, 'kernel_moment_relative_errors': moment_errors(lattice, awr), 'levels': []}
        for refinement in (1, 2):
            step = 0.25 / refinement
            u = np.arange(EDGES[0]-REACH_US, EDGES[-1]+step/2, step)
            es = energy_ev(u, 25.0)
            lr.DROPPED[0] = 0.0
            trans = np.array([np.exp(-THICKNESS_PER_B * lr.broadened(
                sigma0, e, lattice, awr, refinement)) for e in es])
            assert np.all(np.isfinite(trans)) and np.all((0 <= trans) & (trans <= 1))
            values = [float(LEVEL*simpson(trans*(cdf(high-u)-cdf(low-u)), x=u))
                      for low, high in zip(EDGES[:-1], EDGES[1:])]
            assert np.all(np.isfinite(values)) and np.all(np.asarray(values) >= 0)
            case['levels'].append({'refinement': refinement, 'step_us': step,
                                   'dropped_kernel_weight': lr.DROPPED[0], 'sample': values})
            print(f'{temp} K level {refinement}; dropped {lr.DROPPED[0]}', flush=True)
        case['max_count_change'] = float(np.max(np.abs(
            np.array(case['levels'][0]['sample'])-case['levels'][1]['sample'])))
        result['runs'].append(case)
    output.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sigma', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--narrowest-width-ev', type=float, required=True)
    parser.add_argument('--sigma-source-commit', required=True)
    args = parser.parse_args()
    write(args.sigma, args.output, args.narrowest_width_ev, args.sigma_source_commit)
