from pathlib import Path

import numpy as np
import nereids
from scripts.reference_flight import energy_at


def _reference():
    isotope = nereids.create_resonance_data(26, 56, 55., 1e-5, [(50., 0.5, 0.15, 0.8)], formalism="slbw")
    times = np.linspace(97., 107., 41)
    energy = energy_at(times, 10.)
    k2 = 2 * 939565420.52 * (55 / 56)**2 * energy / 197326980.4**2
    neutron = .15 * np.sqrt(energy / 50.)
    total = neutron + .8
    xs = np.pi / (100 * k2) * neutron * total / ((energy - 50.)**2 + (total / 2)**2)
    return [(isotope, .00015)], times, np.exp(-.00015 * xs), np.full(times.shape, .001)


def _counts_reference():
    path = Path(__file__).resolve().parents[2] / "crates/nereids-counts/src/model_tests/detector_counts.csv"
    counts = np.rint(np.loadtxt(path, delimiter=",") * 1e7).astype(np.uint64)
    boundaries = np.array([0, 4, 5, 6, 10])
    edges = 97. + boundaries
    beam, sample = np.add.reduceat(counts, boundaries[:-1], axis=0).T
    return edges, beam, sample, _flux()


def _flux():
    t = np.arange(55., 124., .25)
    return list(zip(t, np.exp(.32 * (t - 102.))))


def _geometry_counts():
    path = Path(__file__).resolve().parents[2] / "crates/nereids-counts/src/model_tests/detector_counts.csv"
    beam, sample = np.rint(np.loadtxt(path, delimiter=",").T * 1e7).astype(np.uint64)
    isotope, _, _, _ = _reference()
    return isotope, beam, sample, _flux()
