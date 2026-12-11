from pathlib import Path

import numpy as np
import pytest

import nereids


def _reference():
    isotope = nereids.create_resonance_data(26, 56, 55., 1e-5, [(50., 0.5, 0.15, 0.8)], formalism="slbw")
    times = np.linspace(97., 107., 41)
    energy = 0.5 * 1.67492749804e-27 * (1e7 / times)**2 / 1.602176634e-19
    k2 = 2 * 939565420.52 * (55 / 56)**2 * energy / 197326980.4**2
    neutron = .15 * np.sqrt(energy / 50.)
    total = neutron + .8
    xs = np.pi / (100 * k2) * neutron * total / ((energy - 50.)**2 + (total / 2)**2)
    return [(isotope, .00015)], times, np.exp(-.00015 * xs), np.full(times.shape, .001)


def _counts_reference():
    path = Path(__file__).resolve().parents[1] / "crates/nereids-counts/src/model_tests/detector_counts.csv"
    counts = np.rint(np.loadtxt(path, delimiter=",") * 1e7).astype(np.uint64)
    boundaries = np.array([0, 4, 5, 6, 10])
    edges = 97. + boundaries
    beam, sample = np.add.reduceat(counts, boundaries[:-1], axis=0).T
    coeff = .32 * (np.linspace(edges[0] - 7*.6 - 38*.7, edges[-1] + 7*.6 + .7, 4) - 102.)
    return edges, beam, sample, coeff


def test_weighted_normalization_and_fit_window():
    isotope, times, _, sigma = _reference()
    times, sigma = times[:4], sigma[:4] * [2, 4, 1, 0]
    fit = nereids.fit_transmission(times, [1, 2, 3, np.nan], sigma, [(isotope[0][0], 0.)],
                                  flight_path_m=10., fix_densities=True, temperature_k=0.,
                                  excluded=[False, False, False, True], normalization=[(1., 0., 5.), 0., 0.])
    assert fit.normalization[0] == pytest.approx((.25 + 2/16 + 3) / (.25 + 1/16 + 1))
    assert fit.covariance[0][0] == pytest.approx(1e-6 / (.25 + 1/16 + 1))
    assert fit.reference_energy_ev == pytest.approx(0.5 * 1.67492749804e-27 * 1e14 / (1.602176634e-19 * times[0] * times[2]))


def test_density_map_and_cancellation():
    isotope, times, values, sigma = _reference()
    cube = np.tile(values[:, None, None], (1, 2, 2))
    fit = nereids.map_transmission(times, cube, np.broadcast_to(sigma[:, None, None], cube.shape), isotope,
                                  temperature_k=0., flight_path_m=10., progress=lambda done, total: done == 2)
    assert not fit.complete and fit.n_converged == 2 and fit.n_failed == 0
    np.testing.assert_allclose(fit.density_maps[0, 0], .00015, rtol=1e-5)


def test_calibration_exchange():
    isotope, times, values, sigma = _reference()
    c = nereids.calibrate_transmission(times, values, sigma, isotope, temperature_k=0.,
                                      t0_us=(.02, -.3, .3), flight_path_m=(10.001, 9.9, 10.1))
    assert c.t0_us == pytest.approx(0., abs=.002)
    assert c.flight_path_m == pytest.approx(10., abs=.0002)
    args = dict(calibration=nereids.Calibration.from_dict(c.as_dict()), fixed_log_beam=[0.] * 4,
                normalization=[(1., .01, 3.), (0.,)*3, (0.,)*3])
    fit = nereids.fit_counts([80], [100], [100., 101.], [], **args)
    assert fit.normalization[0] == pytest.approx(.8)
    edges, beam, sample, coeff = _counts_reference()
    c = nereids.calibrate_counts(sample, beam, edges, isotope, temperature_k=0.,
                                t0_us=(.04, -.3, .3), flight_path_m=10., shape=(.6, 0., .7),
                                nodes_per_bin=12, fixed_log_beam=coeff, c=1.3)
    assert c.t0_us == pytest.approx(0., abs=2e-6)
    result = nereids.fit_transmission(times, np.full_like(times, .8), sigma, [(isotope[0][0], 0.)],
                                     calibration=c.as_dict(), temperature_k=0., fix_densities=True,
                                     normalization=[(1., .01, 3.), 0., 0.])
    assert result.normalization[0] == pytest.approx(.8)


def test_mcp_reference_calibration():
    pytest.importorskip("fastmcp")
    from nereids.mcp import server

    _, times, y, sigma = _reference()
    entry = {"isotope": "Fe-56", "initial_density": .00015, "synthetic_resonance": {
        "awr": 55., "scattering_radius": 1e-5, "formalism": "slbw",
        "resonances": [[50., .5, .15, .8]]}}
    c = server.calibrate_transmission(times.tolist(), y.tolist(), sigma.tolist(), [entry],
                                      dict(temperature_k=0., t0_us=(.02,-.3,.3), flight_path_m=(10.001,9.9,10.1)))
    assert c["t0_us"] == pytest.approx(0., abs=.002)
    assert c["flight_path_m"] == pytest.approx(10., abs=.0002)
    edges, beam, sample, coeff = _counts_reference()
    c = server.calibrate_counts(sample.tolist(), beam.tolist(), edges.tolist(), [entry],
                                dict(temperature_k=0., t0_us=(.04,-.3,.3), flight_path_m=10., shape=(.6,0.,.7),
                                     fixed_log_beam=coeff.tolist(), nodes_per_bin=12, c=1.3))
    assert c["t0_us"] == pytest.approx(0., abs=2e-6)
