import json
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


def test_exact_two_group_densities():
    energies = np.linspace(43., 57., 81)
    times = np.array([nereids.energy_to_tof(e, 10.) for e in energies])
    groups = []
    for mass, resonance in [(56, 50.), (57, 54.)]:
        isotope = nereids.create_resonance_data(
            26, mass, mass - 1., 1e-5, [(resonance, .5, .15, .8)], formalism="slbw"
        )
        groups.append(nereids.IsotopeGroup.from_data(f"Fe-{mass}", [(isotope, 1.)]))
    densities = [.00012, .00003]
    observed = nereids.forward_model(energies, groups=list(zip(groups, densities)), temperature_k=0.)
    fit = nereids.fit_transmission(
        times, observed, np.full(times.shape, .002), groups=groups,
        initial_densities=[.0001, .0001], flight_path_m=10., temperature_k=0.
    )
    np.testing.assert_allclose(fit.densities, densities, rtol=1e-12, atol=0.)
    assert fit.chi_square < 1e-20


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


def test_mcp_reference_calibration(tmp_path):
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
                                dict(temperature_k=0., t0_us=(.04,-.3,.3), resolution=dict(kind="gaussian",
                                     flight_path_m=10., delta_t_us=.6, delta_l_m=0., delta_e_us=.7),
                                     fixed_log_beam=coeff.tolist(), nodes_per_bin=12, c=1.3))
    assert c["t0_us"] == pytest.approx(0., abs=2e-6)
    (tmp_path / "instrument.json").write_text(json.dumps(c, allow_nan=False))
    entry["initial_density"] = 0.
    np.savez(tmp_path / "spectrum.npz", energies_ev=[45., 50., 55.], transmission=[.8, .8, .8],
             uncertainty=[.1, .1, .1])
    analysis = dict(mode="single_spectrum", data=dict(path="spectrum.npz", kind="transmission_npz"),
                    isotopes=[entry], fit=dict(calibration="instrument.json", temperature_k=0.,
                                               fix_densities=True, normalization=[[1., .1, 2.], 0., 0.]))
    (tmp_path / "analysis.json").write_text(json.dumps({"analysis": analysis}))
    assert server.validate_resonance_dataset(str(tmp_path))["valid"]
    fit = server.process_resonance_dataset(str(tmp_path))
    assert fit["success"], fit
    assert fit["results"]["normalization"][0] == pytest.approx(.8)



@pytest.mark.parametrize("free_time, free_path", [(True, False), (False, True), (True, True), (False, False)],
                         ids=["time", "path", "time_and_path", "resolution"])
def test_reference_geometry_transmission(free_time, free_path):
    isotope, times, y, sigma = _reference()
    width_only = not (free_time or free_path)
    geometry = dict(t0_us=(.01, -.2, .2) if free_time else 0.,
                    flight_path_m=(10.001, 9.9, 10.1) if free_path else 10.)
    if width_only:
        geometry["shape"] = [(.02, 0., .5), 0., 0.]
    calibration = nereids.calibrate_transmission(times, y, sigma, isotope, temperature_k=0., **geometry)
    assert calibration.t0_us == pytest.approx(0., abs=.002)
    assert calibration.flight_path_m == pytest.approx(10., abs=.0002)


@pytest.mark.parametrize("free_time, free_path", [(True, False), (False, True), (True, True), (False, False)],
                         ids=["time", "path", "time_and_path", "resolution"])
def test_reference_geometry_counts(free_time, free_path):
    path = Path(__file__).resolve().parents[1] / "crates/nereids-counts/src/model_tests/detector_counts.csv"
    beam, sample = np.rint(np.loadtxt(path, delimiter=",").T * 1e7).astype(np.uint64)
    isotope, _, _, _ = _reference()
    coeff = .32 * (np.linspace(97 - 7*.6 - 38*.7, 107 + 7*.6 + .7, 4) - 102.)
    width = .6 if free_time or free_path else (.605, .5, .7)
    result = nereids.calibrate_counts(
        sample, beam, np.arange(97, 108.), isotope, temperature_k=0., shape=(width, 0., .7),
        fixed_log_beam=coeff, nodes_per_bin=12, c=1.3, t0_us=(.00001, -.2, .2) if free_time else 0.,
        flight_path_m=(10.000001, 9.9, 10.1) if free_path else 10.,
    )
    assert result.t0_us == pytest.approx(0., abs=.002)
    assert result.flight_path_m == pytest.approx(10., abs=.0002)
