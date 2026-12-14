import json

import os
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
    return edges, beam, sample, {"knots_us": [edges[0] - 7*.6 - 38*.7, edges[-1] + 7*.6 + .7], "coefficients": coeff.tolist()}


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
        initial_densities=[.0001, .0001], t0_us=0., flight_path_m=10., temperature_k=0.
    )
    np.testing.assert_allclose(fit.densities, densities, rtol=1e-12, atol=0.)
    assert fit.chi_square < 1e-20
    from nereids import analysis as a
    data = a.Dataset.transmission(observed, np.full(times.shape, .002), times_us=times,
                                  t0_us=0., flight_path_m=10.)
    settings = a.defaults.fit(data, groups)
    settings.spectrum.temperature = a.Param.fixed(0.)
    for group in settings.spectrum.groups:
        group.density.start = .0001
    direct = a.fit(data, a.Selection.pixel(0, 0), groups, settings)
    np.testing.assert_equal(direct.as_dict(), fit._report.as_dict())
    with pytest.raises(a.AnalysisError) as cancelled:
        a.fit(data, a.Selection.pixel(0, 0), groups, settings, progress=lambda done, total, stat: done == 0)
    assert cancelled.value.kind == "Cancelled" and cancelled.value.message == str(cancelled.value)
    with pytest.raises(a.AnalysisError) as bad:
        a.fit(a.Dataset.transmission(observed, np.zeros_like(times), times_us=times, t0_us=0., flight_path_m=10.),
              a.Selection.pixel(0, 0), groups, settings)
    assert bad.value.bin == 0 and bad.value.time_us == times[0] and bad.value.kind == "Model"
    assert "InvalidSigma" not in str(bad.value)
    with pytest.raises(a.AnalysisError, match="time origin"):
        nereids.fit_transmission(times, observed, np.ones_like(times), groups=groups, flight_path_m=10.)


def test_weighted_normalization_and_fit_window():
    isotope, times, _, sigma = _reference()
    times, sigma = times[:4], sigma[:4] * [2, 4, 1, 0]
    fit = nereids.fit_transmission(times, [1, 2, 3, np.nan], sigma, [(isotope[0][0], 0.)],
                                  t0_us=0., flight_path_m=10., fix_densities=True, temperature_k=0.,
                                  excluded=[False, False, False, True], normalization=[(1., 0., 5.), 0., 0.])
    assert fit.normalization[0] == pytest.approx((.25 + 2/16 + 3) / (.25 + 1/16 + 1))
    i = fit.roles.index("normalization coefficient 1")
    cov = np.asarray(fit.covariance)
    assert cov.shape == (len(fit.roles), len(fit.roles))
    assert np.all(np.isnan(np.delete(cov, i, axis=0)))
    assert cov[i, i] == pytest.approx(1e-6 / (.25 + 1/16 + 1))
    cube = np.array([1., 2., 3., np.nan])[:, None, None]
    mapped = nereids.map_transmission(times, cube, sigma[:, None, None], [(isotope[0][0], 0.)],
            t0_us=0., flight_path_m=10., fix_densities=True, temperature_k=0., excluded=[False, False, False, True],
            normalization=[(1., 0., 5.), 0., 0.])
    np.testing.assert_equal(mapped._report.pixel(0, 0).predicted, fit.predicted)
    assert mapped.statistic_map[0, 0] == fit.statistic
    assert mapped.chi_squared_map[0, 0] == pytest.approx(fit.chi_square)
    assert mapped.degrees_of_freedom_map[0, 0] == fit.degrees_of_freedom == 2
    diagnostic = nereids.fit_transmission(times, [1., 1., 1., 1.], [.01, .01, .01, np.inf],
        [(isotope[0][0], 0.)], fix_densities=True, t0_us=0., flight_path_m=10., temperature_k=0.,
        normalization=[(1., .5, 2.), 0., 0.], background=[0., 0., 0., 0., (3., 0., 8.)])
    from nereids.mcp.workflow import _fit_result_summary
    summary = _fit_result_summary(diagnostic, ["Fe"])
    assert summary["undetermined"] == ["background coefficient 5"]
    assert summary["dropped_infinite_sigma"] == 1
    assert diagnostic.reference_energy_ev == fit.reference_energy_ev
    assert fit.reference_energy_ev == pytest.approx(0.5 * 1.67492749804e-27 * 1e14 / (1.602176634e-19 * times[0] * times[2]))

    isotope, times, values, sigma = _reference()
    fit = nereids.fit_transmission(np.r_[0., times], np.r_[0., values], np.r_[1., sigma], isotope,
                                  temperature_k=0., t0_us=0., flight_path_m=10., fit_energy_range=(1., 100.))
    assert fit.densities[0] == pytest.approx(.00015, rel=1e-5)


def test_density_map_and_cancellation():
    isotope, times, values, sigma = _reference()
    cube = np.tile(values[:, None, None], (1, 2, 2))
    from nereids import analysis as a
    data = a.Dataset.transmission(cube, np.broadcast_to(sigma[:, None, None], cube.shape),
                                  times_us=times, t0_us=0., flight_path_m=10.)
    settings = a.defaults.fit(data, isotope)
    settings.spectrum.temperature = a.Param.fixed(0.)
    direct = a.map(data, np.ones((2, 2), bool), isotope, settings, progress=lambda done, total, stat: done == 2)
    limited = nereids.map_transmission(times, cube, np.broadcast_to(sigma[:, None, None], cube.shape),
                                       [(isotope[0][0], 2 * isotope[0][1])], temperature_k=0.,
                                       t0_us=0., flight_path_m=10., max_iter=0)
    with pytest.raises(nereids.TransmissionDidNotConverge) as stopped:
        limited._report.pixel(0, 0)
    err = stopped.value
    assert limited.errors[0, 0] == err.summary
    assert isinstance(err, nereids.TransmissionDidNotConverge)
    assert isinstance(err, a.AnalysisError) and err.iterations == 0
    assert err.summary and err.detail and err.parameter_names
    caller_times = times.copy()
    def stop(done, total):
        if done == 0:
            caller_times.fill(0.)
            cube.fill(0.)
        return done == 2
    fit = nereids.map_transmission(caller_times, cube, np.broadcast_to(sigma[:, None, None], cube.shape), isotope,
                                  temperature_k=0., t0_us=0., flight_path_m=10., progress=stop)
    np.testing.assert_equal(fit._report.as_dict(), direct.as_dict())
    np.testing.assert_equal(fit.fits[0, 0]._report.as_dict(), direct.pixel(0, 0).as_dict())
    assert "status_counts" in repr(fit) and fit == fit
    for plane in (fit.degrees_of_freedom_map, fit.refinement_level_map, fit.dropped_infinite_sigma_map):
        assert plane.dtype == float and np.isnan(plane[1]).all()
    assert fit.fits[0, 0].covariance is None
    assert not fit.complete and fit.n_converged == 2 and fit.n_failed == 0
    np.testing.assert_allclose(fit.density_maps[0, 0], .00015, rtol=1e-5)

    failed = nereids.map_transmission(times, values[:, None, None], np.zeros_like(values[:, None, None]), isotope,
                                     temperature_k=0., t0_us=0., flight_path_m=10.)
    with pytest.raises(a.AnalysisError) as invalid:
        failed._report.pixel(0, 0)
    assert failed.errors[0, 0] == invalid.value.summary
    assert invalid.value.bin == 0
    short = nereids.map_transmission(times[:1], values[:1, None, None], sigma[:1, None, None], isotope,
                                     temperature_k=0., t0_us=0., flight_path_m=10.)
    with pytest.raises(a.AnalysisError) as insufficient:
        short._report.pixel(0, 0)
    assert short._report.status_counts.input == 1
    assert insufficient.value.kind == "Input"
    assert (insufficient.value.included, insufficient.value.free) == (1, 2)
    pair = np.tile(values[:, None, None], (1, 1, 2))
    errors = np.broadcast_to(sigma[:, None, None], pair.shape).copy()
    errors[-1, 0, 0] = np.inf
    errors[0, 0, 1] = 0.
    excluded = np.zeros(pair.shape, bool)
    excluded[2, 0, 0] = True
    partial = nereids.map_transmission(times, pair, errors, isotope, temperature_k=0.,
                                       t0_us=0., flight_path_m=10., excluded=excluded)
    assert np.isnan(np.asarray(partial.fits[0, 0].predicted)[[2, -1]]).all()
    with pytest.raises(a.AnalysisError) as failed:
        partial._report.pixel(0, 1)
    assert failed.value.kind == "Model"
    assert str(failed.value) == str(partial.errors[0, 1]) == "Check the uncertainty at bin 1."

    flat = np.broadcast_to([[[.5, 1., 9.]]], (len(times), 1, 3))
    errors = np.broadcast_to([[[1., 2., 1.]]], flat.shape)
    region = nereids.map_transmission(times, flat, errors, [(isotope[0][0], 0.)], temperature_k=0.,
                                      fix_densities=True, t0_us=0., flight_path_m=10., normalization=[(1., 0., 10.), 0., 0.],
                                      region_mask=[[True, True, False]])
    assert region.held_nuisance == (("normalization coefficient 1", "free", True),)
    assert region.region_fit.normalization[0] == pytest.approx(.75)
    np.testing.assert_allclose(region.normalization_maps[0], .75)
    levels = np.array([[1., 2.], [3., 4.]])
    sparse = nereids.map_transmission(times, np.broadcast_to(levels, (len(times), 2, 2)),
                                      np.ones((len(times), 2, 2)), [(isotope[0][0], 0.)],
                                      temperature_k=0., fix_densities=True, t0_us=0., flight_path_m=10.,
                                      normalization=[(1., 0., 10.), 0., 0.], dead_pixels=[[True, False], [False, True]])
    np.testing.assert_allclose(sparse.normalization_maps[0], [[np.nan, 2.], [3., np.nan]])


def test_calibration_exchange():
    isotope, times, values, sigma = _reference()
    np.testing.assert_allclose(nereids.predict_binned_transmission([100., 101.], [(isotope[0][0], 0.)], temperature_k=0., t0_us=0., flight_path_m=10.), [1.])
    for calibrate in (False, True):
        func = nereids.calibrate_transmission if calibrate else nereids.fit_transmission
        material = isotope if calibrate else [(isotope[0][0], 2 * isotope[0][1])]
        geometry = dict(t0_us=(.02, -.3, .3), flight_path_m=10.) if calibrate else dict(t0_us=0., flight_path_m=10.)
        history = []
        def report(iteration, total, statistic):
            history.append((iteration, total, statistic))
            return iteration == 1
        with pytest.raises(nereids.TransmissionDidNotConverge) as stop:
            func(times, values, sigma, material, temperature_k=0., **geometry, progress=report, max_iter=17)
        assert history[0][:2] == (0, 17) and history[-1][1] == 17
        assert history[0][2] > history[-1][2]
        assert stop.value.cancelled and stop.value.iterations == history[-1][0] == 1
        assert stop.value.statistic == history[-1][2] and stop.value.moving
        assert stop.value.parameter_names[0].startswith("density group 1 (")
        assert "timing width" in stop.value.parameter_names
        assert len(stop.value.parameters) == len(stop.value.parameter_names) == len(stop.value.active_bounds)
        with pytest.raises(nereids.TransmissionDidNotConverge) as stop:
            func(times, values, sigma, material, temperature_k=0., **geometry, max_iter=0)
        assert stop.value.iterations == 0 and not stop.value.cancelled
        def interrupt(*args):
            raise KeyboardInterrupt
        with pytest.raises(KeyboardInterrupt):
            func(times, values, sigma, material, temperature_k=0., **geometry, progress=interrupt)
    c, stats = nereids.calibrate_transmission(times, values, sigma, isotope, temperature_k=0.,
                                      t0_us=(.02, -.3, .3), flight_path_m=(10.001, 9.9, 10.1))
    assert stats["chi_square"] >= 0 and stats["degrees_of_freedom"] == len(times)-3
    fixed, quality = nereids.calibrate_transmission(
        times, values, sigma, isotope, temperature_k=0., normalization=(1., 0., 0.),
        t0_us=(.02, -.3, .3), flight_path_m=(10.001, 9.9, 10.1))
    assert quality["chi_square"] >= 0 and quality["degrees_of_freedom"] == len(times)-2
    assert fixed.t0_us == pytest.approx(0., abs=.002)
    assert fixed.flight_path_m == pytest.approx(10., abs=.0002)
    from nereids import analysis as a
    data = a.Dataset.transmission(values, sigma, times_us=times, t0_us=.02, flight_path_m=10.001)
    settings = a.defaults.calibration(data, isotope)
    settings.spectrum.temperature = a.Param.fixed(0.)
    settings.time_zero_us = a.Param.free(.02, -.3, .3)
    settings.flight_path_m = a.Param.free(10.001, 9.9, 10.1)
    direct = a.calibrate(data, a.Selection.pixel(0, 0), isotope, settings)
    default = a.defaults.calibration(data, isotope)
    assert (default.time_zero_us.lower, default.time_zero_us.upper) == (.02 - 10., .02 + 10.)
    assert (default.flight_path_m.lower, default.flight_path_m.upper) == (10.001 * .95, 10.001 * 1.05)
    scalar, _ = nereids.calibrate_transmission(times, values, sigma, isotope, temperature_k=0.,
                                               t0_us=.02, flight_path_m=10.001)
    assert scalar.covariance_roles == ["time origin", "flight path"]
    assert default.time_zero_us.lower <= scalar.t0_us <= default.time_zero_us.upper
    assert default.flight_path_m.lower <= scalar.flight_path_m <= default.flight_path_m.upper
    records = []
    for pulse in (dict(delta_t_us=.02), dict(family="gaussian", delta_t_us=.02), dict(shape=[.02, 0., 0.])):
        gaussian, _ = nereids.calibrate_transmission(times, values, sigma, isotope, temperature_k=0.,
                                                    t0_us=.01, flight_path_m=10.001, **pulse)
        assert gaussian.covariance_roles == ["time origin", "flight path", "timing width"]
        records.append(gaussian.as_dict())
    assert records[0] == records[1] == records[2]
    assert direct.calibration.as_dict() == c.as_dict()
    assert direct.statistic == stats["chi_square"]
    assert c.t0_us == pytest.approx(0., abs=.002)
    assert c.flight_path_m == pytest.approx(10., abs=.0002)
    args = dict(calibration=nereids.Calibration.from_dict(c.as_dict()), fixed_log_beam={"knots_us": [99., 108.], "coefficients": [0.] * 4},
                normalization=[(1., .01, 3.), (0.,)*3, (0.,)*3])
    fit = nereids.fit_counts([80], [100], [100., 101.], [], **args)
    assert fit.normalization[0] == pytest.approx(.8)
    edges, beam, sample, coeff = _counts_reference()
    c, stats = nereids.calibrate_counts(sample, beam, edges, isotope, temperature_k=0.,
                                t0_us=(.04, -.3, .3), flight_path_m=10., shape=(.6, 0., .7),
                                nodes_per_bin=12, fixed_log_beam=coeff, c=1.3)
    data = a.Dataset.counts(sample, beam, edges, exposure_ratio=1.3, t0_us=.04, flight_path_m=10.)
    settings = a.defaults.calibration(data, isotope)
    settings.spectrum.temperature = a.Param.fixed(0.)
    settings.time_zero_us = a.Param.free(.04, -.3, .3)
    settings.flight_path_m = a.Param.fixed(10.)
    settings.beam_shape = coeff
    settings.nodes_per_bin = 12
    settings.instrument = {"Gaussian": [a.Param.fixed(v) for v in (.6, 0., .7)]}
    direct = a.calibrate(data, a.Selection.pixel(0, 0), isotope, settings)
    assert direct.calibration.as_dict() == c.as_dict()
    assert direct.statistic == stats["deviance"]
    prior = nereids.Calibration.from_dict(c.as_dict() | {"t0_us": .1, "flight_path_m": 10.1})
    settings.instrument = {"Gaussian": [a.Param.free(.3, .2, .8), a.Param.fixed(0.), a.Param.fixed(.3)]}
    repeated = a.calibrate(data, a.Selection.pixel(0, 0), isotope, settings, calibration=prior)
    assert repeated.calibration.as_dict() == c.as_dict()
    assert repeated.statistic == direct.statistic
    assert stats["deviance"] >= 0 and stats["termination"] == "stationary"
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
    assert c["calibration"]["t0_us"] == pytest.approx(0., abs=.002)
    assert c["calibration"]["flight_path_m"] == pytest.approx(10., abs=.0002)
    edges, beam, sample, coeff = _counts_reference()
    c = server.calibrate_counts(sample.tolist(), beam.tolist(), edges.tolist(), [entry],
                                dict(temperature_k=0., t0_us=(.04,-.3,.3), resolution=dict(kind="gaussian",
                                     flight_path_m=10., delta_t_us=.6, delta_l_m=0., delta_e_us=.7),
                                     fixed_log_beam=coeff, nodes_per_bin=12, c=1.3))
    assert c["calibration"]["t0_us"] == pytest.approx(0., abs=2e-6)
    (tmp_path / "instrument.json").write_text(json.dumps(c["calibration"], allow_nan=False))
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
    calibration, stats = nereids.calibrate_transmission(times, y, sigma, isotope, temperature_k=0., **geometry)
    assert calibration.t0_us == pytest.approx(0., abs=.002)
    assert calibration.flight_path_m == pytest.approx(10., abs=.0002)


@pytest.mark.parametrize("free_time, free_path", [(True, False), (False, True), (True, True), (False, False)],
                         ids=["time", "path", "time_and_path", "resolution"])
def test_reference_geometry_counts(free_time, free_path):
    path = Path(__file__).resolve().parents[1] / "crates/nereids-counts/src/model_tests/detector_counts.csv"
    beam, sample = np.rint(np.loadtxt(path, delimiter=",").T * 1e7).astype(np.uint64)
    isotope, _, _, _ = _reference()
    knots = [97 - 7*.6 - 38*.7, 107 + 7*.6 + .7]
    coeff = {"knots_us": knots, "coefficients": .32 * (np.linspace(*knots, 4) - 102.)}
    width = .6 if free_time or free_path else (.605, .5, .7)
    result, stats = nereids.calibrate_counts(
        sample, beam, np.arange(97, 108.), isotope, temperature_k=0., shape=(width, 0., .7),
        fixed_log_beam=coeff, nodes_per_bin=12, c=1.3, t0_us=(.00001, -.2, .2) if free_time else 0.,
        flight_path_m=(10.000001, 9.9, 10.1) if free_path else 10.,
    )
    assert result.t0_us == pytest.approx(0., abs=.002)
    assert result.flight_path_m == pytest.approx(10., abs=.0002)
    if not free_time and not free_path:
        scalar, _ = nereids.calibrate_counts(
            sample, beam, np.arange(97, 108.), isotope, temperature_k=0., shape=(.6, 0., .7),
            fixed_log_beam=coeff, nodes_per_bin=12, c=1.3, t0_us=.00001, flight_path_m=10.000001,
        )
        assert scalar.covariance_roles == ["time origin", "flight path", "timing width"]
        from nereids import analysis as a
        data = a.Dataset.counts(sample, beam, np.arange(97, 108.), t0_us=.00001, flight_path_m=10.000001)
        default = a.defaults.calibration(data, isotope)
        assert (default.time_zero_us.lower, default.time_zero_us.upper) == (.00001 - 10., .00001 + 10.)
        assert (default.flight_path_m.lower, default.flight_path_m.upper) == (10.000001 * .95, 10.000001 * 1.05)
        assert default.time_zero_us.lower <= scalar.t0_us <= default.time_zero_us.upper
        assert default.flight_path_m.lower <= scalar.flight_path_m <= default.flight_path_m.upper
        assert 0. <= scalar.as_dict()["gaussian"][0] <= 20.


def test_bin_flux_and_orientation():
    isotope, _, _, _ = _reference()
    edges = np.array([98., 100., 103., 107.])
    centres = (edges[:-1] + edges[1:]) / 2
    scale = np.sqrt(0.5 * 1.67492749804e-27 / 1.602176634e-19) * 1e7
    args = dict(t0_us=0., flight_path_m=10., temperature_k=0., fix_densities=True,
                normalization=[(.45, 0., 1.), 0., 0.], background=[0., 0., 1/scale, 0., 0.])
    isotopes = [(isotope[0][0], 0.)]
    flux = [(98., 98.), (107., 107.)]
    for bins, times in [(edges, centres), (edges[::-1], centres[::-1])]:
        y = .5 + 1/times
        fit = nereids.fit_transmission(times, y, np.full(3, .001), isotopes,
                                       bin_edges_us=bins, incident_flux=flux, **args)
        assert fit.bin_averaged and fit.normalization[0] == pytest.approx(.5, abs=1e-12)
        np.testing.assert_allclose(fit.predicted, y, atol=1e-12, rtol=0)
    y = .5 + np.diff(np.log(edges))/np.diff(edges)
    flat = nereids.map_transmission(None, y[:, None, None], np.full((3, 1, 1), .001), isotopes,
                                    bin_edges_us=edges, **args)
    assert flat.fits[0, 0].bin_averaged
    assert flat.fits[0, 0].normalization[0] == pytest.approx(.5, abs=1e-12)
    centre, half_width, height = 98.9, .01, 200.
    flux = [(98., 1.), (centre-half_width, 1.), (centre, 1.+height), (centre+half_width, 1.), (107., 1.)]
    a, b = centre-half_width, centre+half_width
    triangle = height/half_width * (b*np.log1p(half_width/centre) - a*np.log1p(half_width/a))
    y[0] = .5 + (np.log(edges[1]/edges[0]) + triangle)/(edges[1]-edges[0]+height*half_width)
    narrow = nereids.fit_transmission(centres, y, np.full(3, .001), isotopes,
                                      bin_edges_us=edges, incident_flux=flux, **args)
    np.testing.assert_allclose(narrow.predicted, y, atol=1e-12, rtol=0)
    with pytest.raises(ValueError):
        nereids.fit_transmission(centres, y, np.ones(3), isotopes, bin_edges_us=edges[::-1], **args)
    with pytest.raises(ValueError):
        nereids.fit_transmission(centres, y, np.ones(3), isotopes, incident_flux=flux, **args)


@pytest.mark.skipif(os.getenv("NEREIDS_BIN_QUADRATURE") != "1", reason="slow: joint thermometry on paired detector arms")
def test_common_bin_integrals():
    isotopes = [(nereids.create_resonance_data(z, a, mass, 1e-5, [(e, .5, .15, .8)], formalism="slbw"), start)
                for z, a, mass, e, start in [(26, 56, 55, 48, .00022), (9, 19, 19, 58, .00040)]]
    path = Path(__file__).resolve().parents[1] / "crates/nereids-counts/src/model_tests/grid_counts.csv"
    table = np.loadtxt(path, delimiter=",")
    args = dict(flight_path_m=25., t0_us=2., fit_temperature=True, temperature_k=290.,
                temperature_bounds=(100., 600.), delta_t_us=1., delta_l_m=.01)
    for width in [.125, .25, 2.]:
        lo, beam, sample, _, _ = table[table[:, 0] == width, 1:].T
        edges = np.r_[lo, lo[-1]+width]
        y = sample/beam
        ratio = nereids.fit_transmission(None, y, np.full_like(y, .001), isotopes, bin_edges_us=edges, **args)
        counts = nereids.fit_counts(sample.astype(np.uint64), beam.astype(np.uint64), edges, isotopes,
                                     fixed_log_beam={"knots_us": [99., 108.], "coefficients": [np.log(1e10)]*4}, nodes_per_bin=1, **args)
        assert ratio.bin_averaged
        for fit in (ratio, counts):
            np.testing.assert_allclose(fit.densities, [.00025, .00045], rtol=1e-5, atol=0)
            assert abs(fit.temperature_k-296.) < .05
            assert fit.max_grid_shift <= .1
