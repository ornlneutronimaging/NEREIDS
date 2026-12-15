import json

import os
from pathlib import Path

import numpy as np
import pytest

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
    path = Path(__file__).resolve().parents[1] / "crates/nereids-counts/src/model_tests/detector_counts.csv"
    counts = np.rint(np.loadtxt(path, delimiter=",") * 1e7).astype(np.uint64)
    boundaries = np.array([0, 4, 5, 6, 10])
    edges = 97. + boundaries
    beam, sample = np.add.reduceat(counts, boundaries[:-1], axis=0).T
    return edges, beam, sample, _flux()


def _flux():
    t = np.arange(55., 124., .25)
    return list(zip(t, np.exp(.32 * (t - 102.))))


def test_exact_two_group_densities():
    energies = np.sort(np.append(np.linspace(43., 57., 81), 50. + 1e-8))
    times = np.array([nereids.energy_to_tof(e, 10.) for e in energies])
    groups = []
    for mass, resonance in [(56, 50.), (57, 54.)]:
        isotope = nereids.create_resonance_data(
            26, mass, mass - 1., 1e-5, [(resonance, .5, .15, .8)], formalism="slbw"
        )
        groups.append(nereids.IsotopeGroup.from_data(f"Fe-{mass}", [(isotope, 1.)]))
    densities = [.00012, .00003]
    observed = nereids.forward_model(energies, resolution="none", groups=list(zip(groups, densities)), temperature_k=0.)
    fit = nereids.fit_transmission(
        times, observed, np.full(times.shape, .002), family="none", groups=groups,
        initial_densities=[.0001, .0001], t0_us=0., flight_path_m=10., temperature_k=0.
    )
    np.testing.assert_allclose(fit.densities, densities, rtol=1e-12, atol=0.)
    assert fit.chi_square < 1e-20
    from nereids import analysis as a
    data = a.Dataset.transmission(observed, np.full(times.shape, .002), times_us=times,
                                  t0_us=0., flight_path_m=10.)
    settings = a.defaults.fit(data, groups)
    with pytest.raises(a.AnalysisError, match="instrument response"):
        a.fit(data, a.Selection.pixel(0, 0), groups, settings)
    settings.instrument = "None"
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
        nereids.fit_transmission(times, observed, np.ones_like(times), family="none", groups=groups, flight_path_m=10.)


def test_weighted_normalization_and_fit_window():
    from _counting_weights import check
    isotope, times, values, sigma = _reference()
    check(isotope, times, values)
    times, sigma = times[:4], sigma[:4] * [2, 4, 1, 0]
    fit = nereids.fit_transmission(times, [1, 2, 3, np.nan], sigma, [(isotope[0][0], 0.)],
                                  family="none", t0_us=0., flight_path_m=10., fix_densities=True, temperature_k=0.,
                                  excluded=[False, False, False, True], normalization=[(1., 0., 5.), 0., 0.])
    assert fit.normalization[0] == pytest.approx((.25 + 2/16 + 3) / (.25 + 1/16 + 1))
    masked = nereids.fit_transmission([110., 120., 130., 900.], [1., 2., 3., np.nan], sigma,
        [(isotope[0][0], 0.)], family="none", t0_us=0., flight_path_m=10., fix_densities=True,
        temperature_k=0., excluded=[False, False, False, True], normalization=[(1., 0., 5.), 0., 0.])
    assert masked._report.provenance.scattering_limit is None
    i = fit.roles.index("normalization coefficient 1")
    cov = np.asarray(fit.covariance)
    assert cov.shape == (len(fit.roles), len(fit.roles))
    assert np.all(np.isnan(np.delete(cov, i, axis=0)))
    assert cov[i, i] == pytest.approx(1e-6 / (.25 + 1/16 + 1))
    cube = np.array([1., 2., 3., np.nan])[:, None, None]
    mapped = nereids.map_transmission(times, cube, sigma[:, None, None], [(isotope[0][0], 0.)],
            family="none", t0_us=0., flight_path_m=10., fix_densities=True, temperature_k=0., excluded=[False, False, False, True],
            normalization=[(1., 0., 5.), 0., 0.])
    np.testing.assert_equal(mapped._report.pixel(0, 0).predicted, fit.predicted)
    assert mapped.statistic_map[0, 0] == fit.statistic
    assert mapped.chi_squared_map[0, 0] == pytest.approx(fit.chi_square)
    assert mapped.degrees_of_freedom_map[0, 0] == fit.degrees_of_freedom == 2
    diagnostic = nereids.fit_transmission(times, [1., 1., 1., 1.], [.01, .01, .01, np.inf],
        [(isotope[0][0], 0.)], family="none", fix_densities=True, t0_us=0., flight_path_m=10., temperature_k=0.,
        normalization=[(1., .5, 2.), 0., 0.], background=[0., 0., 0., 0., (3., 0., 8.)])
    from nereids.mcp.workflow import _fit_result_summary
    summary = _fit_result_summary(diagnostic, ["Fe"])
    assert summary["undetermined"] == ["background coefficient 5"]
    assert summary["dropped_infinite_sigma"] == 1
    assert "cannot be checked" in fit.weight_warning
    assert summary["weight_warning"] == fit.weight_warning == mapped.weight_warning
    assert mapped._report.pixel(0, 0).weight_warning == fit.weight_warning
    assert diagnostic.degrees_of_freedom == 1
    assert not diagnostic.errors_conditional and diagnostic.bound_parameters == []

    options = dict(family="none", t0_us=0., flight_path_m=10., fix_densities=True, temperature_k=0.,
                   normalization=[(1., .5, 2.), (0., -.01, .01), 0.])
    material = [(isotope[0][0], 0.)]
    y = np.array([.8, 1., 1.2, 1.4])
    slope = "normalization coefficient 2"
    implicit = dict(options, normalization=None, baseline=True, fit_b2=False, unweighted=True)
    named = dict(implicit, b1_bounds=(-.05, .05))
    automatic = nereids.fit_transmission(times, y, None, material, **implicit)
    explicit = nereids.fit_transmission(times, y, None, material, **named)
    assert automatic.normalization == explicit.normalization
    assert abs(automatic.normalization[1]) == pytest.approx(.05)
    for fitted, origin, hits in [(automatic, "Policy", [slope]), (explicit, "User", [])]:
        term = fitted._report.provenance.settings.spectrum.normalization[1]
        assert (term.lower, term.upper, term.bound_source) == (-.05, .05, origin)
        assert fitted.errors_conditional and fitted.bound_parameters == [slope]
        assert _fit_result_summary(fitted, ["Fe"])["default_bound_parameters"] == hits
    term = automatic._report.provenance.settings.spectrum.normalization[1]
    term.lower = -.05
    assert term.bound_source == "User"
    constrained = nereids.fit_transmission(times, y, None, material, unweighted=True, **options)
    counts = nereids.fit_counts([80, 100, 120, 140], [100]*4, np.arange(97., 102.), material, c=1., **options)
    replay = nereids.map_transmission(times, y[:, None, None], None, material, unweighted=True, **options)
    assert constrained.weight_warning == replay.weight_warning == replay.fits[0, 0].weight_warning
    assert "residual variance" in constrained.weight_warning
    assert counts._report.weight_warning is None
    with pytest.raises(nereids.AnalysisError, match="unweighted"):
        nereids.fit_transmission(times, y, None, material, **options)
    for fitted in (constrained, counts, replay.fits[0, 0]):
        assert fitted.degrees_of_freedom == 2
        assert fitted.errors_conditional and fitted.bound_parameters == [slope]
        assert fitted._report.errors_conditional and fitted._report.bound_parameters == [slope]
        assert fitted._report.estimates[fitted.roles.index(slope)].standard_error is None
    density = nereids.fit_transmission(times, np.full(4, 1.1), np.ones(4), material,
                                       family="none", t0_us=0., flight_path_m=10., temperature_k=0.,
                                       normalization=(1., 0., 0.), density_bounds=[(0., None)])
    assert density.bound_parameters == density._report.bound_parameters == ["density of Fe-56"]
    variance = constrained.chi_square / constrained.degrees_of_freedom
    assert constrained.covariance[i][i] == pytest.approx(variance / 4)
    data = nereids.analysis.Dataset.transmission(y[:, None, None], times_us=times,
                                                unweighted=True, t0_us=0., flight_path_m=10.)
    pixel = replay._report.pixel(0, 0, dataset=data)
    assert pixel.estimates[i].standard_error == pytest.approx(np.sqrt(variance / 4))
    np.testing.assert_allclose(pixel.standardized_residuals.values, pixel.residuals.values / np.sqrt(variance))
    saturated = nereids.fit_transmission(times[:2], y[:2], None, material, unweighted=True, **options)
    assert saturated.degrees_of_freedom == 0 and saturated._report.estimates[i].standard_error is None
    assert np.isnan(constrained.covariance[i + 1]).all()
    assert _fit_result_summary(constrained, ["Fe"])["bound_parameters"] == [slope]
    assert diagnostic.reference_energy_ev == fit.reference_energy_ev
    assert fit.reference_energy_ev == pytest.approx(np.sqrt(energy_at(times[0], 10.) * energy_at(times[2], 10.)))

    isotope, times, values, sigma = _reference()
    fit = nereids.fit_transmission(np.r_[0., times], np.r_[0., values], np.r_[1., sigma], isotope,
                                  family="none", temperature_k=0., t0_us=0., flight_path_m=10., fit_energy_range=(1., 100.))
    assert fit.densities[0] == pytest.approx(.00015, rel=1e-5)


def test_density_map_and_cancellation():
    isotope, times, values, sigma = _reference()
    arms = dict(isotopes=isotope, family="none", temperature_k=0., t0_us=0., flight_path_m=10.,
                normalization=(1., 0., 0.), detect_pixels=False)
    from support.density_spread import check_spread
    check_spread(isotope, times, values, sigma, arms)
    edge_pair = [102.15, 102.25, 102.35]
    sample = np.array([[[2, 2, 0]], [[1, 1, 0]]])
    opened = np.array([[[0, 0, 2]], [[0, 1, 1]]])
    with pytest.raises(ValueError, match="detection requires.*counts"):
        nereids.map_transmission(None, sample.astype(float), opened.astype(float),
                                 bin_edges_us=edge_pair, **(arms | {"detect_pixels": True}))
    sparse = nereids.map_counts(sample, opened, edge_pair, c=1., **arms)
    assert sparse.n_failed == 2 and sparse.density_maps[0, 0, 1] < 0.
    for col, arm in [(0, "open-beam"), (2, "sample")]:
        assert arm in sparse.errors[0, col] and sparse.fits[0, col] is None
        assert np.isnan(sparse.density_maps[0, 0, col])
    values_t, errors_t = nereids.normalize(sample.astype(float), opened.astype(float), 1., 1.)
    ratios = nereids.map_transmission(None, values_t, errors_t, bin_edges_us=edge_pair, **arms)
    assert ratios.n_failed == 2 and np.isnan(ratios.density_maps[0, 0, [0, 2]]).all()
    assert "positive transmission" in ratios.errors[0, 2]
    edges = np.array([102.2, 102.3])
    ratio, error = np.array([1.01]), np.array([.01])
    for bounded in (False, True):
        options = dict(isotopes=isotope, family="none", temperature_k=0., t0_us=0., flight_path_m=10.,
                       normalization=(1., 0., 0.))
        if bounded:
            options["density_bounds"] = [(0., None)]
        counts = nereids.fit_counts([10100], [10000], edges, c=1., **options)
        transmission = nereids.fit_transmission(None, ratio, error, bin_edges_us=edges, **options)
        mapped = nereids.map_counts([[[10100]]], [[[10000]]], edges, c=1., **options)
        image = nereids.map_transmission(None, ratio[:, None, None], error[:, None, None],
                                        bin_edges_us=edges, **options)
        for fitted, result in [(counts, mapped), (transmission, image)]:
            value = fitted.densities[0]
            assert value == 0. if bounded else value < 0.
            assert fitted._report.estimates[0].value == result.density_maps[0, 0, 0] == value
            assert result.fits[0, 0]._report.estimates[0].value == value

    cube = np.tile(values[:, None, None], (1, 2, 2))
    from nereids import analysis as a
    data = a.Dataset.transmission(cube, np.broadcast_to(sigma[:, None, None], cube.shape),
                                  times_us=times, t0_us=0., flight_path_m=10.)
    settings = a.defaults.fit(data, isotope)
    with pytest.raises(a.AnalysisError, match="instrument response"):
        a.map(data, np.ones((2, 2), bool), isotope, settings)
    settings.instrument = "None"
    settings.spectrum.temperature = a.Param.fixed(0.)
    direct = a.map(data, np.ones((2, 2), bool), isotope, settings, progress=lambda done, total, stat: done == 2)
    limited = nereids.map_transmission(times, cube, np.broadcast_to(sigma[:, None, None], cube.shape),
                                       [(isotope[0][0], 2 * isotope[0][1])], family="none", temperature_k=0.,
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
                                  family="none", temperature_k=0., t0_us=0., flight_path_m=10., progress=stop)
    np.testing.assert_equal(fit._report.as_dict(), direct.as_dict())
    np.testing.assert_equal(fit.fits[0, 0]._report.as_dict(), direct.pixel(0, 0).as_dict())
    assert "status_counts" in repr(fit) and fit == fit
    for plane in (fit.degrees_of_freedom_map, fit.refinement_level_map, fit.dropped_infinite_sigma_map):
        assert plane.dtype == float and np.isnan(plane[1]).all()
    assert fit.fits[0, 0].covariance is None
    assert not fit.complete and fit.n_converged == 2 and fit.n_failed == 0
    np.testing.assert_allclose(fit.density_maps[0, 0], .00015, rtol=1e-5)

    failed = nereids.map_transmission(times, values[:, None, None], np.zeros_like(values[:, None, None]), isotope,
                                     family="none", temperature_k=0., t0_us=0., flight_path_m=10.)
    with pytest.raises(a.AnalysisError) as invalid:
        failed._report.pixel(0, 0)
    assert failed.errors[0, 0] == invalid.value.summary
    assert invalid.value.bin == 0
    short = nereids.map_transmission(times[:1], values[:1, None, None], sigma[:1, None, None], isotope,
                                     family="none", temperature_k=0., t0_us=0., flight_path_m=10.)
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
    partial = nereids.map_transmission(times, pair, errors, isotope, family="none", temperature_k=0.,
                                       t0_us=0., flight_path_m=10., excluded=excluded)
    assert np.isnan(np.asarray(partial.fits[0, 0].predicted)[[2, -1]]).all()
    with pytest.raises(a.AnalysisError) as failed:
        partial._report.pixel(0, 1)
    assert failed.value.kind == "Model"
    assert str(failed.value) == str(partial.errors[0, 1]) == "Check the uncertainty at bin 1."

    flat = np.broadcast_to([[[.5, 1., 9.]]], (len(times), 1, 3))
    errors = np.broadcast_to([[[1., 2., 1.]]], flat.shape)
    region = nereids.map_transmission(times, flat, errors, [(isotope[0][0], 0.)], family="none", temperature_k=0.,
                                      fix_densities=True, t0_us=0., flight_path_m=10., normalization=[(1., 0., 10.), 0., 0.],
                                      region_mask=[[True, True, False]])
    assert region.held_nuisance == (("normalization coefficient 1", "free", True),)
    assert region.region_fit.normalization[0] == pytest.approx(.75)
    np.testing.assert_allclose(region.normalization_maps[0], .75)
    settings = a.defaults.fit(None, isotope, path="transmission")
    settings.instrument = "None"
    settings.spectrum.groups[0].density = a.Param.fixed(0.)
    settings.spectrum.temperature = a.Param.fixed(0.)
    sample = np.array([6, 12, 14, 10])[:, None, None] * np.ones((1, 1, 2))
    beam = np.array([0, 9, 6, 5])[:, None, None] * np.ones((1, 1, 2))
    axis = dict(t0_us=0., flight_path_m=10., exposure_ratio=2., detect_pixels=False)
    pixel = a.Selection.pixel(0, 0)
    roi = a.Selection.region([(0, 1, 0, 2)])
    counts = a.Dataset.counts(sample, beam, np.arange(100., 105.), **axis)
    for call, target in [(a.fit, pixel), (a.fit, roi), (a.calibrate, pixel), (a.map, [[True, True]])]:
        with pytest.raises(a.AnalysisError, match="counts likelihood"):
            call(counts, target, isotope, settings)
    settings.region_nuisance = dict(included=a.Selection.map([[True, True]]).Map,
                                    normalization=True, background=False, temperature=False)
    with pytest.raises(a.AnalysisError, match="counts likelihood"):
        a.map(counts, [[True, True]], isotope, settings)
    config = a.defaults.fit(counts)
    config.instrument = "None"
    config.spectrum.temperature = a.Param.fixed(0.)
    for target in [pixel, roi]:
        full = a.fit(counts, target, [], config)
        assert full.estimates[1].value == pytest.approx(42 / 40)
        assert full.degrees_of_freedom == 3
    reduced = a.Dataset.counts(sample[1:], beam[1:], np.arange(101., 105.), **axis)
    assert a.fit(reduced, roi, [], config).estimates[1].value == pytest.approx(36 / 40)
    mapped = a.map(counts, [[True, True]], [], config)
    np.testing.assert_allclose(mapped.estimates["normalization coefficient 1"].value, 42 / 40)
    centers = a.Dataset(sample, open_beam=beam, times_us=np.arange(100., 104.), **axis)
    with pytest.raises(a.AnalysisError, match="edges"):
        a.fit(centers, pixel, [], config)
    sample[0, 0] = [5.5, 6.5]
    fractional = a.Dataset.counts(sample, beam, np.arange(100., 105.), **axis)
    with pytest.raises(a.AnalysisError) as fractional_input:
        a.fit(fractional, roi, [], config)
    assert "integer" in fractional_input.value.detail
    warning = region.region_fit.region_warning
    assert "low-count bias" in warning and "cannot be checked" in warning
    assert region._report.region_warning == warning
    ratios = a.Dataset.transmission(flat, errors, times_us=times, t0_us=0., flight_path_m=10.)
    settings.region_nuisance = None
    assert a.spectrum(ratios, roi).region_warning == warning
    assert a.fit(ratios, roi, isotope, settings).region_warning == warning
    errors = errors.copy()
    for invalid_error in (0., -1., np.nan, -np.inf, np.inf):
        errors[0, 0, 1] = invalid_error
        incomplete = a.Dataset.transmission(flat, errors, times_us=times, t0_us=0., flight_path_m=10.)
        if invalid_error == np.inf:
            assert a.fit(incomplete, roi, isotope, settings).weight_warning
        else:
            with pytest.raises(a.AnalysisError, match="positive uncertainty"):
                a.fit(incomplete, roi, isotope, settings)
    assert a.spectrum(ratios, a.Selection.pixel(0, 0)).region_warning is None
    levels = np.array([[1., 2.], [3., 4.]])
    sparse = nereids.map_transmission(times, np.broadcast_to(levels, (len(times), 2, 2)),
                                      np.ones((len(times), 2, 2)), [(isotope[0][0], 0.)],
                                      family="none", temperature_k=0., fix_densities=True, t0_us=0., flight_path_m=10.,
                                      normalization=[(1., 0., 10.), 0., 0.], dead_pixels=[[True, False], [False, True]])
    np.testing.assert_allclose(sparse.normalization_maps[0], [[np.nan, 2.], [3., np.nan]])


@pytest.mark.skipif(os.getenv("NEREIDS_REGION_COUNTS") != "1", reason="slow: paired Poisson regions")
def test_regional_poisson_spectra():
    from nereids import analysis as a
    truth, charge = .00035, 1.5
    edges = np.linspace(99.05, 105.45, 65)
    times = edges[:-1, None] + .1 * (np.arange(1024) + .5) / 1024
    energy = .5 * 1.67492749804e-27 * 1.e12 / 1.602176634e-19 * (10 / times)**2
    k2 = 2 * 939565420.52 * (55 / 56)**2 * energy / 197326980.4**2
    neutron = .15 * np.sqrt(energy / 50.)
    total = neutron + .8
    xs = np.pi / (100 * k2) * neutron * total / ((energy - 50.)**2 + (total / 2)**2)
    transmission = np.exp(-truth * xs).mean(1)
    [(iron, _)], *_ = _reference()
    isotopes = [(iron, truth)]
    axis = dict(bin_edges_us=edges, t0_us=0., flight_path_m=10., detect_pixels=False)
    mask = np.ones((8, 8), bool)
    settings = a.defaults.fit(None, isotopes, path="transmission")
    settings.instrument = "None"
    settings.spectrum.groups[0].density = a.Param.free(truth, 0., None)
    settings.spectrum.temperature = a.Param.fixed(0.)
    settings.spectrum.normalization = [a.Param.fixed(v) for v in (1., 0., 0.)]
    settings.region_nuisance = dict(included=a.Selection.map(mask).Map, normalization=True,
                                    background=False, temperature=False)

    single = a.FitSettings.from_dict(settings.as_dict())
    single.region_nuisance = None

    def regional(data):
        return a.map(data, mask, isotopes, settings, progress=lambda *_: True).region_fit.estimates[0].value

    for level in (1, 3, 10, 30, 100, 300, 1000, 10000):
        rng = np.random.default_rng([20261215, level])
        beam = rng.poisson(level, (157, 8, 8, 64)).transpose(0, 3, 1, 2)
        sample = rng.poisson(charge * level * transmission, (157, 8, 8, 64)).transpose(0, 3, 1, 2)
        means, sums = [], []
        for s, o in zip(sample, beam):
            y, sigma = nereids.normalize(s.astype(float), o.astype(float), charge, 1.)
            means.append(regional(a.Dataset.transmission(y, sigma, **axis)))
            pair = a.Dataset(s, open_beam=o, exposure_ratio=charge, **axis)
            pooled = a.spectrum(pair, a.Selection.region([(0, 8, 0, 8)]))
            ratios = a.Dataset.transmission(pooled.values, pooled.uncertainty, **axis)
            sums.append(a.fit(ratios, a.Selection.pixel(0, 0), isotopes, single).estimates[0].value)
        s, o = (arm.sum((2, 3)).T[:, None, :].astype(float) for arm in (sample, beam))
        y, sigma = nereids.normalize(s, o, charge, 1.)
        expected = nereids.map_transmission(None, y, sigma, isotopes, normalization=(1., 0., 0.),
                                            family="none", density_bounds=[(0., None)],
                                            temperature_k=0., **axis)
        np.testing.assert_allclose(sums, expected.density_maps[0].ravel(), rtol=1e-9, atol=0.)
        if level <= 10:
            assert abs(np.mean(sums) - truth) < abs(np.mean(means) - truth)


def test_calibration_exchange():
    isotope, times, values, sigma = _reference()
    np.testing.assert_allclose(nereids.predict_binned_transmission([100., 101.], [(isotope[0][0], 0.)], family="none", temperature_k=0., t0_us=0., flight_path_m=10.), [1.])
    for calibrate in (False, True):
        func = nereids.calibrate_transmission if calibrate else nereids.fit_transmission
        material = isotope if calibrate else [(isotope[0][0], 2 * isotope[0][1])]
        geometry = dict(family="none", t0_us=(.02, -.3, .3), flight_path_m=10.) if calibrate else dict(family="none", t0_us=0., flight_path_m=10.)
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
    c, stats = nereids.calibrate_transmission(times, values, sigma, isotope, family="none", temperature_k=0.,
                                      t0_us=(.02, -.3, .3), flight_path_m=(10.001, 9.9, 10.1))
    support = c.as_dict()["reference_support"]
    line, = support["lines"]
    assert (line["energy_ev"], line["bins"]) == (50., len(times))
    assert line["rms"] ** 2 * len(times) == pytest.approx(stats["chi_square"], abs=1e-19)
    assert support["window"]["gaps_ev"] == []
    cut = sigma.copy()
    cut[4:8] = np.inf
    partial, _ = nereids.calibrate_transmission(times, values, cut, isotope, family="none",
        temperature_k=0., t0_us=(.02, -.3, .3), flight_path_m=10.)
    gap, = partial.as_dict()["reference_support"]["window"]["gaps_ev"]
    np.testing.assert_allclose(gap, energy_at(times[[8, 3]] - partial.t0_us, 10.))
    inside = nereids.fit_transmission(times, values, sigma, isotope, calibration=partial,
                                      temperature_k=0., normalization=(1., 0., 0.))
    assert inside.provenance.calibration_coverage.extrapolated
    saved = stats["provenance"]["settings"]
    assert saved["time_zero_us"]["Free"]["bound_source"] == "User"
    assert saved["spectrum"]["normalization"][0]["Free"]["bound_source"] == "Policy"
    assert stats["default_bound_parameters"] == []
    _, limited = nereids.calibrate_transmission(
        times, values * .45, sigma, isotope, family="none", temperature_k=0.,
        t0_us=(.02, -.3, .3), flight_path_m=(10.001, 9.9, 10.1))
    assert limited["errors_conditional"] and "time origin" in limited["bound_parameters"]
    assert limited["default_bound_parameters"] == ["normalization coefficient 1"]
    assert stats["provenance"]["settings"]["instrument"] == "None"
    assert stats["chi_square"] >= 0 and stats["degrees_of_freedom"] == len(times)-3
    fixed, quality = nereids.calibrate_transmission(
        times, values, sigma, isotope, family="none", temperature_k=0., normalization=(1., 0., 0.),
        t0_us=(.02, -.3, .3), flight_path_m=(10.001, 9.9, 10.1))
    assert quality["chi_square"] >= 0 and quality["degrees_of_freedom"] == len(times)-2
    assert fixed.t0_us == pytest.approx(0., abs=.002)
    assert fixed.flight_path_m == pytest.approx(10., abs=.0002)
    from nereids import analysis as a
    data = a.Dataset.transmission(values, sigma, times_us=times, t0_us=.02, flight_path_m=10.001)
    settings = a.defaults.calibration(data, isotope)
    settings.reference.temperature_k = 0.
    with pytest.raises(a.AnalysisError, match="instrument response"):
        a.calibrate(data, a.Selection.pixel(0, 0), isotope, settings)
    settings.instrument = "None"
    settings.reference.temperature_k = None
    with pytest.raises(a.AnalysisError, match="reference temperature"):
        a.calibrate(data, a.Selection.pixel(0, 0), isotope, settings)
    with pytest.raises(a.AnalysisError, match="reference density"):
        nereids.calibrate_transmission(times, values, sigma, [isotope[0][0]], temperature_k=0., family="none",
                                      t0_us=.02, flight_path_m=10.001)
    settings.reference.temperature_k = 0.
    settings.spectrum.groups[0].density = a.Param.fixed(.02)
    settings.time_zero_us = a.Param.free(.02, -.3, .3)
    settings.flight_path_m = a.Param.free(10.001, 9.9, 10.1)
    direct = a.calibrate(data, a.Selection.pixel(0, 0), isotope, settings)
    default = a.defaults.calibration(data, isotope)
    assert default.time_zero_us.bound_source == default.flight_path_m.bound_source == "Policy"
    assert (default.time_zero_us.lower, default.time_zero_us.upper) == (.02 - 10., .02 + 10.)
    assert (default.flight_path_m.lower, default.flight_path_m.upper) == (10.001 * .95, 10.001 * 1.05)
    scalar, _ = nereids.calibrate_transmission(times, values, sigma, isotope, family="none", temperature_k=0.,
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
    assert direct.weight_warning == stats["weight_warning"]
    assert "cannot be checked" in direct.weight_warning
    assert c.t0_us == pytest.approx(0., abs=.002)
    assert c.flight_path_m == pytest.approx(10., abs=.0002)
    args = dict(calibration=nereids.Calibration.from_dict(c.as_dict()), temperature_k=293.6,
                normalization=[(1., .01, 3.), (0.,)*3, (0.,)*3])
    fit = nereids.fit_counts([80], [100], [100., 101.], [], c=1., **args)
    assert fit.normalization[0] == pytest.approx(.8)
    assert not fit.provenance.calibration_coverage.extrapolated
    old = c.as_dict()
    del old["reference_support"]
    args["calibration"] = nereids.Calibration.from_dict(old)
    replay = nereids.fit_counts([80], [100], [100., 101.], [], c=1., **args)
    assert replay.provenance.calibration_coverage.status == "Unknown"
    edges, beam, sample, flux = _counts_reference()
    c, stats = nereids.calibrate_counts(sample, beam, edges, isotope, temperature_k=0.,
                                t0_us=(.04, -.3, .3), flight_path_m=10., shape=(.6, 0., .7),
                                nodes_per_bin=4, incident_flux=flux, c=1.3)
    data = a.Dataset.counts(sample, beam, edges, exposure_ratio=1.3, t0_us=.04, flight_path_m=10., incident_flux=flux)
    settings = a.defaults.calibration(data, isotope)
    settings.reference.temperature_k = 0.
    settings.time_zero_us = a.Param.free(.04, -.3, .3)
    settings.flight_path_m = a.Param.fixed(10.)
    settings.nodes_per_bin = 4
    settings.instrument = {"Gaussian": [a.Param.fixed(v) for v in (.6, 0., .7)]}
    direct = a.calibrate(data, a.Selection.pixel(0, 0), isotope, settings)
    assert direct.calibration.as_dict() == c.as_dict()
    assert direct.statistic == stats["deviance"]
    line, = c.as_dict()["reference_support"]["lines"]
    assert line["rms"] ** 2 * line["bins"] == pytest.approx(stats["deviance"], abs=1e-9)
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


def test_moderator_pre_origin_limit():
    isotope, _, _, _ = _reference()
    edges = 127.8 + .16 * np.arange(7)
    counts = np.full(6, 1000)
    pulse = dict(family="moderator", extend_response_nearest=True, shape=(.48, .27, .1, .13, 0., 0.), grid=(5., 300., 3, 32), temperature_k=293.6)
    c, stats = nereids.calibrate_counts(counts, counts, edges, [], c=1., t0_us=(0., 0., 1.), flight_path_m=25.,
                                        **pulse)
    assert stats["max_pre_origin_fraction"] == pytest.approx(4.995099348963058e-7, rel=1e-10, abs=0.)
    with pytest.raises(nereids.CountsFitError, match="Too much of the pulse") as rejected:
        nereids.fit_counts(counts, counts, edges, [], c=1., calibration=c, extend_response_nearest=True, temperature_k=293.6, pre_origin_limit=1e-8)
    assert "pre_origin_limit" in rejected.value.detail
    fitted_beam = nereids.fit_counts(counts, counts, edges, [], c=1., calibration=c, extend_response_nearest=True, temperature_k=293.6, pre_origin_limit=2e-6)
    assert fitted_beam.expected_open == pytest.approx(counts)
    assert c.as_dict()["moderator"] == [["sqrt_energy", [.48, .27]], .1, ["constant", [.13]], 0., 0.]
    flat = nereids.fit_transmission(None, np.full(6, .8), np.ones(6), [(isotope[0][0], 0.)],
                                    bin_edges_us=edges, calibration=c, extend_response_nearest=True, fix_densities=True,
                                    temperature_k=0., normalization=[(1., .1, 2.), 0., 0.])
    assert flat.normalization[0] == pytest.approx(.8)
    assert flat.max_pre_origin_fraction == pytest.approx(3.79384167575198e-7, rel=1e-10)
    direct = nereids.fit_counts(counts, counts, edges, [], c=1., t0_us=0., flight_path_m=25.,
                                **pulse)
    assert direct.max_pre_origin_fraction == pytest.approx(stats["max_pre_origin_fraction"])
    with pytest.raises(ValueError, match="Too much of the pulse") as rejected:
        nereids.calibrate_counts(counts, counts, edges, [], c=1., t0_us=(0., 0., 1.), flight_path_m=25.,
                                 pre_origin_limit=1e-8, **pulse)
    assert "127.800000" in rejected.value.detail and "pre_origin_limit" in rejected.value.detail


@pytest.fixture(scope="module")
def storage_fraction_data():
    isotope, _, _, _ = _reference()
    e = np.arange(97., 112., .75)
    initial = np.full(len(e) - 1, 3_000_000)
    sample_options = dict(c=1., temperature_k=0., t0_us=0., flight_path_m=10., family="moderator", extend_response_nearest=True,
                          grid=(5., 300., 4, 32), fix_densities=True)
    opened, sample = nereids.predict_counts(e, initial, isotope, **sample_options,
                                shape=(.48, .27, .2, .13, 0., 0.))

    sample_options["shape"] = (.48, .27, .2, (0., 0., .3), 0., 0.)
    return np.rint(sample), np.rint(opened), e, isotope, sample_options


def test_storage_fraction_iteration_limit(storage_fraction_data):
    sample, opened, edges, isotope, options = storage_fraction_data
    for budget, repeats in [(2, 0), (5, 1)]:
        with pytest.raises(nereids.CountsDidNotConverge, match="The fit stopped after") as stop:
            nereids.fit_counts(sample, opened, edges, isotope, **options, max_iter=budget)
        assert str(stop.value) == stop.value.summary
        assert "iteration limit" in stop.value.detail and "flat-flux fraction" in stop.value.detail
        assert stop.value.omission_repeats == repeats
        assert stop.value.pre_origin_limit == 1e-6
        if repeats:
            assert 0 < stop.value.max_pre_origin_fraction <= 1e-6
        else:
            assert stop.value.max_pre_origin_fraction > .03


def test_storage_fraction_recovery(storage_fraction_data):
    sample, opened, edges, isotope, options = storage_fraction_data
    fitted = nereids.fit_counts(sample, opened, edges, isotope, **options, max_iter=200)
    assert fitted.roles[-1] == "storage fraction"
    assert fitted.fitted_calibration.as_dict()["values"][0] == pytest.approx(.13, abs=1e-5)
    cube = np.full((len(edges) - 1, 1, 1), 3_000_000)
    with pytest.raises(nereids.CountsFitError, match="Calibrate the moderator shape first"):
        nereids.map_counts(cube, cube, edges, isotope, **options)


def test_mcp_reference_calibration(tmp_path):
    pytest.importorskip("fastmcp")
    from nereids.mcp import server

    _, times, y, sigma = _reference()
    entry = {"isotope": "Fe-56", "initial_density": .00015, "synthetic_resonance": {
        "awr": 55., "scattering_radius": 1e-5, "formalism": "slbw",
        "resonances": [[50., .5, .15, .8]]}}
    c = server.calibrate_transmission(times.tolist(), y.tolist(), sigma.tolist(), [entry],
                                      dict(family="none", temperature_k=0., t0_us=(.02,-.3,.3), flight_path_m=(10.001,9.9,10.1)))
    assert c["fit_statistics"]["weight_warning"] and "chi_square" in c["fit_statistics"]
    assert c["calibration"]["t0_us"] == pytest.approx(0., abs=.002)
    assert c["calibration"]["flight_path_m"] == pytest.approx(10., abs=.0002)
    edges, beam, sample, flux = _counts_reference()
    c = server.calibrate_counts(sample.tolist(), beam.tolist(), edges.tolist(), [entry],
                                dict(temperature_k=0., t0_us=(.04,-.3,.3), resolution=dict(kind="gaussian",
                                     flight_path_m=10., delta_t_us=.6, delta_l_m=0., delta_e_us=.7),
                                     incident_flux=flux, nodes_per_bin=4, c=1.3))
    assert c["fit_statistics"]["weight_warning"] is None and "deviance" in c["fit_statistics"]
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


def _moderator_calibration(counts_path, index, truth, *, precise=True):
    isotopes, _, _, _ = _reference()
    edges = np.arange(100., 105.01, .5)
    common = dict(family="moderator", extend_response_nearest=True, temperature_k=0., flight_path_m=10., grid=(5., 300., 2, 32))
    shape = [.48, .27, .2, 0., 0., 0.]
    shape[index] = truth
    if counts_path:
        common["c"] = 1.
        if precise:
            common.update(nodes_per_bin=8, pre_origin_limit=1e-10)
        opened, sample = nereids.predict_counts(
            edges, 1e9*np.diff(edges), isotopes, fix_densities=True, shape=shape, t0_us=0., **common)
        args = (np.floor(sample), np.floor(opened), edges, isotopes)
        calibrate = nereids.calibrate_counts
    else:
        dummy = np.full(len(edges)-1, 500_000_000)
        sigma = np.full(len(dummy), .001)
        common["bin_edges_us"] = edges
        data = nereids.fit_transmission(None, dummy, sigma, isotopes,
                                        fix_densities=True, shape=shape, t0_us=0., **common)
        args = (None, data.predicted, sigma, isotopes)
        calibrate = nereids.calibrate_transmission

    def recover(start, bound):
        shape[index] = (start, 0., 1.)
        origin = (.001, -.1, .1) if truth == 0. else 0.
        cal, stats = calibrate(*args, t0_us=origin, shape=shape, **common)
        assert stats["threads_used"] == 1
        tolerance = 2e-6 if precise else 2e-5
        assert cal.as_dict()["values"][-1] == pytest.approx(truth if bound == "free" else 0., abs=tolerance)
        assert cal.active_bounds == (["free", bound] if truth == 0. else [bound])
        if bound == "lower":
            assert stats["errors_conditional"] and cal.covariance_roles[-1] in stats["bound_parameters"]
            assert stats["degrees_of_freedom"] == len(edges) - 4
        assert abs(cal.t0_us) < 1e-6

    return recover


@pytest.mark.parametrize("counts_path", [False, True], ids=["transmission", "counts"])
@pytest.mark.parametrize("index", [4, 5], ids=["burst", "channel"])
def test_moderator_width_recovery(index, counts_path):
    recover = _moderator_calibration(counts_path, index, .05)
    recover(.2, "free")
    recover(0., "undetermined" if counts_path else "free")
    if counts_path:
        _moderator_calibration(True, index, .05, precise=False)(.2, "free")


@pytest.mark.parametrize("counts_path", [False, True], ids=["transmission", "counts"])
def test_moderator_width_lower_bound(counts_path):
    for index in (4, 5):
        _moderator_calibration(counts_path, index, 0.)(.2, "lower")


@pytest.mark.parametrize("free_time, free_path", [(True, False), (False, True), (True, True), (False, False)],
                         ids=["time", "path", "time_and_path", "resolution"])
def test_reference_geometry_transmission(free_time, free_path):
    isotope, times, y, sigma = _reference()
    width_only = not (free_time or free_path)
    geometry = dict(t0_us=(.01, -.2, .2) if free_time else 0.,
                    flight_path_m=(10.001, 9.9, 10.1) if free_path else 10.)
    if width_only:
        geometry["shape"] = [(.02, 0., .5), 0., 0.]
    else:
        geometry["family"] = "none"
    calibration, stats = nereids.calibrate_transmission(times, y, sigma, isotope, temperature_k=0., **geometry)
    assert calibration.t0_us == pytest.approx(0., abs=.002)
    assert calibration.flight_path_m == pytest.approx(10., abs=.0002)


@pytest.mark.parametrize("free_time, free_path", [(True, False), (False, True), (True, True), (False, False)],
                         ids=["time", "path", "time_and_path", "resolution"])
def test_reference_geometry_counts(free_time, free_path):
    isotope, beam, sample, flux = _geometry_counts()
    width = .6 if free_time or free_path else (.605, .5, .7)
    result, stats = nereids.calibrate_counts(
        sample, beam, np.arange(97, 108.), isotope, temperature_k=0., shape=(width, 0., .7),
        incident_flux=flux, nodes_per_bin=4, c=1.3, t0_us=(.00001, -.2, .2) if free_time else 0.,
        flight_path_m=(10.000001, 9.9, 10.1) if free_path else 10.,
    )
    assert result.t0_us == pytest.approx(0., abs=.002)
    assert result.flight_path_m == pytest.approx(10., abs=.0002)
    assert stats["threads_used"] == 1


def _geometry_counts():
    path = Path(__file__).resolve().parents[1] / "crates/nereids-counts/src/model_tests/detector_counts.csv"
    beam, sample = np.rint(np.loadtxt(path, delimiter=",").T * 1e7).astype(np.uint64)
    isotope, _, _, _ = _reference()
    return isotope, beam, sample, _flux()


def test_counts_calibration_defaults():
    isotope, beam, sample, flux = _geometry_counts()
    scalar, stats = nereids.calibrate_counts(
        sample, beam, np.arange(97, 108.), isotope, temperature_k=0., shape=(.6, 0., .7),
        incident_flux=flux, nodes_per_bin=4, c=1.3, t0_us=.00001, flight_path_m=10.000001,
    )
    assert stats["threads_used"] == 1
    assert scalar.covariance_roles == ["time origin", "flight path", "timing width"]
    from nereids import analysis as a
    data = a.Dataset.counts(sample, beam, np.arange(97, 108.), exposure_ratio=1.3, t0_us=.00001, flight_path_m=10.000001)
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
    args = dict(family="none", t0_us=0., flight_path_m=10., temperature_k=0., fix_densities=True,
                normalization=[(.45, 0., 1.), 0., 0.], background=[0., 0., 1/scale, 0., 0.])
    isotopes = [(isotope[0][0], 0.)]
    flux = [(98., 98.), (107., 107.)]
    nodes, weights = np.polynomial.legendre.leggauss(16)

    def expected(knots):
        def mean(a, b):
            cuts = [a] + [t for t, _ in knots if a < t < b] + [b]
            x = np.asarray(cuts)
            t = x[:-1, None] + (1 + nodes) * np.diff(x)[:, None] / 2
            w = weights * np.diff(x)[:, None] * np.interp(t, *zip(*knots))
            return .5 + np.average(np.sqrt(energy_at(t, 10.)), weights=w) / scale

        return np.array([mean(a, b) for a, b in zip(edges[:-1], edges[1:])])

    for bins, times in [(edges, centres), (edges[::-1], centres[::-1])]:
        y = expected(flux)[::1 if bins[0] < bins[-1] else -1]
        fit = nereids.fit_transmission(times, y, np.full(3, .001), isotopes,
                                       bin_edges_us=bins, incident_flux=flux, **args)
        assert not fit.extensions
        with pytest.raises(nereids.AnalysisError, match="extend_flux_nearest"):
            nereids.predict_binned_transmission(bins, isotopes, incident_flux=[(100., 1.)], **args)
        assert fit.bin_averaged and fit.normalization[0] == pytest.approx(.5, abs=1e-12)
        np.testing.assert_allclose(fit.predicted, y, atol=1e-12, rtol=0)
    y = expected([(98., 1.), (107., 1.)])
    flat = nereids.map_transmission(None, y[:, None, None], np.full((3, 1, 1), .001), isotopes,
                                    bin_edges_us=edges, **args)
    assert flat.fits[0, 0].bin_averaged
    assert flat.fits[0, 0].normalization[0] == pytest.approx(.5, abs=1e-12)
    centre, half_width, height = 98.9, .01, 200.
    flux = [(98., 1.), (centre-half_width, 1.), (centre, 1.+height), (centre+half_width, 1.), (107., 1.)]
    y = expected(flux)
    narrow = nereids.fit_transmission(centres, y, np.full(3, .001), isotopes,
                                      bin_edges_us=edges, incident_flux=flux, **args)
    np.testing.assert_allclose(narrow.predicted, y, atol=1e-12, rtol=0)
    with pytest.raises(ValueError):
        nereids.fit_transmission(centres, y, np.ones(3), isotopes, bin_edges_us=edges[::-1], **args)
    with pytest.raises(ValueError):
        nereids.fit_transmission(centres, y, np.ones(3), isotopes, incident_flux=flux, **args)


@pytest.mark.skipif(os.getenv("NEREIDS_BIN_QUADRATURE") != "1", reason="slow: joint thermometry on paired detector arms")
def test_common_bin_integrals():
    _pre_origin_calibration()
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
                                     c=1., nodes_per_bin=1, **args)
        assert ratio.bin_averaged
        for fit in (ratio, counts):
            np.testing.assert_allclose(fit.densities, [.00025, .00045], rtol=1e-5, atol=0)
            assert abs(fit.temperature_k-296.) < .05
            assert fit.max_grid_shift <= .1


def _pre_origin_calibration():
    material = nereids.create_resonance_data(26, 56, 55., 1e-5, [(195., .5, .3, 2.)], formalism="slbw")
    isotopes = [(material, .00015)]
    edges = 127.8 + .16*np.arange(12)
    dummy = np.full(11, 1_600_000)
    sigma = np.full(11, 1e-5)
    options = dict(family="moderator", extend_response_nearest=True, flight_path_m=25., temperature_k=0., grid=(5., 300., 3, 32))
    limit = 3.79384167575198e-7 * (1 + 1e-6)
    for rate in [.102, .098]:
        truth = (.48, .27, rate, .13, 0., 0.)
        predicted = nereids.fit_transmission(None, dummy, sigma, isotopes, bin_edges_us=edges,
                                             fix_densities=True, shape=truth, t0_us=0., **options).predicted
        opened, sample = nereids.predict_counts(
            edges, 1e8*np.diff(edges), isotopes, c=1., fix_densities=True, shape=truth, t0_us=0.,
            **options)
        fit = dict(**options, pre_origin_limit=limit,
                   shape=(.48, .27, (.1, .08, .2), .13, 0., 0.))
        def transmission():
            return nereids.calibrate_transmission(None, predicted, sigma, isotopes, bin_edges_us=edges, t0_us=0., **fit)
        def paired():
            return nereids.calibrate_counts(np.rint(sample), np.rint(opened),
                                            edges, isotopes, c=1., t0_us=0., **fit)
        for call, error in [(transmission, nereids.TransmissionPreOriginLimitError),
                            (paired, nereids.CountsPreOriginLimitError)]:
            if rate > .1:
                cal, _ = call()
                assert cal.as_dict()["values"][0] == pytest.approx(rate, abs=2e-5)
            else:
                with pytest.raises(error, match="pressing against the pre-origin limit") as stop:
                    call()
                assert str(stop.value) == stop.value.summary
                assert "127.800000" in stop.value.detail and "pre_origin_limit" in stop.value.detail
                assert stop.value.pre_origin_limit == limit
                assert stop.value.fraction > limit
                assert stop.value.time_us == edges[0]
                assert stop.value.bin_end_us == edges[1]
                fit["shape"] = (.48, .27, (.1, .08, .1), .13, 0., 0.)
                with pytest.raises(error, match="pressing against the pre-origin limit"):
                    call()
                if call is paired:
                    fit["shape"] = (.48, .27, (.15, .08, .2), .13, 0., 0.)
                    fit["max_iter"] = 12
                    with pytest.raises(error, match="pressing against the pre-origin limit"):
                        call()
                fit["shape"] = (.48, .27, (.1, .08, .2), .13, 0., 0.)
