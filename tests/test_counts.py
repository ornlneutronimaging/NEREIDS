import json
import os
from pathlib import Path

import numpy as np
import pytest

import nereids
from nereids import analysis as engine
import _spectra as cases
from scripts.reference_flight import energy_at


def _isotope():
    return nereids.create_resonance_data(26, 56, 55, 1e-5, [(50.0, 0.5, 0.15, 0.8)], formalism="slbw")


def test_measured_edges_and_reference_only_geometry(tmp_path):
    for n in (3, 4):
        beam = np.full(n, 100)
        edges = np.arange(100., 101. + n)
        groups = [(_isotope(), 0.0001)]
        data = engine.Dataset.counts(beam, beam, edges, flight_path_m=10., t0_us=0., exposure_ratio=1.)
        settings = engine.defaults.fit(data, groups, path="transmission")
        settings.instrument = "None"
        settings.spectrum.temperature = engine.Param.fixed(0.)
        settings.spectrum.excluded = np.arange(n) == 1
        prediction = engine.predict_bins(data, groups, settings)
        assert prediction.shape == (n,)
        assert np.isnan(prediction[1]) and np.isfinite(prediction[0])
        np.testing.assert_array_equal(prediction, engine.predict_bins(data, groups, settings, beam))
        with pytest.raises(nereids.AnalysisError, match="expected open counts"):
            engine.predict_bins(data, groups)
        settings = engine.defaults.fit(data, groups)
        settings.instrument = "None"
        settings.spectrum.temperature = engine.Param.fixed(0.)
        settings.spectrum.excluded = np.arange(n) == 1
        settings.background_shapes = [np.ones(n), np.ones(n)]
        settings.background_scales = [engine.Param.free(2., 0., 3.), engine.Param.free(3., 0., 4.)]
        counts = engine.predict_bins(data, groups, settings, beam)
        assert counts.shape == (2, n)
        assert np.isnan(counts[:, 1]).all()
        assert counts[0, 0] == 102. and counts[1, 0] > 3.

    fits = np.array([[nereids.TransmissionFit()]], dtype=object)
    errors = np.array([[None]], dtype=object)
    mapped = nereids.TransmissionMap(fits, errors, True, 1)
    assert isinstance(mapped.fits[0, 0], nereids.TransmissionFit)
    fits = np.array([[nereids.CountsFit()]], dtype=object)
    counts_map = nereids.CountsMap(*([np.ones((1, 1))] * 9), fits, errors)
    assert counts_map.complete and counts_map.n_total == 1
    assert isinstance(counts_map.fits[0, 0], nereids.CountsFit)


    counts = np.array([10, 20, 30, 40])
    missing_edges = "Measured detector time-bin edges in microseconds are required."
    for edges in (None, [101, 102, 103, 104]):
        with pytest.raises(nereids.CountsFitError) as exc:
            engine.fit(*cases.counts("fit", counts, counts, edges, []))
        assert str(exc.value) == missing_edges

    gaussian_input = ("Supply starting Gaussian widths using delta_t_us (µs), delta_l_m (m) or delta_e_us (µs). "
                      "At least one must be positive.")
    moderator_input = ("Supply moderator shape as alpha_sqrt (µs⁻¹ eV⁻½), alpha_constant (µs⁻¹), beta (µs⁻¹), "
                       "storage_fraction (dimensionless), burst_sigma_us (µs) and channel_fwhm_us (µs), in that order.")
    spectrum = np.array([100])
    for path, data in [
        ("counts", nereids.analysis.Dataset.counts(spectrum, spectrum, [100., 101.], exposure_ratio=1.)),
        ("transmission", nereids.analysis.Dataset.transmission([1.], [.01], times_us=[100.])),
    ]:
        for family, units, empty, n in [
            ("gaussian", gaussian_input, [], 3),
            ("moderator", moderator_input, {}, 6),
        ]:
            settings = nereids.analysis.FitSettings(path)
            zeros = [nereids.analysis.Param.fixed(0.)] * n
            for params in [empty, zeros if n == 3 else dict(shape=zeros, energy_bounds=[1., 10.], grid_shape=[2, 32])]:
                settings.instrument = {family.title(): params}
                with pytest.raises(nereids.AnalysisError) as exc:
                    nereids.analysis.fit(data, nereids.analysis.Selection.pixel(0, 0), [], settings)
                assert str(exc.value) == units

    gaussian = _counts_calibration(flight_path_m=10., delta_t_us=.6, delta_l_m=.01, delta_e_us=.7)
    assert gaussian["gaussian"] == pytest.approx([.6, .01, .7])
    path_only = _counts_calibration(flight_path_m=10., delta_t_us=0., delta_l_m=.01)
    assert path_only["gaussian"] == [0., .01, 0.]
    assert path_only["covariance_roles"] == ["TimeZero"]
    with pytest.raises(nereids.AnalysisError) as exc:
        _counts_calibration(flight_path_m=10., delta_t_us=(0., 0., 1.), delta_l_m=.01)
    assert str(exc.value) == "Supply a positive starting Gaussian time width in microseconds."
    import h5py
    project_path = Path(__file__).resolve().parents[1] / "crates/nereids-io/tests/data/project-v21.h5"
    with h5py.File(project_path) as project:
        assert set(gaussian) == set(project["results/calibration_report/calibration"])
    table = tmp_path / "delay.txt"
    table.write_text("triangular\n-----\n50.0 0\n-1 0\n0 1\n1 0\n\n100.0 0\n-1 0\n0 1\n1 0\n")
    resolution = nereids.load_resolution(str(table), 10.)
    record = _counts_calibration(resolution=resolution)
    assert record == _counts_calibration(resolution=resolution, family="fixed")
    assert record["covariance_roles"] == ["TimeZero"]
    assert record["flight_path_m"] == 10.
    assert record["ref_energies"] == [50., 100.]
    assert _counts_calibration(resolution=resolution, family="tabulated") == _counts_calibration(
        resolution=resolution, family="tabulated", shape=(1., 0.))
    material = nereids.create_resonance_data(26, 56, 55., 1e-5,
        [(50., .5, .15, .8), (92., .5, .15, .8)], formalism="slbw")
    times = np.r_[np.linspace(71., 80., 20), np.linspace(97., 107., 21)]
    sigma = np.full_like(times, .001)
    pulse = dict(isotopes=[(material, .00015)], t0_us=0., temperature_k=0., resolution=resolution,
                 family="tabulated", normalization=[1., 0., 0.], width_reference_ev=70.)
    reference = engine.fit(*cases.transmission("fit", times, np.ones_like(times), sigma, fix_densities=True,
                                         shape=(1., 0.), **pulse))
    table_fit, _ = cases.reference(engine.calibrate(*cases.transmission("calibrate", times, reference.predicted, sigma, **pulse)))
    explicit, _ = cases.reference(engine.calibrate(*cases.transmission("calibrate", times, reference.predicted, sigma, shape=(1., 0.), **pulse)))
    assert table_fit.covariance_roles == ["time origin", "flight path", "width scale", "width exponent"]
    assert table_fit.as_dict() == explicit.as_dict()
    with pytest.raises(nereids.AnalysisError) as exc:
        _counts_calibration(flight_path_m=10., family="gaussian")
    assert str(exc.value) == gaussian_input
    with pytest.raises(nereids.AnalysisError) as exc:
        _counts_calibration(flight_path_m=10., t0_us=(0.,)*3)
    assert str(exc.value) == "Free at least one geometry or pulse parameter for calibration."


def _counts_calibration(t0_us=(0., -.2, .2), **instrument):
    calibration, report = cases.reference(engine.calibrate(*cases.counts("calibrate",
        [100, 100], [100, 100], [99., 100., 101.], [(_isotope(), .00015)], temperature_k=0., t0_us=t0_us,
        c=1., incident_flux=[(90., 1.), (91., 2.)], **instrument)))
    assert not report.provenance.as_dict().get("warnings")
    return calibration.as_dict()


def test_moderator_roles():
    moderator = nereids.IkedaCarpenter(
        10., 1., 200., nereids.EnergyLaw.const(1.), .25, nereids.EnergyLaw.const(.25), 2, 400)
    held = _counts_calibration(resolution=moderator, family="fixed")
    assert held["covariance_roles"] == ["TimeZero"] and held["moderator"][1] == .25
    fitted = _counts_calibration(
        flight_path_m=10., family="moderator", grid=(1., 200., 2, 400), normalization=(1.,0.,0.),
        shape=[(.2, .1, .3), 1., .25, .25, 0., 0.])
    assert fitted["covariance_roles"] == ["TimeZero", "AlphaSqrt"]

    edges = np.arange(100., 105.01, .5)
    isotopes = [(_isotope(), .00015)]
    settings = dict(family="moderator", temperature_k=0., flight_path_m=10.,
                    grid=(5., 300., 2, 32), c=1., nodes_per_bin=8, pre_origin_limit=1e-10)
    shape = [.48, .27, .2, 0., 0., 0.]
    opened, sample = cases.bins(edges, isotopes,
                                             fix_densities=True, shape=shape, t0_us=0., **settings, beam=1e9 * np.diff(edges))

    def fit(width):
        shape[4] = width
        cal, _ = cases.reference(engine.calibrate(*cases.counts("calibrate", np.floor(sample), np.floor(opened), edges, isotopes,
                                           t0_us=(.001, -.1, .1), shape=shape, **settings)))
        return cal.as_dict()

    assert fit(0.)["covariance_roles"] == ["TimeZero"]
    for upper in [1., 1e200, np.inf]:
        record = fit((0., 0., upper))
        assert record["covariance_roles"] == ["TimeZero", "BurstSigma"]
        assert len(record["values"]) == len(record["active_bounds"]) == len(record["covariance"]) == 2
    finite = "Supply finite numbers and valid analysis fields."
    for width, message in [
        ((-.1, -1., 1.), "Choose nonnegative moderator widths."),
        ((-.1, 0., 1.), "Choose finite starts inside the bounds for instrument parameters."),
        ((np.nan, 0., 1.), finite), ((np.inf, 0., np.inf), finite), ((-np.inf, -np.inf, 1.), finite),
        ((0., np.nan, 1.), finite), ((0., 0., np.nan), finite),
    ]:
        with pytest.raises(nereids.AnalysisError) as exc:
            fit(width)
        assert str(exc.value) == message
    underflow = "positive width start or bound underflows when squared"
    for width, detail in [
        ((0., -1., 0.), "free width bounds must span a nonzero interval after squaring"),
        ((1e-200, 1e-200, .5), underflow),
        ((1e-200, 0., .5), underflow),
        ((.1, 1e-200, .5), underflow),
        ((0., 0., 1e-200), underflow),
    ]:
        with pytest.raises(nereids.AnalysisError) as exc:
            fit(width)
        assert exc.value.summary == "Check the counts and fit settings."
        assert exc.value.detail == detail

    for edge in [-1., 0., np.nan, np.inf, -np.inf, 99., 100., 103.]:
        with pytest.raises(nereids.AnalysisError) as exc:
            cases.bins([100., edge, 102.], isotopes, fix_densities=True,
                                    t0_us=0., flight_path_m=10., c=1., family="none", temperature_k=0., beam=[100., 100.])
        if edge in (99., 100., 103.):
            assert exc.value.summary == "Check the counts and fit settings."
            assert exc.value.detail == "included detector times must be positive and increasing"
        else:
            message = "The fit window contains no usable bins. Widen the fit window." if np.isfinite(edge) else finite
            assert str(exc.value) == message


def test_fixed_transmission_normalization_and_pixel_errors(monkeypatch):
    edges = [100.0, 101.0]
    kwargs = dict(family="none", t0_us=0., flight_path_m=10, c=2, baseline=True, fit_b1=False, fit_b2=False, b0_bounds=(0.01, 2.0))
    for vary in (False, True):
        with pytest.raises(nereids.AnalysisError, match="temperature"):
            engine.fit(*cases.counts("fit", [80], [100], edges, [], fit_temperature=vary, **kwargs))
    kwargs["temperature_k"] = 293.6
    fit = engine.fit(*cases.counts("fit", [80], [100], edges, [], **kwargs))
    assert cases.estimate(fit, "normalization coefficient 1").value == pytest.approx(0.4)
    assert fit.termination_code == "stationary"

    sample = np.array([500_000_000, 1_500_000_016])
    beam = np.full(2, 1_000_000_000)
    args = ([100., 101., 102.], [])
    geometry = dict(t0_us=0., flight_path_m=10., c=1., family="none", temperature_k=293.6)
    stopped_fit = engine.fit(*cases.counts("fit", sample, beam, *args, **geometry))
    assert (stopped_fit.termination_code, stopped_fit.iterations, cases.estimate(stopped_fit, "normalization coefficient 1").value) == ("roundoff", 0, 1.)
    mapped = engine.map(*(detector := cases.counts("map", sample[:, None, None], beam[:, None, None], *args, **geometry)))
    assert mapped.pixel(0, 0).termination_code == "roundoff"
    assert (mapped.converged.sum(), mapped.failed.sum(), (mapped.fitted | mapped.failed).sum()) == (0, 0, 1)
    assert not mapped.failed[0, 0] and not mapped.converged[0, 0]
    assert fit.counts.half_deviance == pytest.approx(0.0, abs=1e-11)
    assert fit.degrees_of_freedom == 0
    with pytest.raises(nereids.AnalysisError, match="instrument response"):
        cases.bins(edges, [], t0_us=0., flight_path_m=10., c=2, temperature_k=293.6, beam=[100.])
    expected = cases.bins(edges, [], family="none", t0_us=0., flight_path_m=10.,
                                      c=2, temperature_k=293.6, normalization=(.4,0.,0.), beam=[100.])
    assert expected.provenance["settings"]["instrument"] == "None"
    with pytest.warns(UserWarning, match="Bound-atom and coherent"):
        low = cases.bins([320., 324.], [], **geometry, beam=[100.])
    assert 4.9 < low.provenance["scattering_limit"]["minimum_ev"] < 5.
    edge = cases.bins([320., nereids.energy_to_tof(5., 10.)], [], **geometry, beam=[100.])
    assert edge.provenance.get("scattering_limit") is None
    np.testing.assert_allclose(expected, [[100.], [80.]])
    with pytest.raises(nereids.AnalysisError):
        cases.reference(engine.calibrate(*cases.counts("calibrate", [80], [100], edges, [], **kwargs)))
    options = dict(kwargs, b0_bounds=(.01, 2.))
    with pytest.raises(nereids.CountsDidNotConverge) as initial:
        engine.fit(*cases.counts("fit", [80], [100], edges, [], **options, b0_init=1.17, progress=lambda *_: True))
    start = dict(zip(initial.value.parameter_names, initial.value.parameters))
    assert start["normalization coefficient 1"] == 1.17
    for cancelled, limit in ((False, 1), (True, 10)):
        history = []
        def report(iteration, total, statistic):
            history.append((iteration, total, statistic))
            return cancelled and iteration == 1
        with pytest.raises(nereids.CountsDidNotConverge) as stopped:
            engine.fit(*cases.counts("fit", [80], [100], edges, [], **options, progress=report, max_iter=limit))
        err = stopped.value
        assert history[0][:2] == (0, limit) and history[-1][1] == limit
        assert history[0][2] > history[-1][2]
        assert err.iterations == history[-1][0] == 1
        assert not err.no_progress and err.insensitive == []
        assert err.statistic == history[-1][2] and err.cancelled == cancelled
        assert err.moving and len(err.parameters) == len(err.parameter_names) == len(err.active_bounds)
    with pytest.raises(nereids.CountsFitError) as invalid:
        engine.fit(*cases.counts("fit", [80], [100], edges, [], t0_us=0., flight_path_m=10.,
                          c=1., family="none", temperature_k=293.6, normalization=[-1., 0., 0.]))
    assert (invalid.value.arm, invalid.value.time_us, invalid.value.value) == ("sample", 100.5, -1.)
    limited = engine.map(*cases.counts("map", [[[80]]], [[[100]]], edges, [], max_iter=0, **kwargs))
    with pytest.raises(nereids.CountsDidNotConverge) as stopped:
        limited.pixel(0, 0)
    error = stopped.value
    assert isinstance(error, nereids.CountsDidNotConverge)
    assert isinstance(error, nereids.FitDidNotConverge)
    assert error.iterations == 0 and error.summary and error.detail
    assert len(error.active_bounds) == len(error.parameters) == len(error.parameter_names)
    result = engine.map(*cases.counts("map", [[[80, 0]]], [[[100, 0]]], edges, [], **kwargs))
    assert result.statistic[0, 0] == pytest.approx(fit.statistic)
    assert result.converged.sum() == 1
    assert result.failed.sum() == 0
    assert result.detected_count == 1 and result.exposure_source == "explicit"
    failed = engine.map(*cases.counts("map", [[[80, 0]]], [[[100, 0]]], edges, [], detect_pixels=False, **kwargs))
    assert failed.failed.sum() == 1 and failed.detected_count == 0
    with pytest.raises(nereids.CountsFitError) as exc:
        failed.pixel(0, 1)
    assert exc.value.kind == "Input" and "no counts" in str(exc.value)
    assert "no included counts" in exc.value.detail
    assert result.status_counts.masked == 1
    assert result.threads_used == 1
    with monkeypatch.context() as env:
        env.setenv("RAYON_NUM_THREADS", "1")
        pixels = ([[[80, 81, 82]]], [[[100, 100, 100]]], edges, [])
        serial = engine.map(*cases.counts("map", *pixels, **kwargs))
        assert serial.threads_used == 1
        parallel = engine.map(*cases.counts("map", *pixels, threads=3, **kwargs))
        env.setenv("RAYON_NUM_THREADS", "3")
        automatic = engine.map(*cases.counts("map", *pixels, **kwargs))
        assert automatic.threads_used == parallel.threads_used
        assert automatic.provenance.settings.threads is None
        assert serial.statistic.tobytes() == parallel.statistic.tobytes() == automatic.statistic.tobytes()
    from nereids import analysis as a
    data = a.Dataset.counts([[[80, 0]]], [[[100, 0]]], edges, exposure_ratio=2., t0_us=0., flight_path_m=10.)
    settings = a.defaults.fit(data)
    settings.instrument = "None"
    settings.spectrum.temperature = a.Param.fixed(293.6)
    settings.spectrum.normalization[0] = a.Param.free(1., .01, 2.)
    direct = a.map(data, [[True, True]], [], settings)
    np.testing.assert_equal(result.as_dict(), direct.as_dict())
    np.testing.assert_equal(result.pixel(0, 0).as_dict(), direct.pixel(0, 0).as_dict())
    assert result.pixel(0, 0).covariance is None
    observed = direct.pixel(0, 0, data)
    replay = direct.pixel(0, 0)
    assert observed.count_errors is None and replay.count_errors is None
    np.testing.assert_equal(observed.counts.sample, [80])
    np.testing.assert_equal(observed.predicted, replay.predicted)
    assert not replay.counts.expected_sample.size and not replay.counts.expected_open.size
    assert cases.estimate(result.pixel(0, 0), "normalization coefficient 1").value == pytest.approx(0.4)

    groups = [(_isotope(), .00012)]
    beam = np.full((22, 1, 2), 1000000)

    def pair(sample):
        return a.Dataset.counts(sample, beam, np.linspace(97., 108., 23), exposure_ratio=1., t0_us=0., flight_path_m=10.)

    data = pair(beam)
    settings = a.defaults.fit(data, groups)
    settings.instrument = "None"
    spec = settings.spectrum
    spec.groups[0].density = a.Param.fixed(.00012)
    spec.temperature = a.Param.fixed(300.)
    spec.normalization[0] = a.Param.fixed(1.)
    settings.background[0] = a.Param.fixed(.01)
    sample = a.predict_bins(data, groups, settings, beam[:, 0, 0])[1]
    spec.groups[0].density = a.Param.fixed(.00015)
    other = a.predict_bins(data, groups, settings, beam[:, 0, 0])[1]
    spec.groups[0].density = a.Param.fixed(.00012)
    data = pair(np.broadcast_to(np.rint(sample)[:, None, None], beam.shape))
    spec.temperature = a.Param.free(295., 150., 450.)
    spec.normalization[0] = a.Param.free(.95, .5, 1.5)
    settings.background[0] = a.Param.free(.009, .005, .015)
    region = a.fit(data, a.Selection.region([(0, 1, 0, 2)]), groups, settings)
    assert all(region.estimates[i].standard_error > 0 for i in (1, 2, 5))
    np.testing.assert_allclose([region.estimates[i].value for i in (1, 2, 5)], [300., 1., .01], rtol=2e-5)
    spec.reference_ev = region.reference_energy_ev
    spec.temperature, spec.normalization[0], settings.background[0] = (
        a.Param.fixed(region.estimates[i].value) for i in (1, 2, 5))
    data = pair(np.rint(np.stack([sample, other], axis=1))[:, None, :])
    spec.groups[0].density = a.Param.free(.00010, 0., .001)
    mapped = a.map(data, a.Selection.region([]), groups, settings)
    assert mapped.converged.all()
    for x, density in enumerate([.00012, .00015]):
        held = mapped.pixel(0, x, data)
        assert held.reference_energy_ev == region.reference_energy_ev
        assert held.estimates[0].value == pytest.approx(density, rel=1e-6)
        assert held.statistic < 2e-6
        for i in (1, 2, 5):
            assert held.estimates[i].value == region.estimates[i].value

    with pytest.raises(a.AnalysisError, match="proton charges.*exposure ratio"):
        a.Dataset.counts([1], [2], edges)
    for charge in (0., -1., np.nan):
        override = a.Dataset.counts([1], [2], edges, proton_charges=(1., charge), exposure_ratio=2.)
        assert override.exposure_source == "explicit"
        with pytest.raises(nereids.AnalysisError, match="open-beam proton charge") as exc:
            a.Dataset.counts([1], [2], edges, proton_charges=(1., charge))
        assert exc.value.kind == "Input"
        assert f"{charge:g}" in str(exc.value).lower()
    sample, beam = np.array([115, 103, 106]), np.array([102, 104, 108])
    options = dict(c=1., family="none", t0_us=0., flight_path_m=10., fix_densities=True,
                   temperature_k=0., open_beam_background_shape=[1., 2., 4.],
                   open_beam_background_scale=2., sample_background_shape=[5., 1., 2.],
                   sample_background_scale=3.)
    args = ([100., 101., 102., 103.], [(_isotope(), 0.)])
    single = engine.fit(*cases.counts("fit", sample, beam, *args, **options))
    assert single.provenance.temperature_model == "free-gas effective temperature"
    assert single.provenance.endf_library is None
    options["endf_library"] = "jeff3.3"
    mapped = engine.map(*(detector := cases.counts("map", sample[:, None, None], beam[:, None, None], *args, **options)))
    assert mapped.provenance.endf_library == "JEFF-3.3"
    assert mapped.pixel(0, 0).provenance.endf_library == "JEFF-3.3"
    for fit in [single, mapped.pixel(0, 0, detector[0])]:
        np.testing.assert_allclose(fit.counts.expected_open, beam, rtol=1e-7)
        np.testing.assert_allclose(fit.counts.expected_sample, sample, rtol=1e-7)
        assert [e.value for e in fit.estimates if e.name in ("open background", "sample background")] == pytest.approx([2., 3.])
    reference = (args[0], [(_isotope(), .00015)])
    calibration = options | {"t0_us": (0., -.2, .2)}
    seen = []
    def cancel(done, total, statistic):
        seen.append((done, total, statistic))
        return True
    with pytest.raises(nereids.CountsDidNotConverge) as stopped:
        cases.reference(engine.calibrate(*cases.counts("calibrate", sample, beam, *reference, **calibration, max_iter=9, progress=cancel)))
    assert stopped.value.cancelled and seen == [(0, 9, stopped.value.statistic)]
    cal, statistics = cases.reference(engine.calibrate(*cases.counts("calibrate", sample, beam, *reference, **calibration, threads=4)))
    assert statistics.threads_used == 1
    with pytest.raises(nereids.AnalysisError, match="at least one worker thread"):
        cases.reference(engine.calibrate(*cases.counts("calibrate", sample, beam, *reference, **calibration, threads=0)))
    single = engine.fit(*cases.counts("fit", sample, beam, *reference, **(options | {"t0_us": cal.t0_us})))
    assert cal.flight_path_m == 10.
    assert statistics.statistic == pytest.approx(single.statistic)

    beam = np.full((1, 1, 3), 100)
    seen = []
    def stop(done, total, statistic):
        seen.append((done, total))
        return done == 1
    options = dict(c=1., family="none", temperature_k=293.6, t0_us=0., flight_path_m=10.)
    result = engine.map(*cases.counts("map", beam, beam, [100., 101.], [], progress=stop, **options))
    assert seen == [(0, 3), (1, 3)]
    assert not result.complete and result.converged.sum() == 1 and result.failed.sum() == 0
    assert not result.fitted[0, 1]
    seen.clear()
    def finish(done, total, statistic):
        seen.append((done, total))
        return done == total
    result = engine.map(*cases.counts("map", beam, beam, [100., 101.], [], progress=finish, **options))
    assert seen == [(0, 3), (1, 3), (2, 3), (3, 3)]
    assert result.complete and result.converged.sum() == 3

    def interrupt(*args):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        engine.map(*cases.counts("map", beam, beam, [100., 101.], [], progress=interrupt, **options))


def test_temperature_second_minimum():
    isotope = nereids.create_resonance_data(26, 56, 55., .5, [(20., .5, .02, .1)], formalism="slbw")
    items = [(isotope, .0002)]
    geometry = dict(t0_us=0., flight_path_m=10.)
    counts = engine.Dataset.counts([1794, 2950], [10000, 10000], [161.644, 162.044, 162.444],
                                   exposure_ratio=1., **geometry)
    ratios = engine.Dataset.transmission([.172, .171], [.01, .01], times_us=[161.514, 161.814], **geometry)
    for data in (counts, ratios):
        settings = engine.defaults.fit(data, items)
        settings.instrument = "None"
        settings.spectrum.temperature = engine.Param.free(1., 1., None)
        settings.spectrum.groups[0].density = engine.Param.fixed(.0002)
        if data is ratios:
            settings.spectrum.normalization[0] = engine.Param.fixed(1.)
        result = engine.fit(data, engine.Selection.pixel(0, 0), items, settings)
        assert result.statistic < .001
        assert cases.estimate(result, "temperature").value == pytest.approx(293.6, abs=.2)


def _retry_data(sample, beam, edges):
    geometry = dict(t0_us=0., flight_path_m=10.)
    ratio = sample / beam
    sigma = np.sqrt(ratio * (1 + ratio) / beam)
    return (engine.Dataset.counts(sample, beam, edges, exposure_ratio=1., **geometry),
            engine.Dataset.transmission(ratio, sigma, bin_edges_us=edges, **geometry))


def _temperature_retry_limits():
    isotope = nereids.create_resonance_data(26, 56, 55., .5, [(20., .5, .02, .1)], formalism="slbw")
    sample = np.array([6309, 1977, 1580, 5397, 8660, 9460])
    for data in _retry_data(sample, np.full(6, 10000), 160. + .8 * np.arange(7)):
        settings = engine.defaults.fit(data, [isotope])
        settings.instrument = "None"
        settings.spectrum.temperature = engine.Param.free(293.6, 1., None)
        args = data, engine.Selection.pixel(0, 0), [isotope], settings
        steps = []
        result = engine.fit(*args, progress=lambda i, *_: steps.append(i))
        assert result.statistic < .001
        assert cases.estimate(result, "temperature").value == pytest.approx(300., abs=.2)
        assert steps == sorted(steps) and steps[-1] == result.iterations

        used = next(a for a, b in zip(steps, steps[1:]) if a == b)
        with pytest.raises((nereids.CountsDidNotConverge, nereids.TransmissionDidNotConverge)) as stop:
            engine.fit(*args, progress=lambda i, *_: i > used)
        assert stop.value.cancelled and stop.value.iterations == used + 1
        settings.max_iterations = used + 1
        limited = engine.fit(*args)
        assert limited.iterations == used and cases.estimate(limited, "temperature").value == 1.


@pytest.mark.server(tier="slow", reason="Cold and hot thermometry fits across three exposure levels")
def test_temperature_retry_keeps_better_statistic():
    _width_error()
    _temperature_retry_limits()
    isotope = nereids.create_resonance_data(26, 56, 55., .5,
        [(20., .5, .02, .1), (35., .5, .04, .1), (60., .5, .08, .1)], formalism="slbw")
    edges = np.arange(88., 168.01, .8)
    geometry = dict(t0_us=0., flight_path_m=10., exposure_ratio=1.)
    items = [(isotope, .0003)]
    pixel = engine.Selection.pixel(0, 0)
    won = set()
    for temperature in (5., 20., 50., 100., 600., 1000., 2000.):
        for exposure in (50, 300, 10000):
            beam = np.full(100, exposure)
            template = engine.Dataset.counts(beam, beam, edges, **geometry)
            truth = engine.defaults.fit(template, items)
            truth.instrument = "None"
            truth.spectrum.temperature = engine.Param.fixed(temperature)
            expected = engine.predict_bins(template, items, truth, expected_open=beam, level=1)[1]
            counts, ratios = _retry_data(np.rint(expected).astype(int), beam, edges)
            for path, data in (("counts", counts), ("transmission", ratios)):
                settings = engine.defaults.fit(data, [isotope], path=path)
                settings.instrument = "None"
                settings.spectrum.temperature = engine.Param.free(293.6, 1., None)
                history = []
                result = engine.fit(data, pixel, [isotope], settings,
                                    progress=lambda i, _, cost: history.append((i, cost)))
                if result.grid.level == 0:
                    for (i, first), (j, _) in zip(history, history[1:]):
                        if i == j:
                            assert result.statistic <= first + 1e-8
                            if first - result.statistic > 1e-5:
                                won.add(path)
                            break
            if temperature == 2000. and exposure == 10000:
                settings = engine.defaults.fit(counts, items, path="counts")
                settings.instrument = "None"
                settings.spectrum.groups[0].density = engine.Param.fixed(.0003)
                settings.spectrum.normalization[0] = engine.Param.fixed(1.)
                settings.spectrum.temperature = engine.Param.free(3., 1., None)
                result = engine.fit(counts, pixel, items, settings)
                assert result.grid.level == 1 and result.statistic < .001
                assert cases.estimate(result, "temperature").value == pytest.approx(2000., abs=.2)
    assert won == {"counts", "transmission"}
    _moderator_temperature_retry(pixel, geometry)


def _moderator_temperature_retry(pixel, geometry):
    isotope = nereids.create_resonance_data(26, 56, 55., .5, [(20., .5, .02, .1)], formalism="slbw")
    edges = np.arange(140., 182., .8)
    beam = np.full(len(edges) - 1, 3_000_000)
    template = engine.Dataset.counts(beam, beam, edges, **geometry)
    fixed, free = engine.Param.fixed, engine.Param.free

    def settings(density, temperature, fraction):
        s = engine.defaults.fit(template, [(isotope, density)])
        s.instrument = dict(Moderator=dict(energy_bounds=[2., 300.], grid_shape=[8, 64],
            shape=[fixed(.48), fixed(.27), fixed(.2), fraction, fixed(0.), fixed(0.)]))
        s.spectrum.temperature = temperature
        s.uniform_flux = True
        return s

    def fit(data, start, uniform, progress=None):
        config = settings(start, free(293.6, 1., None), free(0., 0., .3))
        config.uniform_flux = uniform
        return engine.fit(data, pixel, [(isotope, start)], config, progress=progress)

    for temperature in (300., 8.):
        truth = settings(.0001, fixed(temperature), fixed(.13))
        truth.spectrum.groups[0].density = fixed(.0001)
        truth.spectrum.normalization[0] = fixed(1.)
        o, s = engine.predict_bins(template, [(isotope, .0001)], truth, expected_open=beam, level=3)
        expected = beam * (s / o)
        if temperature == 300.:
            sample, incident = np.rint(expected).astype(int), beam
        else:
            rng = np.random.default_rng(327903)
            sample, incident = rng.poisson(expected), rng.poisson(beam)
        data = engine.Dataset.counts(sample, incident, edges, **geometry)
        steps = []
        result = fit(data, .001, temperature == 8., lambda i, *_: steps.append(i))
        value = cases.estimate(result, "temperature").value
        if temperature == 300.:
            assert value == pytest.approx(300., abs=.01) and result.statistic < .001
        else:
            warm = fit(data, .0001, True)
            assert value == 1. and steps[-1] > result.iterations
            assert 0. < result.statistic - warm.statistic < 1.


@pytest.mark.server(tier="slow", reason="160 joint thermometry fits")
def test_joint_density_temperature_coverage():
    path = Path(__file__).resolve().parents[1] / "crates/nereids-counts/src/model_tests/thermal_counts.csv"
    means = np.loadtxt(path, delimiter=",")
    edges = np.linspace(98, 106, 33)
    isotope = _isotope()
    rng = np.random.default_rng(17531)
    covered = np.zeros(2, dtype=int)
    for _ in range(160):
        open_beam, sample = rng.poisson(means).T
        fit = engine.fit(*cases.counts("fit", sample, open_beam, edges, [(isotope, 0.00014)],
                                 c=1., family="none", temperature_k=350, fit_temperature=True, t0_us=0., flight_path_m=10))
        covered += [abs(fit.estimates[0].value - 0.00015) <= fit.estimates[0].standard_error,
                    abs(cases.estimate(fit, "temperature").value - 400) <= cases.estimate(fit, "temperature").standard_error]
    assert np.all((covered >= 88) & (covered <= 129)), covered


@pytest.fixture
def counts_cube():
    with np.load(os.environ["NEREIDS_COUNTS_CUBE"], allow_pickle=False) as cube:
        yield cube


@pytest.mark.server(tier="open", reason="measured counts cube requires the external NEREIDS_COUNTS_CUBE fixture")
def test_measured_counts_cube(counts_cube):
    cube = counts_cube
    isotope = nereids.load_endf_file(str(cube["endf_file"].item()))
    result = engine.map(*cases.counts("map", cube["sample_counts"], cube["open_beam_counts"],
                                    cube["tof_edges_us"], [(isotope, float(cube["density_start"]))],
                                    family="none", temperature_k=293.6, c=float(cube["exposure_ratio"]), t0_us=0., flight_path_m=float(cube["flight_path_m"])))
    assert result.converged.sum() > 0
    assert np.all(result.half_deviance[result.converged] >= 0)


def test_measured_histogram_requires_recorded_edges():
    filename = Path(__file__).parent / "data/venus/aggregated_hf_120min.npz"
    with np.load(filename) as archive:
        sample, beam = archive["sample_counts"], archive["open_beam_counts"]
        with pytest.raises(nereids.CountsFitError, match="edges"):
            engine.fit(*cases.counts("fit", sample, beam, archive["energies_ev"], []))
        if edges_file := os.getenv("NEREIDS_MEASURED_EDGES"):
            measured_edges = np.load(edges_file, allow_pickle=False)
            isotope = nereids.load_endf_file(str(Path(__file__).parent / "data/endf/Hf-177.endf"))
            result = engine.fit(*cases.counts("fit", sample[::-1], beam[::-1], measured_edges,
                                        [(isotope, 1e-5)], c=float(archive["pc_ratio"]), temperature_k=293.6,
                                        t0_us=0., flight_path_m=25, delta_t_us=0.5, delta_l_m=0.005))
            assert 1e-5 < result.estimates[0].value < 1e-4


def _coupled_errors():
    fe = nereids.create_resonance_data(26, 56, 55., .5, [(50., .5, .15, .8)], formalism="slbw")
    sample = np.repeat([790, 786, 780, 770, 760, 750, 725, 680, 655, 610, 520,
                        518, 620, 640, 655, 715, 740, 765, 770, 775, 785, 788], 6)
    items = [(fe, .00012)]
    d = engine.Dataset.counts(sample, np.full(132, 800), np.linspace(97, 108, 133),
                              exposure_ratio=1., flight_path_m=10., t0_us=0.)
    c = engine.defaults.fit(d, items)
    c.instrument = "None"
    c.uniform_flux = True
    c.spectrum.excluded = np.isin(np.arange(22), [0, 3, 12, 13]).repeat(6)
    c.spectrum.temperature = engine.Param.fixed(0.)
    r = engine.fit(d, engine.Selection.pixel(0, 0), items, c)
    # Finite differences of log(sample/open), dense Bartlett matrix in original bins.
    assert r.counts.sensitivity.pairs == [105, 102]
    for i, se, bins in [(0, 6.05363410e-6, 16.09497006), (2, .00807325706, 92.61988841)]:
        assert r.count_errors[i]["robust_se"] == pytest.approx(se, rel=2e-5)
        assert r.count_errors[i]["effective_bins"] == pytest.approx(bins, rel=2e-5)


def _width_error():
    fe = nereids.create_resonance_data(26, 56, 55., .5, [(50., .5, .15, .8)], formalism="slbw")
    items = [(fe, .00015)]
    edges = np.arange(99., 106.01, .1)
    beam = np.full(len(edges)-1, 1000000)
    fixed = engine.Param.fixed

    def setup(sample, width):
        d = engine.Dataset.counts(sample, beam, edges, exposure_ratio=1., flight_path_m=10., t0_us=0.)
        c = engine.defaults.fit(d, items)
        c.spectrum.groups[0].density = fixed(.00015)
        c.spectrum.temperature = fixed(0.)
        c.spectrum.normalization[0] = fixed(1.)
        c.instrument = dict(Moderator=dict(energy_bounds=[5., 300.], grid_shape=[2, 32],
                            shape=[fixed(.48), fixed(.27), fixed(.2), fixed(0.), width, fixed(0.)]))
        c.uniform_flux = True
        return d, items, c

    mean = engine.predict_bins(*setup(beam, fixed(.4)), expected_open=beam, level=2)[1]
    d, _, c = setup(np.random.default_rng(678).poisson(mean), engine.Param.free(.3, .01, 1.))
    report = engine.fit(d, engine.Selection.pixel(0, 0), items, c)
    est = report.count_errors[-1]
    assert (est["name"], est["unit"]) == ("burst width", "µs")
    assert est["value"] == report.estimates[-1].value
    assert est["poisson_se"] == report.estimates[-1].standard_error
    # Finite difference in width, while the solver fits squared width.
    assert est["robust_se"] == pytest.approx(.00066037315, rel=1e-4)
    assert est["effective_bins"] == pytest.approx(12.50077, rel=1e-4)


def test_grouped_fixed_density_has_held_covariance():
    _coupled_errors()
    group = nereids.IsotopeGroup.from_data("mixture", [(_isotope(), 0.25), (_isotope(), 0.75)])
    result = engine.fit(*cases.counts("fit", [100], [100], [100, 101], family="none", groups=[group],
                                initial_densities=[0.0], fix_densities=True,
                                c=1., temperature_k=0, t0_us=0., flight_path_m=10))
    different = nereids.create_resonance_data(26, 56, 55, 1e-5, [(51., .5, .15, .8)], formalism="slbw")
    with pytest.raises(nereids.AnalysisError, match="Z=26, A=56"):
        engine.fit(*cases.counts("fit", [100], [100], [100, 101], [(_isotope(), .1), (different, .1)],
                           c=1., family="none", flight_path_m=10., t0_us=0.))
    with pytest.raises(nereids.AnalysisError, match="mixture"):
        engine.map(*cases.counts("map", [[[100]]], [[[100]]], [100, 101], groups=[group, group],
                           c=1., family="none", flight_path_m=10., t0_us=0.))
    assert cases.densities(result) == [0.0]
    assert result.parameter_names[0] == "density group 1 (Z=26, A=56 + Z=26, A=56)"
    assert np.asarray(result.covariance).shape == (len(result.parameter_names), len(result.parameter_names))
    assert np.isnan(result.covariance[0]).all()
    assert result.statistic == pytest.approx(2 * result.counts.half_deviance)
    assert result.counts.expected_sample == pytest.approx([100])
    assert result.count_errors[0]["robust_se"] is None and result.count_errors[0]["reason"] == "Fixed parameter."
    args = cases.counts("fit", [72, 91, 87, 70], [100]*4, np.arange(100., 105.),
                        [(_isotope(), .00015)], family="none", c=1., t0_us=0., flight_path_m=10.,
                        temperature_k=0., fix_densities=True, normalization=[(1., .1, 2.), 0., 0.])
    single = engine.fit(*args)
    assert "smaller second error" in single.as_dict()["counts"]["sensitivity"]["note"]
    assert single.counts.sensitivity.pairs == [3, 2]
    assert single.count_errors[2]["poisson_se"] == single.estimates[2].standard_error
    assert single.count_errors[2]["robust_se"] is None
    assert single.count_errors[2]["effective_bins"] <= 4
    assert "Fewer than 10" in single.count_errors[2]["reason"]
    assert result.provenance.flux_weighting == "open"
    assert result.grid.uniform_fallback_bins == 0

    edges = np.array([97., 99., 102., 103., 107.])
    beam = np.array([10, 500, 6, 900])
    geometry = dict(isotopes=[(_isotope(), .00015)], temperature_k=0., t0_us=.4, flight_path_m=10., delta_t_us=.1)
    flux = list(zip((edges[1:] + edges[:-1]) / 2, beam / np.diff(edges)))
    expected = cases.bins(edges, incident_flux=flux, **geometry)
    fixed = dict(c=1., fix_densities=True, normalization=[1., 0., 0.], **geometry)
    for options in ({}, {"incident_flux": flux}):
        fit = engine.fit(*cases.counts("fit", [5, 200, 3, 800], beam, edges, **fixed, **options))
        np.testing.assert_allclose(fit.predicted, expected, rtol=1e-7)
        assert np.dot(fit.residuals.values, fit.residuals.values) == pytest.approx(fit.statistic)
    uniform = cases.bins(edges, **geometry)
    for background, dof in [(None, 1), ([1] * 4, 4)]:
        fit = engine.fit(*cases.counts("fit", [0, 0, 4, 0], [0] * 4, edges, sample_background_shape=background, **fixed))
        np.testing.assert_allclose(fit.predicted, uniform, rtol=1e-7)
        assert fit.grid.uniform_fallback_bins == 4 and fit.degrees_of_freedom == dof

    edges = np.arange(99., 108.)
    energy = lambda t: energy_at(t, 10.)
    group = nereids.IsotopeGroup.from_data("Fe", [(_isotope(), 1.)])
    settings = dict(c=1., family="none", groups=[group], initial_densities=[0.], fix_densities=True,
                    temperature_k=0., t0_us=0., flight_path_m=10.)
    sample = np.full(8, 80)
    sample[[0, 2, 7]] = 999
    fit = engine.fit(*cases.counts("fit", sample, np.full(8, 100), edges, **settings,
                             excluded=[False, False, True, False, False, False, False, False],
                             fit_energy_range=(energy(106.), energy(100.)),
                             normalization=[(1., .1, 2.), 0., 0.]))
    assert cases.estimate(fit, "normalization coefficient 1").value == pytest.approx(.8)
    assert fit.statistic == pytest.approx(0., abs=1e-10)
    for predicted in (fit.predicted, fit.counts.expected_sample, fit.counts.expected_open):
        np.testing.assert_array_equal(np.isnan(predicted), np.isin(np.arange(8), [0, 2, 7]))
    trend = np.arange(-7, 8, 2)
    beam = np.stack((100 + trend, 50 - trend), axis=-1)[:, None, :]
    mapped = engine.map(*(detector := cases.counts("map", beam, beam, edges, **settings)))
    np.testing.assert_array_equal(mapped.converged, [[True, True]])
    with pytest.raises(engine.AnalysisError, match="transmission cube") as error:
        engine.map(*detector, excluded=np.zeros(beam.shape, bool))
    assert error.value.kind == "Input"
    for pixel in range(2):
        fit = mapped.pixel(0, pixel, detector[0])
        assert cases.densities(fit) == [0.]
        assert fit.provenance.flux_weighting == "pooled_open"
        np.testing.assert_allclose(fit.counts.expected_open, beam[:, 0, pixel], rtol=1e-6)


def _check_count_correlations():
    axis = np.arange(100., 165.)
    roi = engine.Selection.region([(0, 1, 0, 6)])
    sign = np.tile([1, -1], 32)[:, None, None]
    cube = 100 + sign * np.array([2, 1, -3, -3, 1, 2])
    flat = 100 + sign * 10 + np.zeros_like(cube)

    def data(values, mask=None):
        return engine.Dataset.counts(values, flat, axis, exposure_ratio=1., pixel_mask=mask, detect_pixels=False)

    result = engine.count_correlations(data(cube), roi)
    # Five products sum to 7 and both endpoint sums of squares total 48.
    assert [r.correlation for r in result.sample.horizontal] == pytest.approx([7/24, -7/24, 7/24])
    assert [r.pairs for r in result.sample.horizontal] == [320, 630, 620]
    assert [r.correlation for r in result.sample.same_pixel] == pytest.approx([-1., 1.])
    assert result.open_beam.horizontal[0].correlation is None
    assert result.sample.vertical[0].pairs == 0
    assert result.sample.horizontal[0].expected == pytest.approx(-1/5)
    assert result.sample.same_pixel[0].expected == pytest.approx(-1/63)
    for size in (2, 3):
        narrow = engine.count_correlations(data(cube), roi, np.arange(64) >= size).sample
        assert bool(narrow.unavailable) == (size == 2)
    pair = engine.Selection.region([(0, 1, 0, 2)])
    assert engine.count_correlations(data(cube), pair).sample.unavailable
    cube[1] = 0
    assert engine.count_correlations(data(cube), roi).sample.same_pixel[0].pairs == 61 * 6
    cube[1] = cube[3]
    cube, flat = (np.tile(x, (2, 1, 1)) for x in (cube, flat))
    axis = np.arange(100., 229.)
    skip = np.isin(np.arange(128), [2, 3])
    masked = data(cube, [[False, False, True, False, False, False]])
    arm = engine.count_correlations(masked, roi, skip).sample
    assert arm.horizontal[0].pairs == 126 * 3
    assert arm.same_pixel[0].pairs == 124 * 5
    assert arm.same_pixel[1].pairs == 122 * 5
    gain = np.array([1, 4, 25, 1, 4, 25])
    peak = 10 + 150*np.exp(-((np.arange(128)-40)/9)**2)
    noisy = np.random.default_rng(82).poisson(peak[:, None, None]*gain)
    control = engine.count_correlations(data(noisy), roi).sample
    for point in (control.horizontal[0], control.same_pixel[0]):
        assert abs(point.correlation - point.expected) < .12
    assert engine.count_correlations(data(noisy[::2].repeat(2, axis=0)), roi).sample.same_pixel[0].correlation > .3
    cube[2] = -1
    with pytest.raises(engine.AnalysisError) as bad:
        engine.count_correlations(data(cube), roi)
    assert "integer counts" in bad.value.detail
    assert engine.count_correlations(data(cube), roi, skip).sample.horizontal[0].pairs == 126 * 5


def test_counts_bindings_receive_numpy(monkeypatch, tmp_path):
    _check_count_correlations()
    from nereids import analysis
    calls = []
    create = analysis._native._Dataset

    def capture(axis, geometry, sample, beam, *options):
        assert isinstance(sample, np.ndarray) and isinstance(beam, np.ndarray)
        assert sample.dtype == beam.dtype == np.uint64
        calls.append(sample.copy())
        return create(axis, geometry, sample, beam, *options)

    monkeypatch.setattr(analysis._native, "_Dataset", capture)
    y = np.arange(1, 7, dtype=np.uint64)[::2]
    options = dict(c=1., family="none", temperature_k=293.6, t0_us=0., flight_path_m=10.)
    edges = range(100, 104)
    engine.fit(*cases.counts("fit", y, y, edges, [], **options))
    with pytest.raises(nereids.AnalysisError, match="Free at least one"):
        cases.reference(engine.calibrate(*cases.counts("calibrate", y, y, edges, [], **(options | {"t0_us": (0.,)*3}))))
    engine.map(*cases.counts("map", y[:, None, None], y[:, None, None], edges, [], **options))
    monkeypatch.undo()
    with pytest.raises(nereids.AnalysisError, match="double precision"):
        engine.fit(*cases.counts("fit", [2**53 + 1], [100], [100., 101.], [], **options))
    for dtype in (">u8", ">f8", "f2", "f4", "f8"):
        source = y.astype(dtype)[::-1]
        data = analysis.Dataset.counts(source, source, edges, exposure_ratio=1., t0_us=0., flight_path_m=10.)
        assert np.shares_memory(data.values, source)
        np.testing.assert_array_equal(analysis.spectrum(data, analysis.Selection.pixel(0, 0)).counts[0], source)
    assert len(calls) == 3
    for cube in calls:
        np.testing.assert_array_equal(cube[:, 0, 0], y)

    root = Path(__file__).resolve().parents[1]
    assert analysis.defaults.markdown() == (root / "docs/guide/src/defaults.md").read_text()
    fixture = tmp_path / "single-pixel.h5"
    fixture.write_bytes((root / "apps/gui/tests/data/single-pixel.h5").read_bytes())
    project = analysis._native._project_inputs(str(fixture))
    assert project["endf_library"] == "ENDF/B-VIII.1"
    dataset = analysis.Dataset.counts(project["sample"], project["open"], project["edges"],
                                      t0_us=project["time"], flight_path_m=project["path"],
                                      endf_library=project["endf_library"],
                                      exposure_ratio=1., proton_charges=project["charges"])
    pixel = analysis.Selection.pixel(0, 0)
    reports = os.getenv("NEREIDS_GUI_REPORTS")
    gui = json.loads(Path(reports).read_text()) if reports else None
    for i, path in enumerate(("transmission", "counts")):
        settings = analysis.FitSettings.from_dict(project[path])
        settings.instrument = "None"
        data = dataset
        if path == "transmission":
            y, sigma = nereids.normalize(project["sample"], project["open"], 1., 1.)
            data = analysis.Dataset.transmission(y, sigma, bin_edges_us=project["edges"],
                                                t0_us=project["time"], flight_path_m=project["path"],
                                                endf_library=project["endf_library"])
        result = analysis.fit(data, pixel, project["isotopes"], settings)
        assert result.provenance.endf_library == project["endf_library"]
        embedded = result.provenance.evaluations[0].evaluation
        assert embedded.embedded and embedded.source == "Unknown" and embedded.library is None
        if gui is not None:
            np.testing.assert_equal(result.as_dict(), analysis.FitReport(**gui[i]).as_dict())
