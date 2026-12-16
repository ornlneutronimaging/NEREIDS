import json
import os
import pickle
from pathlib import Path

import numpy as np
import pytest

import nereids
from scripts.reference_flight import energy_at


def _isotope():
    return nereids.create_resonance_data(26, 56, 55, 1e-5, [(50.0, 0.5, 0.15, 0.8)], formalism="slbw")


def _calibration_transfer():
    material = _isotope()
    t = np.linspace(99., 104., 41)
    density = .00015

    def cross_section(origin, path):
        e = energy_at(t - origin, path)
        k2 = 2 * 939565420.52 * (55 / 56)**2 * e / 197326980.4**2
        n = .15 * np.sqrt(e / 50.)
        return np.pi * n * (n + .8) / (100 * k2 * ((e - 50.)**2 + ((n + .8) / 2)**2))

    xs = cross_section(0., 10.)
    y = np.exp(-density*xs)
    cal = dict(t0_us=0., flight_path_m=10., gaussian=[0.]*3, values=[0., 10.],
               active_bounds=[None, None], covariance_roles=["TimeZero", "FlightPath"],
               covariance=[[.0004, -.00001], [-.00001, .000001]])
    def fit(**kwargs):
        return nereids.fit_transmission(t, y, np.full_like(y, .001), [(material, density)],
                                       temperature_k=0., normalization=[1., 0., 0.], **kwargs)

    r = fit(calibration=cal)
    plain = fit(family="none", t0_us=0., flight_path_m=10.)
    assert not plain._report.result_notes.cautions
    assert "no calibration supplied" in plain._report.result_notes.details[0]
    inventory = r.provenance.first_collision
    assert len(inventory.bins) == len(t)
    widths = .15 * np.sqrt(energy_at(t, 10.) / 50.)
    share = widths / (widths + .8)
    np.testing.assert_allclose(inventory.elastic_share, share, rtol=1e-5)
    np.testing.assert_allclose(inventory.direct, y, rtol=1e-6)
    incident = (1. - y) * share
    assert inventory.max_elastic_share.value == pytest.approx(max(share), rel=1e-5)
    assert inventory.max_incident_fraction.value == pytest.approx(max(incident), rel=1e-5)
    text = " ".join(r.result_notes["details"])
    assert f"{100*max(incident):.4g}% of incident neutrons" in text
    assert "No correction applied" in text
    assert inventory.max_relative_to_direct.value == pytest.approx(max(incident / y), rel=1e-5)
    assert inventory.max_relative_to_direct.bin == np.argmax(incident / y)
    assert r.uncertainties == plain.uncertainties and r.densities == plain.densities
    assert "not included" in plain.provenance.calibration_transfer.status
    absent, = r.provenance.calibration_transfer.reference_terms
    assert "no stored reference sensitivities" in absent.status
    term, = r.provenance.calibration_transfer.errors
    transfer = r.provenance.calibration_transfer
    directions = np.asarray(transfer.directions)
    np.testing.assert_allclose(directions.T @ directions, cal["covariance"], rtol=1e-12)
    def shift(dt, dl):
        line = cross_section(dt, 10. + dl)
        n = density
        for _ in range(8):
            model = np.exp(-n * line)
            n += ((model-y) @ (line*model)) / np.sum((line*model)**2)
        return n-density
    shifts = np.array([[shift(*-d), shift(*d)] for d in directions])
    np.testing.assert_allclose(term.shifts, shifts, atol=1e-4*r.uncertainties[0])
    assert term.standard_error == pytest.approx(np.linalg.norm(shifts)/np.sqrt(2), rel=2e-5)
    assert term.mean_shift == pytest.approx(shifts.sum()/2, abs=1e-4*r.uncertainties[0])
    np.testing.assert_allclose(transfer.covariance, [[np.sum(np.diff(shifts, axis=1)**2)/4]], rtol=1e-4)
    beam = np.full(t.size, 1_000_000)
    counts = nereids.fit_counts(np.rint(beam * y).astype(int), beam, np.linspace(98.9375, 104.0625, 42),
        [(material, density)], c=1., temperature_k=0., calibration=cal, normalization=[1., 0., 0.])
    assert len(counts.provenance.first_collision.bins) == len(t)
    paired, = counts.provenance.calibration_transfer.errors
    assert paired.standard_error > 0.
    for result, error in [(r, term), (counts, paired)]:
        summary = result.error_summary
        notes = result.result_notes
        assert "Reference range unknown" in notes["cautions"][0]
        line = notes["details"][0]
        assert "Calibration error for density" in line and "root mean square" in line
        tiny = error.standard_error < .01 * summary["estimates"][0]["nominal_se"]
        assert ("below 1 % of the statistical error" if tiny else "atoms/barn") in line
        assert any("Estimated mean shift" in s for s in result.result_notes["details"])
        assert summary["estimates"][0]["calibration_se"] == error.standard_error
        assert summary["calibration_status"] == result.provenance.calibration_transfer.status
        assert any("independent reference counts" in note for note in summary["cautions"])
    assert counts.error_summary["sensitivity"]["lag_two_us"] == pytest.approx([.25, .25])
    assert counts.error_summary["estimates"][0]["robust_method"] == "Robust SE (sensitivity)"
    for change in [dict(active_bounds=["Lower", None]), dict(covariance=[[1., 1.], [1., 1.]])]:
        refused = fit(calibration=cal | change).provenance.calibration_transfer
        assert not refused.errors and "unreliable" in refused.status

    sigma = np.full_like(y, .001)
    def calibrate(known, **options):
        return nereids.calibrate_transmission(t, y, sigma, [(material, known)], family="none",
            temperature_k=0., normalization=[1., 0., 0.], t0_us=(0., -.3, .3), flight_path_m=10., **options)[0]
    with pytest.raises(ValueError, match="standard uncertainty"):
        calibrate(density, reference_density_uncertainties=[-1.])
    skipped = calibrate(density).as_dict()["reference_support"]["terms"]
    assert all(x["status"] == "not computed" for x in skipped)
    c = calibrate(density, reference_sensitivities=True)
    saved = c.as_dict()
    sensitivity, zero = saved["reference_support"]["terms"]
    assert not sensitivity["status"] and "unreliable" in zero["status"]
    narrow = c.as_dict()
    narrow["reference_support"]["window"]["intervals_ev"] = [[1., 2.], [3., 4.]]
    warning = fit(calibration=narrow)._report.result_notes.cautions[0]
    assert "Sample " in warning and "Reference 1–2, 3–4 eV" in warning and "extends beyond" in warning
    signed = []
    for sign in [-1, 1]:
        trial = calibrate(density * (1. + .01*sign))
        signed.append(trial.t0_us - c.t0_us)
    np.testing.assert_allclose([sensitivity["minus"][0], sensitivity["plus"][0]], signed)
    term, boundary = fit(calibration=saved).provenance.calibration_transfer.reference_terms
    assert "not supplied" in term.status and term.standard_error is None
    direct = np.array([shift(x, 0.) for x in signed])
    np.testing.assert_allclose([term.minus, term.plus], direct, atol=1e-4*r.uncertainties[0])
    assert term.shift == pytest.approx((term.plus-term.minus)/2)
    assert (term.refit_minus, term.refit_plus) == (term.minus, term.plus)
    wide = calibrate(density, reference_density_uncertainties=[.02*density])
    effect, _ = fit(calibration=wide).provenance.calibration_transfer.reference_terms
    raw = [shift(calibrate(density * f).t0_us - c.t0_us, 0.) for f in (.98, 1.02)]
    np.testing.assert_allclose([effect.refit_minus, effect.refit_plus], raw, atol=1e-4*r.uncertainties[0])
    assert effect.refit_minus == 2*effect.minus != effect.minus
    assert effect.refit_plus == 2*effect.plus != effect.plus
    blocked = fit(calibration=saved | dict(active_bounds=["Lower"])).provenance.calibration_transfer
    assert not blocked.errors
    assert blocked.reference_terms[0].shift == pytest.approx(term.shift)
    assert "unreliable" in boundary.status
    given = calibrate(density, reference_density_uncertainties=[.005*density])
    with_errors = fit(calibration=given)
    measured, _ = with_errors.provenance.calibration_transfer.reference_terms
    line = next(s for s in with_errors.result_notes["details"] if "1% of reference density" in s)
    assert "shift in density" in line and "Error from this source" in line
    assert sum("Enter the reference uncertainty" in s for s in fit(calibration=c).result_notes["details"]) == 1
    assert measured.standard_error == pytest.approx(.5*abs(term.shift), rel=1e-6)
    sensitivity["uncertainty"] = sensitivity["step"]
    sensitivity["minus"], sensitivity["plus"] = [[-.02], [.02]]
    limited, _ = fit(calibration=saved, density_bounds=[(density-1e-10, density+1e-10)]).provenance.calibration_transfer.reference_terms
    assert "sample bound" in limited.status and limited.standard_error is None
    sensitivity["plus"] = [signed[1]]
    sensitivity["uncertainty"] = None
    sensitivity["minus"] = sensitivity["plus"]
    asym, _ = fit(calibration=saved).provenance.calibration_transfer.reference_terms
    assert "not supplied" in asym.status and asym.standard_error is None
    sensitivity["minus"] = sensitivity["plus"] = [.01]
    asym, _ = fit(calibration=saved).provenance.calibration_transfer.reference_terms
    assert "unreliable" in asym.status and asym.standard_error is None


def test_measured_edges_and_reference_only_geometry(tmp_path):
    _calibration_transfer()
    counts = np.array([10, 20, 30, 40])
    for edges in (None, [101, 102, 103, 104]):
        with pytest.raises(nereids.CountsFitError, match="edges"):
            nereids.fit_counts(counts, counts, edges, [])
    with pytest.raises(nereids.CountsFitError, match="edges"):
        nereids.fit_counts(counts, counts, energies=np.arange(4), isotopes=[])
    with pytest.raises(nereids.CountsFitError, match="calibrate_counts"):
        nereids.fit_counts(counts, counts, np.arange(100, 105), [], fit_energy_scale=True)

    calibration = nereids.Calibration.from_dict(dict(t0_us=0., flight_path_m=10., gaussian=[0., 0., 0.], covariance_roles=[], values=[], active_bounds=[], covariance=[]))
    spectrum = np.array([100])
    cube = spectrum[:, None, None]
    for path, args, data, functions in [
        ("counts", (spectrum, spectrum, [100., 101.], []),
         nereids.analysis.Dataset.counts(spectrum, spectrum, [100., 101.], exposure_ratio=1.),
         (nereids.fit_counts, nereids.calibrate_counts)),
        ("transmission", ([100.], [1.], [.01], []),
         nereids.analysis.Dataset.transmission([1.], [.01], times_us=[100.]),
         (nereids.fit_transmission, nereids.calibrate_transmission)),
    ]:
        for family, units, empty, n in [
            ("gaussian", r"delta_t_us .*µs.*delta_l_m .*m.*delta_e_us .*µs", [], 3),
            ("moderator", r"alpha_sqrt .*eV⁻½.*alpha_constant .*µs⁻¹.*beta .*µs⁻¹.*storage_fraction .*dimensionless.*burst_sigma_us .*µs.*channel_fwhm_us .*µs", {}, 6),
        ]:
            for function in functions:
                with pytest.raises(nereids.AnalysisError, match=units):
                    function(*args, family=family, t0_us=0., flight_path_m=10., c=1. if path == "counts" else None)
            settings = nereids.analysis.FitSettings(path)
            zeros = [nereids.analysis.Param.fixed(0.)] * n
            for params in [empty, zeros if n == 3 else dict(shape=zeros, energy_bounds=[1., 10.], grid_shape=[2, 32])]:
                settings.instrument = {family.title(): params}
                with pytest.raises(nereids.AnalysisError, match=units):
                    nereids.analysis.fit(data, nereids.analysis.Selection.pixel(0, 0), [], settings)
    for fit, args in [(nereids.fit_counts, (spectrum, spectrum, [100., 101.], [])),
                      (nereids.map_counts, (cube, cube, [100., 101.], [])),
                      (nereids.fit_transmission, ([100.], [1.], [.01], [])),
                      (nereids.map_transmission, ([100.], cube, cube, []))]:
        for conflict in ({"t0_us": 0.}, {"flight_path_m": 10.}, {"delta_t_us": 0.},
                         {"delta_e_us": 0.}, {"delta_l_m": 0.}, {"resolution": object()}):
            with pytest.raises(ValueError, match="specify a calibration or instrument parameters"):
                fit(*args, calibration=calibration, **conflict)
    for fit, args in [(nereids.calibrate_counts, (spectrum, spectrum, [100., 101.], [])),
                      (nereids.calibrate_transmission, ([100.], [1.], [.01], []))]:
        with pytest.raises(ValueError, match="known free-gas effective temperature"):
            fit(*args, t0_us=0., flight_path_m=10., fit_temperature=True)

    gaussian = _counts_calibration(flight_path_m=10., delta_t_us=.6, delta_l_m=.01, delta_e_us=.7)
    assert gaussian["gaussian"] == pytest.approx([.6, .01, .7])
    path_only = _counts_calibration(flight_path_m=10., delta_t_us=0., delta_l_m=.01)
    assert path_only["gaussian"] == [0., .01, 0.]
    assert path_only["covariance_roles"] == ["TimeZero"]
    with pytest.raises(nereids.AnalysisError, match="starting Gaussian"):
        _counts_calibration(flight_path_m=10., delta_t_us=(0., 0., 1.), delta_l_m=.01)
    import h5py
    project_path = Path(__file__).resolve().parents[1] / "crates/nereids-io/tests/data/project-v21.h5"
    with h5py.File(project_path) as project:
        assert set(gaussian) == set(project["results/calibration_report/calibration"]) | {"reference_support"}
    from nereids import analysis
    future = tmp_path / "future.h5"
    future.write_bytes(project_path.read_bytes())
    with h5py.File(future, "r+") as project:
        project["meta"].attrs.modify("version", "2.10")
        del project["config"]
    with pytest.raises(nereids.AnalysisError, match="newer NEREIDS.*2.10.*2.2.*Open it"):
        analysis._native._project_inputs(str(future))
    table = tmp_path / "delay.txt"
    table.write_text("triangular\n-----\n50.0 0\n-1 0\n0 1\n1 0\n\n100.0 0\n-1 0\n0 1\n1 0\n")
    resolution = nereids.load_resolution(str(table), 10.)
    with pytest.raises(nereids.AnalysisError, match="Use nearest kernel outside the table.*extend_response_nearest"):
        nereids.predict_counts([105., 106.], [100], [(_isotope(), .00015)], c=1.,
                               temperature_k=0., t0_us=0., resolution=resolution)
    resolution = nereids.load_resolution(str(table), 10., extend_response_nearest=True)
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
    reference = nereids.fit_transmission(times, np.ones_like(times), sigma, fix_densities=True,
                                         shape=(1., 0.), **pulse)
    assert [span["table"] for span in reference.extensions] == ["tabulated response"] * 2
    assert reference.extensions[0]["end"] == 50. and reference.extensions[1]["start"] == 100.
    table_fit, stats = nereids.calibrate_transmission(times, reference.predicted, sigma, **pulse)
    assert stats["provenance"]["extensions"][0]["unit"] == "eV"
    explicit, _ = nereids.calibrate_transmission(times, reference.predicted, sigma, shape=(1., 0.), **pulse)
    assert table_fit.covariance_roles == ["time origin", "flight path", "width scale", "width exponent"]
    assert table_fit.as_dict() == explicit.as_dict()
    with pytest.raises(nereids.AnalysisError, match="starting Gaussian"):
        _counts_calibration(flight_path_m=10., family="gaussian")
    with pytest.raises(nereids.AnalysisError, match="Free at least one"):
        _counts_calibration(flight_path_m=10., t0_us=(0.,)*3)


def _counts_calibration(t0_us=(0., -.2, .2), **instrument):
    calibration, _ = nereids.calibrate_counts(
        [100, 100], [100, 100], [99., 100., 101.], [(_isotope(), .00015)], temperature_k=0., t0_us=t0_us,
        c=1., **instrument)
    return calibration.as_dict()


def test_moderator_roles():
    moderator = nereids.IkedaCarpenter(
        10., 1., 200., nereids.EnergyLaw.const(1.), .25, nereids.EnergyLaw.const(.25), 2, 400)
    with pytest.raises(ValueError, match="Use nearest pulse outside the grid.*extend_response_nearest"):
        moderator.kernel_at(201.)
    nearest = nereids.IkedaCarpenter(
        10., 1., 200., nereids.EnergyLaw.const(1.), .25, nereids.EnergyLaw.const(.25),
        2, 400, extend_response_nearest=True)
    with pytest.warns(UserWarning, match="200 to 201 eV"):
        assert nearest.kernel_at(201.) == nearest.kernel_at(200.)
    exact = nereids.IkedaCarpenter(
        10., 3., 30., nereids.EnergyLaw.const(1.), .25, nereids.EnergyLaw.const(.25), 2, 400)
    table = exact.as_tabulated()
    assert tuple(table.energy_range) == (3., 30.)
    nereids.apply_resolution(np.linspace(3., 30., 100), np.ones(100), table, ends="supported")
    short = dict(family="moderator", flight_path_m=10., grid=(5., 45., 8, 150),
                 shape=[.48, .27, .2, 0., 0., 0.], temperature_k=0., t0_us=0.)
    for path in ("counts", "transmission"):
        def predict(**choice):
            edges = [102., 103., 104.]
            isotopes = [(_isotope(), .00015)]
            if path == "counts":
                return nereids.predict_counts(edges, [100, 100], isotopes, c=1., **short, **choice)
            return nereids.predict_binned_transmission(edges, isotopes, **short, **choice)
        with pytest.raises(nereids.AnalysisError, match="Use nearest pulse outside the grid.*extend_response_nearest"):
            predict()
        spans = predict(extend_response_nearest=True).provenance["extensions"]
        span, = [x for x in spans if x["unit"] == "eV"]
        assert (span["table"], span["unit"], span["start"]) == ("moderator grid", "eV", 45.)
        assert span["end"] > 50.
    held = _counts_calibration(resolution=moderator, family="fixed", extend_response_nearest=True)
    assert held["covariance_roles"] == ["TimeZero"] and held["moderator"][1] == .25
    fitted = _counts_calibration(
        flight_path_m=10., family="moderator", extend_response_nearest=True, grid=(1., 200., 2, 400), normalization=(1.,0.,0.),
        shape=[(.2, .1, .3), 1., .25, .25, 0., 0.])
    assert fitted["covariance_roles"] == ["TimeZero", "AlphaSqrt"]


def _temperature_replacement(start):
    edges = np.linspace(99.05, 105.45, 33)
    time = (edges[1:] + edges[:-1]) / 2
    rng = np.random.default_rng(28)
    sample = rng.poisson(180 * np.exp(-3.4 / (1 + ((time - 102.25) / .34)**2)))
    beam = rng.poisson(30, size=time.size)
    material = nereids.create_resonance_data(26, 56, 55., 1e-5, [(50., .5, .15, .45)], formalism="slbw")
    progress = []
    mapped = nereids.map_counts(
        sample[:, None, None], beam[:, None, None], edges, c=6., uniform_flux=True,
        keep_map_spectra=True, isotopes=[(material, .001)], density_bounds=[(0, None)],
        temperature_k=start, fit_temperature=True, normalization=[(1., .5, 1.5), 0., 0.],
        reference_energy_ev=50., background=[(.01, 0., None), 0., 0., 0., 0.], detect_pixels=False,
        t0_us=0., flight_path_m=10., family="none", threads=1, max_iter=200,
        progress=lambda done, total: progress.append((done, total)) or False,
    )
    assert progress == [(0, 1), (0, 1), (1, 1)]
    pixel = mapped._report.pixel(0, 0)
    retry = pixel.pixel_checks.as_dict()["temperature"]["Attempted"]
    assert retry["effective_k"] == 4 * start
    first, second = retry["compared_losses"]
    if start == 300.:
        assert abs(first - second) <= 1e-5
        assert not retry["replaced"] and pixel.statistic == first
    else:
        assert first > second + 1e-5
        assert retry["replaced"] and pixel.statistic == second


def test_fixed_transmission_normalization_and_pixel_errors(monkeypatch):
    _temperature_replacement(300.)
    _temperature_replacement(600.)
    edges = [100.0, 101.0]
    kwargs = dict(family="none", t0_us=0., flight_path_m=10, c=2, baseline=True, fit_b1=False, fit_b2=False, b0_bounds=(0.01, 2.0))
    for vary in (False, True):
        with pytest.raises(nereids.AnalysisError, match="temperature"):
            nereids.fit_counts([80], [100], edges, [], fit_temperature=vary, **kwargs)
    kwargs["temperature_k"] = 293.6
    fit = nereids.fit_counts([80], [100], edges, [], **kwargs)
    assert fit.normalization[0] == pytest.approx(0.4)
    assert any("two included" in (row["robust_reason"] or "") for row in fit.error_summary["estimates"])
    for box, hits in [(None, ["normalization coefficient 1"]), ((.5, 1.5), [])]:
        args = dict(kwargs, b0_bounds=box)
        result = nereids.fit_counts([80], [100], edges, [], **args)
        assert result.normalization[0] == .5
        assert result.errors_conditional and result.default_bound_parameters == hits
        mapped = nereids.map_counts(np.array([[[80, 200]]]), np.array([[[100, 100]]]), edges, [], **args)
        assert mapped.default_bound_parameters == mapped.fits[0, 0].default_bound_parameters == hits
        assert mapped.fits[0, 1].default_bound_parameters == []
    from _stored_counts import check_scores
    check_scores(fit)
    assert fit.termination == "stationary"
    from _score_support import check_score_support
    check_score_support(kwargs)

    sample = np.array([500_000_000, 1_500_000_016])
    beam = np.full(2, 1_000_000_000)
    args = ([100., 101., 102.], [])
    geometry = dict(t0_us=0., flight_path_m=10., c=1., family="none", temperature_k=293.6)
    stopped_fit = nereids.fit_counts(sample, beam, *args, **geometry)
    assert (stopped_fit.termination, stopped_fit.iterations, stopped_fit.normalization[0]) == ("roundoff", 0, 1.)
    mapped = nereids.map_counts(sample[:, None, None], beam[:, None, None], *args, **geometry)
    paired = stopped_fit.error_summary
    assert paired["sensitivity"]["provisional"]
    assert any("Provisional" in note for note in paired["cautions"])
    assert any(row["score_imbalance"] is not None for row in paired["estimates"])
    assert mapped.fits[0, 0].termination == "roundoff"
    assert (mapped.n_converged, mapped.n_failed, mapped.n_total) == (0, 0, 1)
    assert mapped.errors[0, 0] is None and not mapped.converged_map[0, 0]
    assert fit.half_deviance == pytest.approx(0.0, abs=1e-11)
    assert fit.degrees_of_freedom == 0
    with pytest.raises(nereids.AnalysisError, match="instrument response"):
        nereids.predict_counts(edges, [100.], [], t0_us=0., flight_path_m=10., c=2, temperature_k=293.6)
    expected = nereids.predict_counts(edges, [100.], [], family="none", t0_us=0., flight_path_m=10.,
                                      c=2, temperature_k=293.6, normalization=(.4,0.,0.))
    assert expected.provenance["settings"]["instrument"] == "None"
    with pytest.warns(UserWarning, match="Bound-atom and coherent"):
        low = nereids.predict_counts([320., 324.], [100.], [], **geometry)
    assert 4.9 < low.provenance["scattering_limit"]["minimum_ev"] < 5.
    edge = nereids.predict_counts([320., nereids.energy_to_tof(5., 10.)], [100.], [], **geometry)
    assert edge.provenance.get("scattering_limit") is None
    saved = pickle.loads(pickle.dumps(expected))
    assert saved.provenance == expected.provenance
    np.testing.assert_array_equal(saved, expected)
    changed = nereids.predict_counts(edges, [100.], [], family="none", t0_us=0., flight_path_m=10.,
                                     c=3, temperature_k=293.6, normalization=(.4,0.,0.))
    assert changed.provenance != expected.provenance
    assert getattr(expected - changed, "provenance", None) is None
    np.testing.assert_allclose(expected, [[100.], [80.]])
    with pytest.raises(nereids.AnalysisError):
        nereids.calibrate_counts([80], [100], edges, [], **kwargs)
    options = dict(kwargs, b0_bounds=(.01, 2.))
    with pytest.raises(nereids.CountsDidNotConverge) as initial:
        nereids.fit_counts([80], [100], edges, [], **options, b0_init=1.17, progress=lambda *_: True)
    start = dict(zip(initial.value.parameter_names, initial.value.parameters))
    assert start["normalization coefficient 1"] == 1.17
    for cancelled, limit in ((False, 1), (True, 10)):
        history = []
        def report(iteration, total, statistic):
            history.append((iteration, total, statistic))
            return cancelled and iteration == 1
        with pytest.raises(nereids.CountsDidNotConverge) as stopped:
            nereids.fit_counts([80], [100], edges, [], **options, progress=report, max_iter=limit)
        err = stopped.value
        assert history[0][:2] == (0, limit) and history[-1][1] == limit
        assert history[0][2] > history[-1][2]
        assert err.iterations == history[-1][0] == 1
        assert not err.no_progress and err.insensitive == []
        assert err.statistic == history[-1][2] and err.cancelled == cancelled
        assert err.moving and len(err.parameters) == len(err.parameter_names) == len(err.active_bounds)
    with pytest.raises(nereids.CountsFitError) as invalid:
        nereids.fit_counts([80], [100], edges, [], t0_us=0., flight_path_m=10.,
                          c=1., family="none", temperature_k=293.6, normalization=[-1., 0., 0.])
    assert (invalid.value.arm, invalid.value.time_us, invalid.value.value) == ("sample", 100.5, -1.)
    limited = nereids.map_counts([[[80]]], [[[100]]], edges, [], max_iter=0, **kwargs)
    with pytest.raises(nereids.CountsDidNotConverge) as stopped:
        limited._report.pixel(0, 0)
    error = stopped.value
    assert limited.errors[0, 0] == error.summary
    assert isinstance(error, nereids.CountsDidNotConverge)
    assert isinstance(error, nereids.FitDidNotConverge)
    assert error.iterations == 0 and error.summary and error.detail
    assert len(error.active_bounds) == len(error.parameters) == len(error.parameter_names)
    result = nereids.map_counts([[[80, 0]]], [[[100, 0]]], edges, [], **kwargs)
    assert result.statistic_map[0, 0] == pytest.approx(fit.statistic)
    assert result.n_converged == 1
    assert result.n_failed == 0
    assert result.detected_count == 1 and result.exposure_source == "explicit"
    assert "shape=(1, 2)" in repr(result) and result == result
    assert not {"fits", "errors"}.intersection(vars(result))
    assert np.isnan(result.degrees_of_freedom_map[0, 1])
    assert np.isnan(result.refinement_level_map[0, 1])
    failed = nereids.map_counts([[[80, 0]]], [[[100, 0]]], edges, [], detect_pixels=False, **kwargs)
    assert failed.n_failed == 1 and failed.detected_count == 0
    assert isinstance(failed.errors[0, 1], str)
    assert str(failed.errors[0, 1]) == "There are no counts in the selected bins. Widen the fit range."
    with pytest.raises(nereids.CountsFitError) as exc:
        failed._report.pixel(0, 1)
    assert exc.value.kind == "Input" and str(exc.value) == failed.errors[0, 1]
    assert "no included counts" in exc.value.detail
    assert result.errors[0, 1] is None and result.fits[0, 1] is None
    assert result._report.status_counts.masked == 1
    assert result.threads_used == 1
    with monkeypatch.context() as env:
        env.setenv("RAYON_NUM_THREADS", "1")
        pixels = ([[[80, 81, 82]]], [[[100, 100, 100]]], edges, [])
        serial = nereids.map_counts(*pixels, **kwargs)
        assert serial.threads_used == 1
        parallel = nereids.map_counts(*pixels, threads=3, **kwargs)
        env.setenv("RAYON_NUM_THREADS", "3")
        automatic = nereids.map_counts(*pixels, **kwargs)
        assert automatic.threads_used == parallel.threads_used
        assert automatic._report.provenance.settings.threads is None
        assert serial.statistic_map.tobytes() == parallel.statistic_map.tobytes() == automatic.statistic_map.tobytes()
    from nereids import analysis as a
    data = a.Dataset.counts([[[80, 0]]], [[[100, 0]]], edges, exposure_ratio=2., t0_us=0., flight_path_m=10.)
    settings = a.defaults.fit(data)
    settings.instrument = "None"
    settings.spectrum.temperature = a.Param.fixed(293.6)
    settings.spectrum.normalization[0] = a.Param.free(1., .01, 2.)
    direct = a.map(data, [[True, True]], [], settings)
    np.testing.assert_equal(result._report.as_dict(), direct.as_dict())
    np.testing.assert_equal(result.fits[0, 0]._report.as_dict(), direct.pixel(0, 0).as_dict())
    assert result.fits[0, 0].covariance is None
    observed = direct.pixel(0, 0, data)
    replay = direct.pixel(0, 0)
    np.testing.assert_equal(observed.counts.sample, [80])
    np.testing.assert_equal(observed.predicted, replay.predicted)
    assert not replay.counts.expected_sample.size and not replay.counts.expected_open.size
    assert result.fits[0, 0].normalization[0] == pytest.approx(0.4)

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
    single = nereids.fit_counts(sample, beam, *args, **options)
    assert single._report.provenance.temperature_model == "free-gas effective temperature"
    assert single._report.provenance.endf_library is None
    options["endf_library"] = "jeff3.3"
    lean = nereids.map_counts(sample[:, None, None], beam[:, None, None], *args, **options)
    assert lean.fits[0, 0].expected_open == lean.fits[0, 0].expected_sample == []
    mapped = nereids.map_counts(sample[:, None, None], beam[:, None, None], *args, keep_map_spectra=True, **options)
    assert mapped._report.provenance.endf_library == "JEFF-3.3"
    assert mapped.fits[0, 0]._report.provenance.endf_library == "JEFF-3.3"
    for fit in [single, mapped.fits[0, 0]]:
        np.testing.assert_allclose(fit.expected_open, beam, rtol=1e-7)
        np.testing.assert_allclose(fit.expected_sample, sample, rtol=1e-7)
        assert fit.fitted_background == pytest.approx([2., 3.])
    reference = (args[0], [(_isotope(), .00015)])
    calibration = options | {"t0_us": (0., -.2, .2)}
    seen = []
    def cancel(done, total, statistic):
        seen.append((done, total, statistic))
        return True
    with pytest.raises(nereids.CountsDidNotConverge) as stopped:
        nereids.calibrate_counts(sample, beam, *reference, **calibration, max_iter=9, progress=cancel)
    assert stopped.value.cancelled and seen == [(0, 9, stopped.value.statistic)]
    cal, statistics = nereids.calibrate_counts(sample, beam, *reference, **calibration, threads=4)
    assert statistics["threads_used"] == 1
    with pytest.raises(nereids.AnalysisError, match="at least one worker thread"):
        nereids.calibrate_counts(sample, beam, *reference, **calibration, threads=0)
    single = nereids.fit_counts(sample, beam, *reference, **(options | {"t0_us": cal.t0_us}))
    assert cal.flight_path_m == 10.
    assert statistics["deviance"] == pytest.approx(single.statistic)

    beam = np.full((1, 1, 3), 100)
    seen = []
    def stop(done, total):
        seen.append((done, total))
        return done == 1
    options = dict(c=1., family="none", temperature_k=293.6, t0_us=0., flight_path_m=10.)
    result = nereids.map_counts(beam, beam, [100., 101.], [], progress=stop, **options)
    assert seen == [(0, 3), (1, 3)]
    assert not result.complete and result.n_converged == 1 and result.n_failed == 0
    assert result.fits[0, 1] is None
    seen.clear()
    def finish(done, total):
        seen.append((done, total))
        return done == total
    result = nereids.map_counts(beam, beam, [100., 101.], [], progress=finish, **options)
    assert seen == [(0, 3), (1, 3), (2, 3), (3, 3)]
    assert result.complete and result.n_converged == 3

    def interrupt(*args):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        nereids.map_counts(beam, beam, [100., 101.], [], progress=interrupt, **options)


@pytest.mark.skipif(os.getenv("NEREIDS_COUNTS_COVERAGE") != "1", reason="slow: 160 joint thermometry fits")
def test_joint_density_temperature_coverage():
    path = Path(__file__).resolve().parents[1] / "crates/nereids-counts/src/model_tests/thermal_counts.csv"
    means = np.loadtxt(path, delimiter=",")
    edges = np.linspace(98, 106, 33)
    isotope = _isotope()
    rng = np.random.default_rng(17531)
    covered = np.zeros(2, dtype=int)
    for _ in range(160):
        open_beam, sample = rng.poisson(means).T
        fit = nereids.fit_counts(sample, open_beam, edges, [(isotope, 0.00014)],
                                 c=1., family="none", temperature_k=350, fit_temperature=True, t0_us=0., flight_path_m=10)
        covered += [abs(fit.densities[0] - 0.00015) <= fit.uncertainties[0],
                    abs(fit.temperature_k - 400) <= fit.temperature_uncertainty]
    assert np.all((covered >= 88) & (covered <= 129)), covered


@pytest.mark.skipif(not os.getenv("NEREIDS_COUNTS_CUBE"), reason="open: measured counts cube requires the external NEREIDS_COUNTS_CUBE fixture")
def test_measured_counts_cube():
    with np.load(os.environ["NEREIDS_COUNTS_CUBE"], allow_pickle=False) as cube:
        isotope = nereids.load_endf_file(str(cube["endf_file"].item()))
        result = nereids.map_counts(cube["sample_counts"], cube["open_beam_counts"],
                                    cube["tof_edges_us"], [(isotope, float(cube["density_start"]))],
                                    family="none", temperature_k=293.6, c=float(cube["exposure_ratio"]), t0_us=0., flight_path_m=float(cube["flight_path_m"]))
    assert result.n_converged > 0
    assert np.all(result.half_deviance_map[result.converged_map] >= 0)


def test_measured_histogram_requires_recorded_edges():
    filename = Path(__file__).parent / "data/venus/aggregated_hf_120min.npz"
    with np.load(filename) as archive:
        sample, beam = archive["sample_counts"], archive["open_beam_counts"]
        with pytest.raises(nereids.CountsFitError, match="edges"):
            nereids.fit_counts(sample, beam, archive["energies_ev"], [])
        if edges_file := os.getenv("NEREIDS_MEASURED_EDGES"):
            measured_edges = np.load(edges_file, allow_pickle=False)
            isotope = nereids.load_endf_file(str(Path(__file__).parent / "data/endf/Hf-177.endf"))
            result = nereids.fit_counts(sample[::-1], beam[::-1], measured_edges,
                                        [(isotope, 1e-5)], c=float(archive["pc_ratio"]), temperature_k=293.6,
                                        t0_us=0., flight_path_m=25, delta_t_us=0.5, delta_l_m=0.005)
            assert 1e-5 < result.densities[0] < 1e-4


def test_grouped_fixed_density_has_held_covariance():
    group = nereids.IsotopeGroup.from_data("mixture", [(_isotope(), 0.25), (_isotope(), 0.75)])
    result = nereids.fit_counts([100], [100], [100, 101], family="none", groups=[group],
                                initial_densities=[0.0], fix_densities=True,
                                c=1., temperature_k=0, t0_us=0., flight_path_m=10)
    different = nereids.create_resonance_data(26, 56, 55, 1e-5, [(51., .5, .15, .8)], formalism="slbw")
    with pytest.raises(nereids.AnalysisError, match="Z=26, A=56"):
        nereids.fit_counts([100], [100], [100, 101], [(_isotope(), .1), (different, .1)],
                           c=1., family="none", flight_path_m=10., t0_us=0.)
    with pytest.raises(nereids.AnalysisError, match="mixture"):
        nereids.map_counts([[[100]]], [[[100]]], [100, 101], groups=[group, group],
                           c=1., family="none", flight_path_m=10., t0_us=0.)
    assert result.densities == [0.0]
    assert result.roles[0] == "density group 1 (Z=26, A=56 + Z=26, A=56)"
    assert np.asarray(result.covariance).shape == (len(result.roles), len(result.roles))
    assert np.isnan(result.covariance[0]).all()
    assert result.statistic == pytest.approx(2 * result.half_deviance)
    assert result.expected_sample == pytest.approx([100])
    assert result.flux_weighting == "open"
    assert result.uniform_fallback_bins == 0

    edges = np.array([97., 99., 102., 103., 107.])
    beam = np.array([10, 500, 6, 900])
    geometry = dict(isotopes=[(_isotope(), .00015)], temperature_k=0., t0_us=.4, flight_path_m=10., delta_t_us=.1)
    flux = list(zip((edges[1:] + edges[:-1]) / 2, beam / np.diff(edges)))
    for predict in (lambda: nereids.predict_binned_transmission(edges, incident_flux=flux, **geometry),
                    lambda: nereids.predict_counts(edges, beam, c=1., incident_flux=flux, **geometry)):
        with pytest.raises(nereids.AnalysisError, match="extend_flux_nearest"):
            predict()
    short = dict(incident_flux=flux, extend_flux_nearest=True)
    expected = nereids.predict_binned_transmission(edges, **short, **geometry)
    ranges = [dict(table="incident flux", start=a, end=b, unit="µs") for a, b in [(97., 98.), (105., 107.)]]
    assert expected.provenance["extensions"] == ranges
    assert not nereids.predict_binned_transmission(edges[::-1], **geometry).provenance["extensions"]
    fixed = dict(c=1., fix_densities=True, normalization=[1., 0., 0.], **geometry)
    for options in ({}, short):
        fit = nereids.fit_counts([5, 200, 3, 800], beam, edges, **fixed, **options)
        assert fit.extensions == ranges
        np.testing.assert_allclose(fit._report.predicted, expected, rtol=1e-7)
        assert np.dot(fit.residuals, fit.residuals) == pytest.approx(fit.statistic)
    uniform = nereids.predict_binned_transmission(edges, **geometry)
    for background, dof in [(None, 1), ([1] * 4, 4)]:
        fit = nereids.fit_counts([0, 0, 4, 0], [0] * 4, edges, sample_background_shape=background, **fixed)
        np.testing.assert_allclose(fit._report.predicted, uniform, rtol=1e-7)
        assert fit.uniform_fallback_bins == 4 and fit.degrees_of_freedom == dof

    edges = np.arange(99., 108.)
    energy = lambda t: energy_at(t, 10.)
    group = nereids.IsotopeGroup.from_data("Fe", [(_isotope(), 1.)])
    settings = dict(c=1., family="none", groups=[group], initial_densities=[0.], fix_densities=True,
                    temperature_k=0., t0_us=0., flight_path_m=10.)
    sample = np.full(8, 80)
    sample[[0, 2, 7]] = 999
    fit = nereids.fit_counts(sample, np.full(8, 100), edges, **settings,
                             excluded=[False, False, True, False, False, False, False, False],
                             fit_energy_range=(energy(106.), energy(100.)),
                             normalization=[(1., .1, 2.), 0., 0.])
    assert fit.normalization[0] == pytest.approx(.8)
    assert fit.statistic == pytest.approx(0., abs=1e-10)
    trend = np.arange(-7, 8, 2)
    beam = np.stack((100 + trend, 50 - trend), axis=-1)[:, None, :]
    mapped = nereids.map_counts(beam, beam, edges, **settings, keep_map_spectra=True)
    np.testing.assert_array_equal(mapped.converged_map, [[True, True]])
    for pixel in range(2):
        fit = mapped.fits[0, pixel]
        assert fit.densities == [0.]
        assert fit.flux_weighting == "pooled_open"
        np.testing.assert_allclose(fit.expected_open, beam[:, 0, pixel], rtol=1e-6)


def test_counts_bindings_receive_numpy(monkeypatch, tmp_path):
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
    nereids.fit_counts(y, y, edges, [], **options)
    with pytest.raises(nereids.AnalysisError, match="Free at least one"):
        nereids.calibrate_counts(y, y, edges, [], **(options | {"t0_us": (0.,)*3}))
    nereids.map_counts(y[:, None, None], y[:, None, None], edges, [], **options)
    monkeypatch.undo()
    with pytest.raises(nereids.AnalysisError, match="double precision"):
        nereids.fit_counts([2**53 + 1], [100], [100., 101.], [], **options)
    for dtype in (">u8", ">f8", "f2", "f4", "f8"):
        source = y.astype(dtype)[::-1]
        data = analysis.Dataset.counts(source, source, edges, exposure_ratio=1., t0_us=0., flight_path_m=10.)
        assert np.shares_memory(data.values, source)
        np.testing.assert_array_equal(analysis.spectrum(data, analysis.Selection.pixel(0, 0)).counts[0], source)
    assert len(calls) == 3
    for cube in calls:
        np.testing.assert_array_equal(cube[:, 0, 0], y)

    from _stored_counts import check_correlations
    check_correlations()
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
    observed = analysis.spectrum(dataset, pixel)
    supplied = analysis.Dataset.transmission(
        observed.values, observed.uncertainty, bin_edges_us=project["edges"],
        t0_us=project["time"], flight_path_m=project["path"], endf_library=project["endf_library"])
    reports = os.getenv("NEREIDS_GUI_REPORTS")
    gui = json.loads(Path(reports).read_text()) if reports else None
    if gui is not None:
        settings = analysis.FitSettings.from_dict(project["transmission"])
        settings.instrument = "None"
        settings.spectrum.calibrate_time_zero = True
        settings.reference = dict(temperature_k=0., densities=[0.4],
                                  density_uncertainties=[0.004], temperature_uncertainty_k=1.25)
        reference = analysis.calibrate(supplied, pixel, project["isotopes"], settings)
        expected = json.loads(Path(reports).with_suffix(".cal.json").read_text())
        assert [reference.calibration.as_dict(), reference.result_notes.as_dict()] == expected
    for i, path in enumerate(("transmission", "counts")):
        settings = analysis.FitSettings.from_dict(project[path])
        settings.instrument = "None"
        data = dataset if path == "counts" else supplied
        result = analysis.fit(data, pixel, project["isotopes"], settings)
        assert result.provenance.endf_library == project["endf_library"]
        embedded = result.provenance.evaluations[0].evaluation
        assert embedded.embedded and embedded.source == "Unknown" and embedded.library is None
        if gui is not None:
            np.testing.assert_equal(result.as_dict(), analysis.FitReport(**gui[i]).as_dict())
        mapped = analysis.map(data, analysis.Selection.region([]), project["isotopes"], settings)
        check = mapped.pixel(0, 0)
        assert check.pixel_checks.temperature == "Held"
        if path == "counts":
            assert check.pixel_checks.high_deviance is False
        row = check.error_summary["estimates"][0]
        assert row["robust_se"] is None and "map pixels" in row["robust_reason"]
        variance = 1 / 800 + 1 / 1600
        assert check.pixel_checks.conditional_covariance == pytest.approx([variance])
        probe, = check.pixel_checks.shape
        assert probe.target == 0
        for side, delta in [(probe.lower, -2 * np.sqrt(variance)), (probe.upper, 2 * np.sqrt(variance))]:
            change = np.expm1(-delta)
            rise = (change**2 / variance if path == "transmission"
                    else 2 * (2400 * np.log1p(change / 3) + 800 * delta))
            assert side.Rise == pytest.approx(rise, abs=2e-5)
        if path == "counts" and gui is not None:
            expected = json.loads(Path(reports).with_suffix(".map.json").read_text())
            assert [mapped.error_summary.as_dict(), mapped.result_notes.as_dict()] == expected
        spec = settings.spectrum
        density = spec.groups[0].density
        options = dict(family="none", isotopes=[(project["isotopes"][0], density.start)], t0_us=project["time"],
                       flight_path_m=project["path"], density_bounds=[(density.lower, density.upper)],
                       normalization=[v.start for v in spec.normalization], temperature_k=spec.temperature.start,
                       reference_energy_ev=spec.reference_ev)
        if path == "counts":
            wrapped = nereids.fit_counts(project["sample"][:, 0, 0], project["open"][:, 0, 0],
                                         project["edges"],
                                         c=1., **options)
            np.testing.assert_equal(wrapped.expected_sample, result.counts.expected_sample)
            np.testing.assert_equal(wrapped.expected_open, result.counts.expected_open)
        else:
            wrapped = nereids.fit_transmission(None, observed.values, observed.uncertainty,
                                               bin_edges_us=project["edges"], **options)
            np.testing.assert_equal(wrapped.predicted, result.predicted)
        assert wrapped._report.provenance.endf_library == result.provenance.endf_library
        summary = result.error_summary
        assert summary == wrapped.error_summary
        first = summary["estimates"][0]
        assert first["nominal_se"] == result.estimates[0].standard_error
        if path == "counts":
            assert first["nominal_method"] == "Poisson-model SE"
            assert first["robust_se"] == result.counts.sensitivity.targets[0].robust_se
            assert summary["sensitivity"]["bins"] == len(project["edges"]) - 1
            assert any("two time bins apart" in note and "Poisson error was more reliable" in note
                       for note in summary["cautions"])
            assert not any("High deviance" in note for note in summary["cautions"])
            bins = len(project["edges"]) - 1
            beam = np.full(bins, 100)
            split = np.where(np.arange(bins) < bins // 2, 10, 90)
            poor = nereids.fit_counts(split, beam, project["edges"], c=1., **options)
            caution = poor.error_summary["cautions"][0]
            assert poor.result_notes["cautions"][0] == caution
            ratio = poor.statistic / poor.degrees_of_freedom
            assert f"Deviance per degree of freedom is {ratio:.2f}" in caution
            assert "depend on each other" in caution and "residuals" in caution
            old = result.counts.sensitivity
            del result.counts.sensitivity
            legacy = result.error_summary["estimates"][0]
            assert legacy["robust_se"] is None and legacy["robust_reason"] == "No stored count scores."
            result.counts.sensitivity = old
        else:
            assert first["nominal_method"] == "Supplied-error SE"
            assert first["robust_reason"].endswith("No count scores.")
        assert wrapped.statistic == result.statistic
        assert wrapped.densities == [result.estimates[0].value]
        assert wrapped.uncertainties == [result.estimates[0].standard_error]
        np.testing.assert_equal(wrapped._report.predicted, result.predicted)
        np.testing.assert_equal(wrapped.covariance, result.covariance)
        np.testing.assert_equal(wrapped._report.as_dict()["estimates"], result.as_dict()["estimates"])
