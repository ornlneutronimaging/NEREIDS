import hashlib
import re
import sys
from operator import attrgetter
from pathlib import Path

import numpy as np
import pytest

import nereids as nr
from nereids import analysis as engine
import _spectra as cases
from scripts.reference_flight import energy_at, time_at


DATA = Path(__file__).parent / "data"
E = np.array([47., 50., 53.])


@pytest.fixture
def iron():
    return nr.create_resonance_data(26, 56, 55., 1e-5, [(50., .5, .15, .8)], formalism="slbw")


def slbw(energy, centre=50., gn=.15, gg=.8):
    neutron = gn * np.sqrt(energy / centre)
    total = neutron + gg
    k2 = 2 * 939565420.52 * (55 / 56)**2 * energy / 197326980.4**2
    return np.pi / (100 * k2) * neutron * total / ((energy - centre)**2 + (total / 2)**2)


def test_element_name():
    assert nr.element_name(26) == "Iron"


def test_element_symbol():
    assert nr.element_symbol(26) == "Fe"


def test_parse_isotope_str():
    assert nr.parse_isotope_str("Fe-56") == (26, 56)


def test_natural_abundance():
    assert nr.natural_abundance(26, 56) == pytest.approx(.91754)


def test_natural_isotopes():
    assert dict(nr.natural_isotopes(26)) == pytest.approx({
        (26, 54): .05845, (26, 56): .91754, (26, 57): .02119, (26, 58): .00282})


def test_tof_to_energy():
    light = 25e6 / 299_792_458
    for t in (light / 2, light):
        with pytest.raises(ValueError, match=f"{t} µs must exceed the light transit time {light} µs"):
            nr.tof_to_energy(t, 25.)
    with pytest.raises(ValueError, match=f"for 1[0]+ eV .*light transit time {light} µs"):
        nr.energy_to_tof(1e30, 25.)
    assert np.isfinite(nr.tof_to_energy(np.nextafter(light, np.inf), 25.))
    assert nr.tof_to_energy(100., 10.) == pytest.approx(energy_at(100., 10.))


def test_energy_to_tof():
    assert nr.energy_to_tof(5., 10.) == pytest.approx(time_at(5., 10.))


def test_tof_to_energy_centers():
    with pytest.raises(ValueError, match="light transit time"):
        nr.tof_to_energy_centers(np.array([2. + 10e6 / 299_792_458, 100.]), 10., 2.)
    centers = nr.tof_to_energy_centers(np.array([100., 120., 150.]), 10., 2.)
    np.testing.assert_allclose(centers, energy_at(np.array([133., 108.]), 10.))
    with pytest.raises(TypeError, match="delay_us"):
        nr.tof_to_energy_centers(np.array([100., 120.]), 10.)

    exports_030 = """
        BankSpectrum CalibrationResult EnergyLaw FitResult IkedaCarpenter InputData IsotopeGroup
        ModelJacobianResult NexusData NexusMetadata ResolutionCalibration ResonanceData RunHealth
        RunLog SpatialResult TabulatedResolution TraceDetectabilityReport apply_resolution
        beer_lambert calibrate_energy calibrate_resolution compute_model_jacobian
        create_resonance_data cross_sections detect_bad_pixels detect_dead_pixels
        detect_dead_pixels_chunked detect_hot_pixels doppler_broaden element_name element_symbol
        energy_to_tof fit_counts_spectrum_typed fit_spectrum_typed forward_model from_counts
        from_counts_with_nuisance from_transmission intervals_intersect intervals_where load_endf
        load_endf_file load_nexus_bank_spectrum load_nexus_events load_nexus_histogram
        load_resolution load_tiff_folder load_tiff_stack natural_abundance natural_isotopes
        normalize parse_isotope_str precompute_cross_sections probe_nexus read_run_log
        read_tof_sidecar resolution_broaden run_health spatial_map_typed tof_to_energy
        tof_to_energy_centers trace_detectability trace_detectability_survey
    """.split()
    for name in exports_030:
        try:
            getattr(nr, name)
        except AttributeError as error:
            removed, _, hint = str(error).partition("Use ")
            assert name in removed and "python-api.html" in hint
            targets = re.findall(r"\bnereids\.([\w.]*\w)", hint)
            assert targets and all(callable(attrgetter(target)(nr)) for target in targets)
    with pytest.raises(AttributeError, match="has no attribute 'unrelated'"):
        nr.unrelated


def test_create_resonance_data(iron):
    assert (iron.z, iron.a, iron.awr, iron.n_resonances, iron.l_values) == (26, 56, 55., 1, [0])


def test_load_endf_file(tmp_path):
    data = nr.load_endf_file(str(DATA / "endf/parameters/Fe-56.endf"))
    assert (data.z, data.a, data.awr) == (26, 56, 55.45443)
    for isotope, section in (("K-40", "MF=2 MT=151"), ("S-36", "MF=2 MT=151"), ("N-14", "MF=3 MT=1")):
        with pytest.warns(UserWarning, match=f"{isotope} {section}"):
            nr.load_endf_file(str(DATA / f"endf/sections/{isotope}.endf"))
    source = DATA / "synthetic/mf3_mt91_decreasing.endf"
    with pytest.warns(UserWarning, match=r"MF=3 MT=91.*1800000 eV.*1700000 eV"):
        data = nr.load_endf_file(str(source))
    assert (data.z, data.a, data.n_resonances) == (72, 178, 1)
    required = tmp_path / "capture.endf"
    required.write_text(source.read_text().replace("7237 3 91", "7237 3102"))
    with pytest.raises(ValueError, match=r"capture\.endf.*MF=3 MT=102.*1800000 eV.*1700000 eV"):
        nr.load_endf_file(str(required))


def test_load_endf(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="Unknown library"):
        nr.load_endf(26, 56, library="invalid")
    with pytest.raises(ValueError, match=r"Fe-60 .*ENDF/B-VIII.1.*JEFF-3.3, JENDL-5"):
        nr.load_endf(26, 60, library="endf8.1")
    for load in (lambda: nr.load_endf(47, 108), nr.IsotopeGroup.custom("Ag", [(47, 108, 1.)]).load_endf):
        with pytest.raises(ValueError, match=r"Ag-108 .*JENDL-5.*ENDF/B-VIII.1"):
            load()
    with pytest.raises(TypeError):
        nr.IsotopeGroup.subset(26, [54])
    with pytest.raises(ValueError, match="renormalized"):
        nr.IsotopeGroup.subset(26, [54], mode="partial")
    if sys.platform in ("linux", "darwin"):
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
        cache = tmp_path / "Library/Caches" if sys.platform == "darwin" else tmp_path
        folder = cache / "nereids/endf/JEFF-3.3"
        folder.mkdir(parents=True)
        (folder / "Fe-56.endf").write_bytes((DATA / "endf/parameters/Fe-56.endf").read_bytes())
        iron = nr.load_endf(26, 56, library="jeff3.3")
        assert iron.endf_library == "JEFF-3.3"
        local = nr.load_endf_file(str(folder / "Fe-56.endf"))
        archive = nr.load_endf_file(str(DATA / "endf/parameters/Fe-56.zip"))
        assert archive.evaluation["sha256"] == local.evaluation["sha256"]
        digest = hashlib.sha256((folder / "Fe-56.endf").read_bytes()).hexdigest()
        for item in (local, iron):
            assert item.evaluation["sha256"] == digest
            assert item.evaluation["mat"] == 2631 and item.evaluation["nmod"] == 1
            assert item.evaluation["nlib"] == 0 and item.evaluation["nver"] is None
        assert local.evaluation["source"] == "Local" and local.evaluation["library"] is None
        assert iron.evaluation["library"] == "JEFF-3.3"
        raw = (DATA / "endf/Hf-177.endf").read_bytes().replace(b"\r\n", b"\n")
        crlf = raw.replace(b"\n", b"\r\n")
        path = tmp_path / "hafnium.endf"
        path.write_bytes(crlf)
        hafnium = nr.load_endf_file(str(path))
        assert hafnium.evaluation["sha256"] == hashlib.sha256(crlf).hexdigest()
        assert hafnium.evaluation["mat"] == 7234
        xs = nr.cross_sections(E, hafnium)["total"]
        other = nr.cross_sections(E, iron)["total"]
        from _prediction_writes import check_writes
        check_writes(xs)
        assert xs.copy().provenance == xs.provenance
        assert type(xs + other) is np.ndarray
        assert type(np.stack([xs, other])) is np.ndarray
        copy = xs.copy()
        copy[:] += other
        assert copy.provenance is None and xs.provenance is not None
        group = nr.IsotopeGroup.custom("Fe", [(26, 56, 1.)])
        group.load_endf(library="JEFF-3.3")
        data = nr.analysis.Dataset.transmission([.8] * 3, [.01] * 3, energies_ev=E, endf_library="endf8.0")
        for item in (iron, group, nr.IsotopeGroup.from_data("Fe", [(iron, 1.)])):
            settings = nr.analysis.defaults.fit(data, [item])
            settings.instrument = "None"
            settings.spectrum.groups[0].density = nr.analysis.Param.fixed(0.)
            settings.spectrum.temperature = nr.analysis.Param.fixed(0.)
            fit = nr.analysis.fit(data, nr.analysis.Selection.pixel(0, 0), [item], settings)
            assert fit.provenance.endf_library == "JEFF-3.3"
            assert not fit.provenance.library_spread_assessed
            assert fit.provenance.evaluations[0].evaluation.as_dict() == iron.evaluation
        local_settings = nr.analysis.defaults.fit(data, [local])
        local_settings.instrument = "None"
        local_settings.spectrum.temperature = nr.analysis.Param.fixed(0.)
        local_fit = nr.analysis.fit(data, nr.analysis.Selection.pixel(0, 0), [local], local_settings)
        assert local_fit.provenance.endf_library is None
        mixed = [iron, hafnium]
        settings = nr.analysis.defaults.fit(data, mixed)
        settings.instrument = "None"
        settings.spectrum.temperature = nr.analysis.Param.fixed(0.)
        for g in settings.spectrum.groups:
            g.density = nr.analysis.Param.fixed(0.)
        result = nr.analysis.fit(data, nr.analysis.Selection.pixel(0, 0), mixed, settings)
        assert result.provenance.endf_library == "JEFF-3.3"
        assert data.endf_library == "ENDF/B-VIII.0"
        _check_subset(folder)


def _check_subset(folder):
    def row(section, *fields):
        return "".join(f"{v:11}" for v in fields).ljust(66) + "2625" + section + "\n"

    for mass, xs in ((54, 5), (57, 11)):
        za = 26000 + mass
        (folder / f"Fe-{mass}.endf").write_text(
            row(" 1451", za, mass, 0, 0, 0, 0) + row(" 3  1", za, mass, 0, 0, 0, 0)
            + row(" 3  1", 0, 0, 0, 0, 1, 2) + row(" 3  1", 2, 2)
            + row(" 3  1", .001, xs, 1e6, xs))
    retained = .05845 + .02119
    for mode, divisor in (("natural", 1.), ("renormalized", retained)):
        group = nr.IsotopeGroup.subset(26, [54, 57], mode=mode)
        group.load_endf("jeff3.3")
        prediction = nr.analysis.predict(E, groups=[(group, .1)], temperature_k=0., resolution="none")
        expected = np.exp(-.1 * (.05845 * 5 + .02119 * 11) / divisor)
        np.testing.assert_allclose(prediction.predicted, expected, rtol=1e-12)
        meta = prediction.provenance.groups[0].subset
        assert [m.isotope.a for m in prediction.provenance.evaluations] == [54, 57]
        assert len({m.evaluation.sha256 for m in prediction.provenance.evaluations}) == 2
        data = nr.analysis.Dataset.transmission([expected] * 3, [.01] * 3, energies_ev=E)
        settings = nr.analysis.defaults.fit(data, [(group, .09)])
        settings.instrument = "None"
        settings.spectrum.normalization = [nr.analysis.Param.fixed(v) for v in (1., 0., 0.)]
        settings.spectrum.temperature = nr.analysis.Param.fixed(0.)
        fitted = nr.analysis.fit(data, nr.analysis.Selection.pixel(0, 0), [group], settings)
        for m, mass in zip(fitted.provenance.evaluations, [54, 57], strict=True):
            assert m.isotope.a == mass
            assert m.evaluation.sha256 == hashlib.sha256((folder / f"Fe-{mass}.endf").read_bytes()).hexdigest()
        assert meta.retained_fraction == pytest.approx(retained)
        assert meta.mode == mode and meta.omitted == [[26, 56], [26, 58]]
    for mode, scale in (("natural", .05845), ("renormalized", 1.)):
        group = nr.IsotopeGroup.subset(26, [54], mode=mode)
        group.load_endf("jeff3.3")
        expected = np.exp(-.1 * scale * 5)
        prediction = nr.analysis.predict(E, groups=[(group, .1)], temperature_k=0., resolution="none")
        np.testing.assert_allclose(prediction.predicted, expected, rtol=1e-12)
        meta = prediction.provenance.groups[0].subset
        assert meta.mode == mode and meta.retained_fraction == pytest.approx(.05845)
        assert meta.omitted == [[26, 56], [26, 57], [26, 58]]
        edges = [100., 101., 102., 103.]
        options = dict(groups=[group], initial_densities=[.1], fix_densities=True, family="none",
                       temperature_k=0., flight_path_m=10., t0_us=0., normalization=[1., 0., 0.])
        transmission = cases.bins(edges, **options)
        counts = cases.bins(edges, c=1., **options, beam=[100.] * 3)
        np.testing.assert_allclose(transmission, expected)
        np.testing.assert_allclose(counts[1], 100. * expected)
        for array in (transmission, counts):
            assert array.provenance["settings"]["spectrum"]["groups"][0]["subset"] == group.subset_info
        data = nr.analysis.Dataset.transmission([expected] * 3, [.01] * 3, energies_ev=E)
        settings = nr.analysis.defaults.fit(data, [(group, .09)])
        settings.instrument = "None"
        settings.spectrum.normalization = [nr.analysis.Param.fixed(v) for v in (1., 0., 0.)]
        settings.spectrum.temperature = nr.analysis.Param.fixed(0.)
        pixel = nr.analysis.Selection.pixel(0, 0)
        fit = nr.analysis.fit(data, pixel, [group], settings)
        assert fit.estimates[0].value == pytest.approx(.1)
        assert fit.provenance.settings.spectrum.groups[0].subset.as_dict() == group.subset_info
        fitted = nr.analysis.map(data, [[True]], [group], settings)
        assert fitted.provenance.settings.spectrum.groups[0].subset.as_dict() == group.subset_info
        for report in (fit, fitted, fitted.pixel(0, 0), prediction):
            assert [m.isotope.a for m in report.provenance.evaluations] == [54]
            assert not report.provenance.library_spread_assessed
            assert report.provenance.temperature_model == "free-gas effective temperature"
        assert prediction.provenance.temperature_k == 0.
        assert fitted.pixel(0, 0).estimates[0].value == pytest.approx(.1)
        low = nr.analysis.Dataset.transmission([expected] * 3, [.01] * 3, energies_ev=[1., 1.1, 2.])
        with pytest.warns(UserWarning, match="At or below 1 eV"):
            cold = nr.analysis.fit(low, pixel, [group], settings)
        with pytest.warns(UserWarning, match="At or below 1 eV"):
            image = nr.analysis.map(low, [[True]], [group], settings)
        for record in (cold, image, image.pixel(0, 0)):
            assert record.provenance.scattering_limit.minimum_ev == 1.
        high = nr.analysis.Dataset.transmission([expected] * 3, [.01] * 3, energies_ev=[5., 6., 7.])
        assert nr.analysis.fit(high, pixel, [group], settings).provenance.scattering_limit is None
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            assert nr.analysis.fit(low, pixel, [group], settings).provenance.scattering_limit.minimum_ev == 1.
        from _evaluations import check_support, check_windows, check_spread, check_cold_dip
        check_support(group, settings, expected, options)
        other = folder.parent / "JENDL-5"
        other.mkdir(exist_ok=True)
        missing = nr.analysis.compare_libraries(fit)["members"][0]
        assert not missing["comparisons"] and "JENDL-5" in missing["missing"]
        alt = other / "Fe-54.endf"
        alt.write_text((folder / "Fe-54.endf").read_text().replace(row(" 3  1", .001, 5, 1e6, 5),
                                                                  row(" 3  1", .001, 9, 1e6, 9)))
        member = nr.analysis.compare_libraries(fitted.pixel(0, 0, dataset=data))["members"][0]
        assert member["matching_libraries"] == ["JEFF-3.3"]
        assert member["warnings"] == []
        pair, = member["comparisons"]
        assert pair["cold_peaks"] is pair["cold_wings"] is None
        diff = pair["doppler_at_centres"]
        assert diff["points"] == 3 and diff["total"]["second_minus_first_b"] == 4.
        assert diff["capture"]["absolute_difference_b"] == 0.
        assert diff["total"]["energy_ev"] == pytest.approx(53.)
        check_cold_dip(folder / "Fe-54.endf", alt, group, row)
        check_spread(alt, fit, row, data)
        line = (DATA / "synthetic/mf3_mt91_decreasing.endf").read_text().splitlines()[:6]
        alt.write_text("\n".join(line).replace("7.217800+4", "2.605400+4"))
        check_windows(folder / "Fe-54.endf", alt, group, fit, expected)
        sample = nr.analysis.compare_libraries(fit)["members"][0]["comparisons"][0]
        assert sample["cold_peaks"]["total"]["energy_ev"] == 50.
        assert sample["cold_wings"]["points"] == 4
        assert abs(sample["cold_wings"]["capture"]["energy_ev"] - 50.) == pytest.approx(.475)
        alt.write_bytes((folder / "Fe-57.endf").read_bytes())
        wrong = nr.analysis.compare_libraries(fit)["members"][0]
        assert not wrong["comparisons"] and "JENDL-5" in wrong["errors"][0]
        alt.unlink()
        settings.spectrum.groups[0].subset.retained_fraction = .9
        with pytest.raises(nr.AnalysisError):
            nr.analysis.fit(data, pixel, [group], settings)


def test_cross_sections(iron):
    with pytest.warns(UserWarning, match="At or below 1 eV"):
        xs = nr.cross_sections(np.array([.9, 6., 7.]), iron)
    assert xs["total"].provenance["scattering_limit"]["minimum_ev"] == .9
    assert xs["total"][1:].provenance is None
    np.testing.assert_allclose(nr.cross_sections(E, iron)["total"], slbw(E), rtol=1e-6)


def _moderator_counts(slope, intercept, beta, fraction, *, edges=None, rate=1e5, levels=None, path=16., max_ev=1000.):
    if edges is None:
        edges = path * 10.22 + 1.5 * np.arange(-4, 6)
    flight = np.arange(.0025, edges[-1], .005)
    flight = flight[flight > path * 1e6 / 299_792_458]
    energy = energy_at(flight, path)
    alpha = slope * np.sqrt(energy.clip(max=max_ev)) + intercept

    def cdf(edge):
        delay = np.maximum(edge - flight, 0.)
        x = alpha * delay
        z = (alpha - beta) * delay
        prompt = 1 - np.exp(-x) * (1 + x + x*x/2)
        stored = (alpha / (alpha - beta))**3 * (np.exp(-beta*delay) - np.exp(-x) * (1 + z + z*z/2))
        return prompt - fraction * stored

    weights = np.diff([cdf(edge) for edge in edges], axis=0)
    xs = slbw(energy) if levels is None else sum(slbw(energy, e, gn, gg) for e, _, gn, gg in levels)
    beam = np.rint(rate * .005 * weights.sum(axis=1))
    sample = np.rint(rate * .005 * (weights * np.exp(-.00015 * xs)).sum(axis=1))
    return edges, sample.astype("uint64"), beam.astype("uint64")


def test_structured_beam_floor(iron):
    edges = np.linspace(96., 108., 25)
    t = edges[:-1, None] + np.diff(edges)[:, None]*(np.arange(512) + .5)/512
    density, floor, c = .00015, .08, 1.3
    bare = np.exp(-density * slbw(energy_at(t, 10.))).mean(axis=1)
    beam = np.full(24, 1e6)
    beam[[2, 7, 11, 12, 17, 21]] = [50000, 100000, 80000, 50000, 70000, 150000]
    rng = np.random.default_rng(561)
    opened = rng.poisson(beam)
    sample = rng.poisson(c * beam * (bare + floor))
    options = dict(t0_us=0., flight_path_m=10., temperature_k=0., fit_b0=False, c=c, uniform_flux=True, family="none")
    background = [(.05, 0., .2), 0., 0., 0., 0.]
    args = edges, [(iron, .00014)]
    fit = engine.fit(*cases.counts("fit", sample, opened, *args, background=background, **options))
    i = fit.parameter_names.index("background coefficient 1")
    assert abs(fit.estimates[0].value - density) < 2 * fit.estimates[0].standard_error
    assert abs(fit.estimates[i].value - floor) < 2 * np.sqrt(fit.covariance[i][i])
    assert fit.degrees_of_freedom == 22
    mapped = engine.map(*(detector := cases.counts("map", sample[:, None, None], opened[:, None, None], *args,
                           background=background, **options)))
    np.testing.assert_allclose([p.value[0, 0] for k, p in mapped.estimates.items() if k.startswith("background coefficient")], [e.value for e in fit.estimates if e.name.startswith("background coefficient")])
    np.testing.assert_allclose(mapped.pixel(0, 0, detector[0]).counts.expected_sample, fit.counts.expected_sample)
    cal, stats = cases.reference(engine.calibrate(*cases.counts("calibrate", sample, opened, edges, [(iron, density)], background=background,
                                     **(options | dict(t0_us=(.01, -.2, .2))))))
    assert abs(cal.t0_us) < 3 * np.sqrt(cal.covariance[0][0])
    assert stats.degrees_of_freedom == 22
    root = np.sqrt(energy_at(t, 10.))
    additive = floor + .02 / root + .003 * root + .04 * np.exp(-.8 / root)
    _, predicted = cases.bins(edges, [(iron, density)], background=[floor, .02, .003, .04, .8],
                                     normalization=[.93, 0., 0.], sample_background_shape=np.ones(24),
                                     sample_background_scale=17., **options, beam=beam)
    np.testing.assert_allclose(predicted, c * beam * (.93 * bare + additive.mean(axis=1)) + 17., rtol=1.e-6)


@pytest.mark.server(tier="slow", reason="10000 paired Poisson pixels per spectral grid on both fit paths")
def test_weak_density_maps(iron):
    truth = 1e-6
    options = dict(isotopes=[(iron, truth)], family="none", flight_path_m=10., t0_us=0., temperature_k=0.,
                   normalization=(1., 0., 0.), detect_pixels=False, threads=1)
    rng = np.random.default_rng(20261214)
    for bins, beam in [(1, 28000), (3, 9500)]:
        edges = np.linspace(102.25 - bins * .05, 102.25 + bins * .05, bins + 1)
        time = edges[:-1, None] + (np.arange(1024) + .5) * .1 / 1024
        xs = slbw(energy_at(time, 10.))
        signal = np.exp(-truth * xs)
        trans = signal.mean(axis=1)
        opened = rng.poisson(beam, (bins, 100, 100))
        sample = rng.poisson(beam * trans[:, None, None], opened.shape)
        ratio = sample / opened
        sigma = ratio * np.sqrt(1 / sample + 1 / opened)

        # The linearized density fluctuation has zero expectation under the generating Poisson laws.
        slope = (xs * signal).mean(axis=1) / trans
        info = beam * np.sum(slope**2 * trans / (1 + trans))
        noise = np.einsum("i,ijk->jk", -slope / (1 + trans), sample - trans[:, None, None] * opened) / info

        for path in ("counts", "transmission"):
            estimates = []
            for bounds in [dict(density_bounds=[(0., None)]), {}]:
                if path == "counts":
                    result = engine.map(*cases.counts("map", sample, opened, edges, c=1., **options, **bounds))
                else:
                    result = engine.map(*cases.transmission("map", None, ratio, sigma, bin_edges_us=edges, **options, **bounds))
                assert result.converged.sum() == (result.fitted | result.failed).sum() == 10000
                estimates.append(cases.density_plane(result))
            bounded, signed = estimates
            sem = signed.std(ddof=1) / np.sqrt(signed.size)
            bias = (signed - truth - noise) / truth
            print(f"{path} {bins} bins, truth {truth:g}, bounded {bounded.mean():.8g}, "
                  f"signed {signed.mean():.8g} ± {sem:.3g}, "
                  f"estimated bias {bias.mean():.4%} ± {bias.std(ddof=1)/np.sqrt(signed.size):.4%}")
            assert .009 < sem / truth < .011
            assert bounded.min() == 0. and signed.min() < 0.
            assert bounded.mean() - signed.mean() > 5 * sem
            assert abs(signed.mean() - truth) < 4 * sem


def test_imperfect_counts_calibration():
    _check_imperfect_counts(.9893, 15.9153, .005, .868)


@pytest.mark.server(tier="slow", reason="joint Gaussian calibration from a broad pulse")
def test_broad_pulse_counts_calibration():
    _check_imperfect_counts(0., 16., .7, 1.8)


def _check_imperfect_counts(origin, length, timing, lifetime):
    levels = [(47., .5, .12, .40), (53., .5, .10, .35)]
    material = nr.create_resonance_data(26, 56, 55., 1e-5, levels, formalism="slbw")
    edges, sample, beam = _moderator_counts(
        .48, .27, .1, .13, edges=np.linspace(150., 178., 13), rate=5e8*12/28, levels=levels)
    isotopes = [(material, .00015)]
    cal, stats = cases.reference(engine.calibrate(*cases.counts("calibrate",
        sample, beam, edges, isotopes, c=1., temperature_k=0., t0_us=(origin, -4., 4.),
        flight_path_m=(length, 15., 17.), family="gaussian",
        shape=[(timing, 0., 4.), 0., (lifetime, 0., 10.)], normalization=[(1., .8, 1.2), 0., 0.])))
    t0, path, width, decay = cal.as_dict()["values"]
    assert width == 0. and stats.degrees_of_freedom == 7

    def ratio(length):
        _, y = cases.bins(
            edges, isotopes, c=1., fix_densities=True, temperature_k=0., t0_us=t0,
            flight_path_m=length, delta_e_us=decay, incident_flux=list(zip(
                (edges[:-1] + edges[1:])/2, beam / np.diff(edges))), beam=np.ones(12))
        return np.asarray(y)

    total = sample + beam
    y = ratio(path)
    amplitude = 1.
    for _ in range(5):
        p = amplitude*y / (1 + amplitude*y)
        amplitude *= 1 + (sample - total*p).sum() / (total*p*(1 - p)).sum()
    h = 1.e-6
    slope = (ratio(path + h) - ratio(path - h)) / (2*h)
    score = np.sum((sample - total*p) * slope/y)
    assert abs(score) * np.sqrt(cal.as_dict()["covariance"][1][1]) < .001
    deviance = 2*np.sum(sample*np.log(sample/(total*p)) + beam*np.log(beam/(total*(1-p))))
    assert stats.statistic == pytest.approx(deviance, abs=1e-5)


def test_counts_moderator_probe_at_rate_boundary(iron):
    boundary = -.48 * np.sqrt(.001)
    b = boundary + 1e-6
    truth = b + .0001
    edges, sample, beam = _moderator_counts(.48, truth, .1, .13)

    def fit(initial, upper, low=.001, lower=-.1, iterations=5):
        return cases.reference(engine.calibrate(*cases.counts("calibrate",
            sample, beam, edges, [(iron, .00015)], c=1., temperature_k=0., t0_us=0., flight_path_m=16.,
            family="moderator", shape=(.48, (initial, lower, upper), .1, .13, 0., 0.),
            grid=(low, 1000., 4, 32), normalization=[1., 0., 0.], max_iter=iterations)))

    cal, stats = fit(b, .2)
    assert cal.as_dict()["values"] == pytest.approx([truth], abs=.00003)
    assert stats.statistic < .001
    capped, _ = fit(b, b)
    assert capped.as_dict()["values"] == [b]
    with pytest.raises(nr.AnalysisError, match="pulse shape"):
        fit(-.05, .2)
    edge = np.nextafter(-.48, np.inf)
    with pytest.raises(nr.AnalysisError, match="cannot distinguish"):
        fit(edge, edge, low=1., lower=-1.)

    sample = np.array([147598, 145677, 140390, 118917, 74210, 104209, 132814, 141102, 144101])
    beam = np.full(9, 150000)
    low = .00099
    boundary = -.48 * np.sqrt(low)
    b = boundary + 1e-6

    def ratio(intercept):
        _, s, o = _moderator_counts(.48, intercept, .1, .13, rate=1e12)
        return s / o

    y = ratio(b)
    dy = (ratio(b + 1e-6) - ratio(b - 1e-6)) / 2e-6
    score = np.sum((sample - beam * y) * dy / (y * (1 + y)))
    assert score < 0
    for upper in (.2, b):
        with pytest.raises(nr.CountsDidNotConverge) as stopped:
            fit(b, upper, low=low, iterations=1)
        assert stopped.value.iterations == 1 and not stopped.value.no_progress
        i = stopped.value.parameter_names.index("slowing-down rate intercept")
        assert boundary < stopped.value.parameters[i] < b


def test_joint_moderator_calibration(iron):
    beta, fraction = .2, .15
    edges, sample, beam = _moderator_counts(.35, .1, beta, fraction)
    sigma = np.sqrt(sample * (1 + sample/beam)) / beam
    cal, stats = cases.reference(engine.calibrate(*cases.transmission("calibrate",
        None, sample/beam, sigma, [(iron, .00015)], bin_edges_us=edges, temperature_k=0.,
        t0_us=0., flight_path_m=16., family="moderator", shape=(.48, .27, .1, .13, 0., 0.),
        grid=(.001, 1000., 4, 32))))
    t0, path, slope, intercept, rate, storage, *_ = cal.as_dict()["values"]
    assert stats.statistic < .001
    assert abs(t0) < .1 and abs(path - 16) < .01
    assert slope >= 0 and intercept >= 0
    assert slope*np.sqrt(50) + intercept == pytest.approx(.35*np.sqrt(50) + .1, abs=.01)
    np.testing.assert_allclose([rate, storage], [beta, fraction], atol=.001)


def test_doppler_broaden(iron):
    import json
    from decimal import Decimal as D, localcontext

    # Vogel et al. M3NT-18LA020201016, Eq. 21. Integrate the exponential series term by term.
    def effective(t, theta):
        pi = D("3.141592653589793238462643383279502884197169399375105820974944592")
        z = theta / t
        integral = pi**4 / 15
        q = (-z).exp()
        power = q
        n = 1
        while power > D("1e-56"):
            v = z * n
            integral -= power * (v**3 + 3*v**2 + 6*v + 6) / n**4
            n += 1
            power *= q
        return 3*theta/8 + 3*theta*integral/z**4

    lines = json.loads("[[1, 0.002, 100], [125, 3, 56], [0.0001, 0.0001, 100]]")
    with localcontext() as ctx:
        ctx.prec = 64
        for t in map(D, ["77", "150", "293.6", "600", "1100"]):
            for theta, excess in zip(map(D, [150, 250, 400]), [3.82, 10.55, 26.67]):
                te = effective(t, theta)
                if t == D("293.6"):
                    assert round(float(te-t), 2) == excess
                result = nr.analysis.sample_temperature(float(te), float(theta), lines)
                assert result.sample_k == pytest.approx(float(t), rel=2e-14)
                assert "much greater than one" in result.caution
                assert 0 < result.weak_binding_ratios[2] < 0.1
                k = D("8.617333262e-5")
                expected = [(D(str(w))/2 + (D(e)*k*te/D(m)).sqrt()) / (k*theta) for e, w, m in lines]
                np.testing.assert_allclose(result.weak_binding_ratios, list(map(float, expected)), rtol=2e-15)
    with pytest.raises(ValueError, match="3/8"):
        nr.analysis.sample_temperature(150., 400., lines)

    np.testing.assert_allclose(nr.doppler_broaden(E, iron, 0.), slbw(E), rtol=1e-6)


def test_forward_model(iron):
    with pytest.raises(ValueError, match="instrument response"):
        nr.analysis.predict(E, [(iron, .00015)], temperature_k=0.)
    with pytest.raises(ValueError, match="Gaussian resolution"):
        nr.forward_model(E, [(iron, .00015)], delta_e_us=.2)
    direct = nr.analysis.predict(E, [(iron, .00015)], temperature_k=0., resolution="none")
    assert direct.provenance.instrument == "None"
    assert direct.provenance.evaluations[0].evaluation.source == "Synthetic"
    assert direct.provenance.evaluations[0].evaluation.sha256 is None
    def predict(low, **response):
        return nr.analysis.predict(np.array([low, 5.2, 5.3]), [(iron, .00015)],
                                   temperature_k=0., **response).provenance.scattering_limit
    assert predict(5., resolution="none") is None
    with pytest.warns(UserWarning, match="At or below 1 eV"):
        assert predict(1., resolution="none").minimum_ev == 1.
    with pytest.warns(UserWarning, match="Bound-atom and coherent"):
        support = predict(5.01, flight_path_m=10., delta_t_us=1., delta_l_m=0.)
    assert 1. < support.minimum_ev < 5. and "§7.1" in support.warning
    np.testing.assert_array_equal(direct.predicted, nr.forward_model(E, [(iron, .00015)], temperature_k=0., resolution="none"))
    np.testing.assert_allclose(nr.forward_model(E, [(iron, .00015)], temperature_k=0., resolution="none"),
                               np.exp(-.00015 * slbw(E)), rtol=1e-6)

    energies = np.array([11.75, 12.5, 13.25])
    expected = np.exp(-.00015 * slbw(energies))
    for path, origin, missing in [(2., None, "t0_us"), (None, 2., "flight_path_m"),
                                  (2., 0., None), (1., None, None), (None, 0., None), (None, None, None)]:
        data = engine.Dataset.transmission(np.ones(3), np.ones(3), energies_ev=energies,
                                           flight_path_m=path, t0_us=origin)
        settings = engine.defaults.fit(data, [iron])
        settings.instrument = "None"
        settings.spectrum.temperature = engine.Param.fixed(0.)
        settings.spectrum.groups[0].density = engine.Param.fixed(.00015)
        np.testing.assert_allclose(engine.predict_bins(data, [iron], settings), expected, rtol=1e-6)
        if path is not None:
            settings.flight_path_m = engine.Param.fixed(path)
        if origin is not None:
            settings.time_zero_us = engine.Param.fixed(origin)
        if missing:
            with pytest.raises(nr.AnalysisError, match=f"Supply {missing}"):
                engine.predict_bins(data, [iron], settings)
        else:
            np.testing.assert_allclose(engine.predict_bins(data, [iron], settings), expected, rtol=1e-6)

    beam = np.full(3, 100.)
    fixed = engine.Param.fixed
    for path, origin in [(2., None), (None, 2.)]:
        data = engine.Dataset(beam, open_beam=beam, exposure_ratio=1., energy_edges_ev=[14., 13., 12., 11.],
                              flight_path_m=path, t0_us=origin)
        settings = engine.defaults.fit(data, [iron])
        settings.instrument = "None"
        settings.spectrum.temperature = fixed(0.)
        settings.spectrum.groups[0].density = fixed(0.)
        settings.spectrum.normalization = [fixed(1.), fixed(0.), fixed(0.)]
        np.testing.assert_allclose(engine.predict_bins(data, [iron], settings, beam), [beam, beam])
        settings.flight_path_m = fixed(path) if path is not None else None
        settings.time_zero_us = fixed(origin) if origin is not None else None
        np.testing.assert_allclose(engine.predict_bins(data, [iron], settings, beam), [beam, beam])


def test_beer_lambert():
    np.testing.assert_allclose(nr.beer_lambert(np.array([0., 2., 10.]), .1), np.exp([0., -.2, -1.]))


def test_resolution_broaden():
    np.testing.assert_array_equal(nr.resolution_broaden(E, np.array([2., 4., 8.]), 10., 0., 0.), [2, 4, 8])
    for energy in [-1., 0., np.nan, np.inf, -np.inf, 1., 2.]:
        with pytest.raises(ValueError) as exc:
            nr.resolution_broaden(np.array([energy, 1., 2.]), np.ones(3), 10., 1., 0.)
        message = ("energies must be sorted in strictly ascending order" if energy in (1., 2.)
                   else "energies must be finite and positive")
        assert str(exc.value) == message


@pytest.fixture
def tabulated(tmp_path):
    table = tmp_path / "delay.txt"
    table.write_text("triangular\n-----\n50.0 0\n-1 0\n0 1\n1 0\n\n100.0 0\n-1 0\n0 1\n1 0\n")
    return nr.load_resolution(str(table), 10.)


def test_load_resolution(tabulated, iron):
    observations = np.ones(3)
    dataset = engine.Dataset.transmission(observations, np.ones(3), energies_ev=E, flight_path_m=10.1, t0_us=0.)
    assert observations.flags.writeable and np.shares_memory(observations, dataset.values)
    settings = engine.defaults.fit(dataset, [iron])
    settings.instrument = engine.measured_response(tabulated)
    with pytest.raises(AttributeError, match="new Dataset"):
        dataset.geometry.flight_path_m = 10.
    with pytest.raises(AttributeError, match="new Dataset"):
        dataset.exposure_ratio = 5.
    for field in (dataset.values, dataset.sigma, dataset.axis.values, dataset.energies_ev):
        with pytest.raises(ValueError, match="read-only"):
            field.flat[0] = 1.
    with pytest.raises(nr.AnalysisError, match="dataset.*10.1.*resolution.*10.0"):
        engine.predict_bins(dataset, [iron], settings)

    rounded = engine.Dataset.transmission(np.ones(3), np.ones(3), energies_ev=E,
                                          flight_path_m=float(np.float32(10.1)), t0_us=1000.)
    settings.instrument = "None"
    settings.spectrum.temperature = engine.Param.fixed(0.)
    settings.flight_path_m = engine.Param.fixed(10.1)
    assert np.isfinite(engine.predict_bins(rounded, [iron], settings)).all()
    settings.time_zero_us = engine.Param.fixed(1000.0005)
    with pytest.raises(nr.AnalysisError, match="dataset time origin"):
        engine.predict_bins(rounded, [iron], settings)
    settings.time_zero_us = engine.Param.fixed(1000.)
    settings.flight_path_m = engine.Param.fixed(10.10002)
    with pytest.raises(nr.AnalysisError, match="dataset flight path"):
        engine.predict_bins(rounded, [iron], settings)

    assert tabulated.n_energies == 2
    assert tabulated.energy_range == pytest.approx([50., 100.])


def test_apply_resolution(tabulated):
    np.testing.assert_allclose(nr.apply_resolution(E, np.full(3, .75), tabulated), .75)


def _trace_contrast():
    tau = .00015 * slbw(E)
    return np.exp(-tau) * -np.expm1(-.01 * tau)


def test_trace_detectability(iron):
    with pytest.raises(ValueError, match="instrument response"):
        nr.analysis.detectability([(iron, .00015)], [("Fe-56", iron, 100.)], E)
    def detect(ppm, incident, threshold):
        return nr.analysis.detectability([(iron, .00015)], [("Fe-56", iron, ppm)], E,
                                         i0=incident, snr_threshold=threshold, resolution="none")

    for invalid in (-1., np.nan, np.inf):
        with pytest.raises(nr.AnalysisError, match="concentration"):
            detect(invalid, 1., 1.)
        with pytest.raises(nr.AnalysisError, match="threshold"):
            detect(1., 1., invalid)
    for invalid in (0., -1., np.nan, np.inf):
        with pytest.raises(nr.AnalysisError, match="Incident counts"):
            detect(1., invalid, 1.)
    for inputs in [(0., .9, 0.), (.09, .9, 10.1), (1_000_001., 1e12, .01)]:
        assert len(detect(*inputs)) == 1
    for n in (0, 1):
        with pytest.raises(nr.AnalysisError) as exc:
            nr.analysis.energy_grid(1., 100., n)
        assert str(exc.value) == "Enter at least two energy points."
    for low in [-1., 0., 2., 3., np.nan, np.inf, -np.inf]:
        with pytest.raises(nr.AnalysisError) as exc:
            nr.analysis.energy_grid(low, 2., 10)
        assert str(exc.value) == "Enter finite, positive energy limits in increasing order."
    for n in (2, 10, 99, 50_001):
        assert len(nr.analysis.energy_grid(1., 100., n)) == n

    report = nr.trace_detectability(iron, .00015, iron, 10000., E, 1e6, temperature_k=0., resolution="none")
    (_, direct), = nr.analysis.detectability([(iron, .00015)], [("Fe-56", iron, 10000.)],
                                             E, i0=1e6, temperature_k=0., resolution="none")
    np.testing.assert_array_equal(direct.delta_t_spectrum, report.delta_t_spectrum)
    assert direct.peak_snr == report.peak_snr
    np.testing.assert_allclose(report.delta_t_spectrum, _trace_contrast(), rtol=1e-6)


def test_trace_detectability_survey(iron):
    (name, report), = nr.trace_detectability_survey(iron, .00015, [iron], 10000., E, 1e6, temperature_k=0., resolution="none")
    assert name == "Fe-56"
    snr = _trace_contrast() / np.sqrt(np.exp(-.00015 * slbw(E)) / 1e6)
    assert report.peak_snr == pytest.approx(snr.max())


def test_load_tiff_stack():
    cube = nr.load_tiff_stack(str(DATA / "io/pages.tif"))
    np.testing.assert_array_equal(cube, np.arange(1, 13).reshape(2, 2, 3))


def test_load_tiff_folder():
    cube, info = nr.load_tiff_folder(str(DATA / "io/frames"), return_info=True)
    np.testing.assert_array_equal(cube, np.arange(1, 13).reshape(2, 2, 3))
    assert info["n_files"] == 2


def test_read_tof_sidecar(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("frame_start_s\n0.0001\n0.00014\n")
    np.testing.assert_allclose(nr.read_tof_sidecar(str(path), 2), [100., 140., 180.])


def test_require_matching_edges():
    assert nr.require_matching_edges([1., 3., 9.], [1., 3., 9.]) is None
    with pytest.raises(nr.EdgeMismatchError):
        nr.require_matching_edges([1., 3., 9.], [1., 4., 9.])


def test_normalize():
    import inspect
    assert inspect.signature(nr.normalize).parameters["dark_scales"].default == (1., 1.)
    sample = np.array([[[20., 40.]], [[60., 80.]]])
    beam = np.full_like(sample, 100.)
    with pytest.raises(nr.AnalysisError, match="proton charges"):
        nr.analysis.Dataset.counts(sample, beam, [1., 2., 3.], proton_charges="12")
    for invalid in (0., -1., np.nan):
        with pytest.raises(nr.AnalysisError, match="sample proton charge"):
            nr.normalize(sample, beam, invalid, 1.)
    for charges in [(.0009, 2.), (1., 1_000_001.), (2e12, 3e12)]:
        ratio = charges[0] / charges[1]
        measured, _ = nr.normalize(sample, beam, *charges)
        np.testing.assert_allclose(measured, sample / beam / ratio)
        pair = [np.array(charge) for charge in charges]
        data = nr.analysis.Dataset.counts(sample, beam, [1., 2., 3.], proton_charges=pair, detect_pixels=False)
        pair[0][...] = 0.
        assert data.proton_charges == charges and all(type(c) is float for c in data.proton_charges)
        pixel = nr.analysis.spectrum(data, nr.analysis.Selection.pixel(0, 0))
        assert pixel.exposure_source == "charges"
        np.testing.assert_allclose(pixel.values, sample[:, 0, 0] / 100 / ratio)
    transmission, sigma = nr.normalize(sample, beam, 4., 2.)
    np.testing.assert_allclose(transmission, sample / 200)
    np.testing.assert_allclose(sigma, np.sqrt(sample + sample**2 / 100) / 200)


@pytest.fixture
def pixels():
    cube = np.full((2, 8, 8), 10.)
    cube[:, 1, 2] = 0.
    cube[:, 3, 4] = 1e4
    return cube


def test_detect_dead_pixels(pixels):
    assert np.argwhere(nr.detect_dead_pixels(pixels)).tolist() == [[1, 2]]
    assert np.argwhere(nr.detect_dead_pixels_chunked([pixels, np.ones_like(pixels)])).tolist() == [[1, 2]]


def test_detect_hot_pixels(pixels):
    assert np.argwhere(nr.detect_hot_pixels(pixels)).tolist() == [[3, 4]]


def test_detect_bad_pixels(pixels):
    assert np.argwhere(nr.detect_bad_pixels(pixels)).tolist() == [[1, 2], [3, 4]]
