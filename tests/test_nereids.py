import copy
import os
import hashlib
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

import nereids as nr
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
        nr.load_endf(26, 60)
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
            inventory = fit.provenance.first_collision
            assert inventory.max_elastic_share is None and len(inventory.bins) == 3
            assert inventory.removed == [0.] * 3 and inventory.direct == [1.] * 3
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
        transmission = nr.predict_binned_transmission(edges, **options)
        counts = nr.predict_counts(edges, [100.] * 3, c=1., **options)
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
        from _evaluations import check_support, check_windows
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
        pair, = member["comparisons"]
        assert pair["cold_peaks"] is pair["cold_wings"] is None
        diff = pair["doppler_at_centres"]
        assert diff["points"] == 3 and diff["total"]["second_minus_first_b"] == 4.
        assert diff["capture"]["absolute_difference_b"] == 0.
        line = (DATA / "synthetic/mf3_mt91_decreasing.endf").read_text().splitlines()[:6]
        alt.write_text("\n".join(line).replace("7.217800+4", "2.605400+4"))
        check_windows(folder / "Fe-54.endf", alt, group, fit, expected)
        sample = nr.analysis.compare_libraries(fit)["members"][0]["comparisons"][0]
        assert sample["cold_peaks"]["total"]["energy_ev"] == 50.
        assert sample["cold_wings"]["points"] == 4
        assert abs(sample["cold_wings"]["capture"]["energy_ev"] - 50.) == pytest.approx(.475)
        values = expected + np.repeat([-.01, .01], 4)
        scan = nr.analysis.Dataset.transmission(values, [.01] * 8, energies_ev=np.arange(47., 55.))
        result = nr.analysis.fit(scan, pixel, [group], settings)
        screen = result.provenance.residual_screen
        assert screen.trials == 6 and "unassessed" in screen.status
        assert screen.deficit.bins == 4 and screen.deficit.score == pytest.approx(2., abs=1e-5)
        np.testing.assert_allclose(screen.deficit.interval_ev, [47., 50.])
        assert screen.linear_gaussian_union_bound == 1.
        matches = nr.analysis.residual_coincidences(result, control_maxima=[0., 1., 3.])
        assert matches["control_upper_rank"] == .5
        assert any(x["library"] == "JENDL-5" and x["energy_ev"] == 50.
                   and x["in_fit"] and x["width_ev"] == pytest.approx(.95) for x in matches["lines"])
        assert nr.analysis.residual_coincidences(result)["control_upper_rank"] is None
        gap = nr.analysis.Dataset.transmission(values, [.01] * 8, energies_ev=[10., 11., 12., 13., 43., 44., 45., 46.])
        assert nr.analysis.fit(gap, pixel, [group], settings).provenance.residual_screen.trials == 2
        strong = nr.analysis.Dataset.transmission(values, [.001] * 8, energies_ev=np.arange(47., 55.))
        bound = nr.analysis.fit(strong, pixel, [group], settings).provenance.residual_screen
        assert bound.linear_gaussian_union_bound == pytest.approx(6*np.exp(-25.), rel=1e-5, abs=1e-18)
        alt.write_bytes((folder / "Fe-57.endf").read_bytes())
        wrong = nr.analysis.compare_libraries(fit)["members"][0]
        assert not wrong["comparisons"] and "JENDL-5" in wrong["errors"][0]
        alt.unlink()
        settings.spectrum.groups[0].subset.retained_fraction = .9
        with pytest.raises(nr.AnalysisError):
            nr.analysis.fit(data, pixel, [group], settings)


def test_cross_sections(iron):
    with pytest.warns(UserWarning, match="At or below 1 eV"):
        xs = nr.cross_sections(np.array([.9]), iron)
    assert xs["total"].provenance["scattering_limit"]["minimum_ev"] == .9
    np.testing.assert_allclose(nr.cross_sections(E, iron)["total"], slbw(E), rtol=1e-6)


def _moderator_counts(slope, intercept, beta, fraction, *, edges=None, rate=1e5, levels=None):
    if edges is None:
        edges = 16 * 10.22 + 1.5 * np.arange(-4, 6)
    flight = np.arange(.0025, edges[-1], .005)
    flight = flight[flight > 16e6 / 299_792_458]
    energy = energy_at(flight, 16.)
    alpha = slope * np.sqrt(energy.clip(max=1000)) + intercept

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
    fit = nr.fit_counts(sample, opened, *args, background=background, **options)
    i = fit.roles.index("background coefficient 1")
    assert abs(fit.densities[0] - density) < 2 * fit.uncertainties[0]
    assert abs(fit.background[0] - floor) < 2 * np.sqrt(fit.covariance[i][i])
    assert fit.degrees_of_freedom == 22
    mapped = nr.map_counts(sample[:, None, None], opened[:, None, None], *args,
                           background=background, keep_map_spectra=True, **options)
    np.testing.assert_allclose(mapped.background_maps[:, 0, 0], fit.background)
    np.testing.assert_allclose(mapped.fits[0, 0].expected_sample, fit.expected_sample)
    cal, stats = nr.calibrate_counts(sample, opened, edges, [(iron, density)], background=background,
                                     **(options | dict(t0_us=(.01, -.2, .2))))
    assert abs(cal.t0_us) < 3 * np.sqrt(cal.covariance[0][0])
    assert stats["degrees_of_freedom"] == 22
    root = np.sqrt(energy_at(t, 10.))
    additive = floor + .02 / root + .003 * root + .04 * np.exp(-.8 / root)
    _, predicted = nr.predict_counts(edges, beam, [(iron, density)], background=[floor, .02, .003, .04, .8],
                                     normalization=[.93, 0., 0.], sample_background_shape=np.ones(24),
                                     sample_background_scale=17., **options)
    np.testing.assert_allclose(predicted, c * beam * (.93 * bare + additive.mean(axis=1)) + 17., rtol=1.e-6)


@pytest.mark.skipif(os.getenv("NEREIDS_DENSITY_BIAS") != "1",
                    reason="slow: 10000 paired Poisson pixels per spectral grid on both fit paths")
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
                    result = nr.map_counts(sample, opened, edges, c=1., **options, **bounds)
                else:
                    result = nr.map_transmission(None, ratio, sigma, bin_edges_us=edges, **options, **bounds)
                assert result.n_converged == result.n_total == 10000
                estimates.append(result.density_maps[0])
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
    levels = [(47., .5, .12, .40), (53., .5, .10, .35)]
    material = nr.create_resonance_data(26, 56, 55., 1e-5, levels, formalism="slbw")
    edges, sample, beam = _moderator_counts(
        .48, .27, .1, .13, edges=np.linspace(150., 178., 13), rate=5e8*12/28, levels=levels)
    isotopes = [(material, .00015)]
    cal, stats = nr.calibrate_counts(
        sample, beam, edges, isotopes, c=1., temperature_k=0., t0_us=(.9893, -4., 4.),
        flight_path_m=(15.9153, 15., 17.), family="gaussian",
        shape=[(.005, 0., 4.), 0., (.868, 0., 10.)], normalization=[(1., .8, 1.2), 0., 0.])
    t0, path, width, decay = cal.as_dict()["values"]
    assert width == 0. and stats["degrees_of_freedom"] == 7

    def ratio(length):
        _, y = nr.predict_counts(
            edges, np.ones(12), isotopes, c=1., fix_densities=True, temperature_k=0., t0_us=t0,
            flight_path_m=length, delta_e_us=decay, extend_flux_nearest=True, incident_flux=list(zip(
                (edges[:-1] + edges[1:])/2, beam / np.diff(edges))))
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
    assert stats["deviance"] == pytest.approx(deviance, abs=1e-5)


def test_counts_moderator_probe_at_rate_boundary(iron):
    boundary = -.48 * np.sqrt(.001)
    b = boundary + 1e-6
    truth = b + .0001
    edges, sample, beam = _moderator_counts(.48, truth, .1, .13)

    def fit(initial, upper, low=.001, lower=-.1, iterations=5):
        return nr.calibrate_counts(
            sample, beam, edges, [(iron, .00015)], c=1., temperature_k=0., t0_us=0., flight_path_m=16.,
            family="moderator", extend_response_nearest=True, shape=(.48, (initial, lower, upper), .1, .13, 0., 0.),
            grid=(low, 1000., 4, 32), normalization=[1., 0., 0.], max_iter=iterations)

    cal, stats = fit(b, .2)
    assert cal.as_dict()["values"] == pytest.approx([truth], abs=.00003)
    assert stats["deviance"] < .001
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
    cal, stats = nr.calibrate_transmission(
        None, sample/beam, sigma, [(iron, .00015)], bin_edges_us=edges, temperature_k=0.,
        t0_us=0., flight_path_m=16., family="moderator", extend_response_nearest=True, shape=(.48, .27, .1, .13, 0., 0.),
        grid=(.001, 1000., 4, 32))
    t0, path, slope, intercept, rate, storage, *_ = cal.as_dict()["values"]
    assert stats["chi_square"] < .001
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
    plain = direct.predicted
    broad = nr.forward_model(E, [(iron, .00015)], temperature_k=0., flight_path_m=25.,
                             delta_l_m=.01, delta_t_us=.5)
    assert broad.provenance != plain.provenance
    for saved in (pickle.loads(pickle.dumps(broad)), copy.copy(broad), copy.deepcopy(broad),
                  np.copy(broad), broad.copy(), np.reshape(broad, (1, 3)).ravel(), np.asanyarray(broad[:])):
        assert saved.provenance == broad.provenance
        np.testing.assert_array_equal(saved, broad)
    for combined in (plain - broad, np.add(broad, plain), np.stack([plain, broad]),
                     np.concatenate([broad, plain]), np.where(E < 50., plain, broad),
                     broad[:, None].dot(plain[None, :])):
        assert type(combined) is np.ndarray
    np.testing.assert_array_equal(plain - broad, np.asarray(plain) - np.asarray(broad))
    output = broad.copy()
    view = output[:]
    np.subtract(broad, plain, out=view)
    assert view.provenance is output.provenance is None
    assert broad.provenance["instrument"] != "None"
    np.testing.assert_array_equal(direct.predicted, nr.forward_model(E, [(iron, .00015)], temperature_k=0., resolution="none"))
    np.testing.assert_allclose(nr.forward_model(E, [(iron, .00015)], temperature_k=0., resolution="none"),
                               np.exp(-.00015 * slbw(E)), rtol=1e-6)


def test_beer_lambert():
    np.testing.assert_allclose(nr.beer_lambert(np.array([0., 2., 10.]), .1), np.exp([0., -.2, -1.]))


def test_resolution_broaden():
    args = E, np.array([2., 4., 8.]), 10., 0., 0.
    with pytest.raises(TypeError, match="ends"):
        nr.resolution_broaden(*args)
    identity = nr.resolution_broaden(*args, ends="supported")
    np.testing.assert_array_equal(identity, [2, 4, 8])
    assert identity.provenance == {"ends": "supported", "unsupported_points": 0, "extensions": []}
    energy = np.array([nr.tof_to_energy(t, 10.) for t in np.linspace(120., 80., 161)])
    data = np.linspace(.1, .9, len(energy))
    supported = nr.resolution_broaden(energy, data, 10., 1., 0., ends="supported")
    nearest = nr.resolution_broaden(energy, data, 10., 1., 0., ends="nearest")
    used = np.isfinite(supported)
    assert not used[0] and used[80] and not used[-1]
    assert supported.provenance["unsupported_points"] == np.count_nonzero(~used)
    assert supported.provenance["extensions"] == []
    left, right = nearest.provenance["extensions"]
    assert left["start"] < left["end"] == energy[0]
    assert right["end"] > right["start"] == energy[-1]
    assert np.isfinite(nearest).all()
    np.testing.assert_array_equal(supported[used], nearest[used])


@pytest.fixture
def tabulated(tmp_path):
    table = tmp_path / "delay.txt"
    table.write_text("triangular\n-----\n50.0 0\n-1 0\n0 1\n1 0\n\n100.0 0\n-1 0\n0 1\n1 0\n")
    return nr.load_resolution(str(table), 10., extend_response_nearest=True)


def test_load_resolution(tabulated):
    assert tabulated.n_energies == 2
    assert tabulated.energy_range == pytest.approx([50., 100.])


def test_apply_resolution(tabulated):
    args = E, np.full(3, .75), tabulated
    with pytest.raises(TypeError, match="ends"):
        nr.apply_resolution(*args)
    with pytest.raises(ValueError, match="nearest"):
        nr.apply_resolution(*args, ends="zero")
    nearest = nr.apply_resolution(*args, ends="nearest")
    np.testing.assert_allclose(nearest, .75)
    tables = {s["table"] for s in nearest.provenance["extensions"]}
    assert tables == {"tabulated response", "sampled spectrum"}
    supported = nr.apply_resolution(*args, ends="supported")
    assert np.isnan(supported[[0, -1]]).all()
    assert all(s["table"] != "sampled spectrum" for s in supported.provenance["extensions"])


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
        with pytest.raises(nr.AnalysisError, match="at least two"):
            nr.analysis.energy_grid(1., 100., n)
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
    for invalid in (0., -1., np.nan):
        with pytest.raises(nr.AnalysisError, match="sample proton charge"):
            nr.normalize(sample, beam, invalid, 1.)
    for charges in [(.0009, 2.), (1., 1_000_001.), (2e12, 3e12)]:
        ratio = charges[0] / charges[1]
        measured, _ = nr.normalize(sample, beam, *charges)
        np.testing.assert_allclose(measured, sample / beam / ratio)
        data = nr.analysis.Dataset.counts(sample, beam, [1., 2., 3.], proton_charges=charges,
                                          detect_pixels=False)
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


def test_detect_dead_pixels_chunked(pixels):
    assert np.argwhere(nr.detect_dead_pixels_chunked([pixels, np.ones_like(pixels)])).tolist() == [[1, 2]]


def test_detect_hot_pixels(pixels):
    assert np.argwhere(nr.detect_hot_pixels(pixels)).tolist() == [[3, 4]]


def test_detect_bad_pixels(pixels):
    assert np.argwhere(nr.detect_bad_pixels(pixels)).tolist() == [[1, 2], [3, 4]]


def test_probe_nexus():
    meta = nr.probe_nexus(str(DATA / "io/angles.h5"))
    assert meta.has_histogram and list(meta.histogram_shape) == [2, 2, 2, 2]


def test_load_nexus_histogram(tmp_path):
    data = nr.load_nexus_histogram(str(DATA / "io/angles.h5"), "select", 1)
    np.testing.assert_array_equal(data.counts, np.arange(9, 17).reshape(2, 2, 2).transpose(2, 0, 1))
    np.testing.assert_array_equal(data.tof_edges_us, [1., 3., 9.])
    assert data.flight_path_m == 20.

    import h5py
    path = tmp_path / "centers.h5"
    with h5py.File(path, "w") as f:
        h = f.create_group("entry/histogram")
        h["counts"] = np.ones((1, 1, 1, 2))
        h["time_of_flight"] = [1000., 3000.]
    with pytest.raises(ValueError, match="Missing NeXus time units"):
        nr.load_nexus_histogram(str(path))
    assert nr.probe_nexus(str(path)).has_histogram
    for units in ("", "  "):
        with h5py.File(path, "r+") as f:
            f["entry/histogram/time_of_flight"].attrs["units"] = units
        with pytest.raises(ValueError, match="Missing NeXus time units"):
            nr.load_nexus_histogram(str(path))
        nr.load_nexus_histogram(str(path), tof_unit="ns")
    with h5py.File(path, "r+") as f:
        f["entry/histogram/time_of_flight"].attrs["units"] = "nanoseconds"
    with pytest.raises(ValueError, match="conflicts"):
        nr.load_nexus_histogram(str(path), tof_unit="us")
    with pytest.raises(ValueError, match="Supplied"):
        nr.load_nexus_histogram(str(path), tof_unit="foo")
    data = nr.load_nexus_histogram(str(path), tof_unit="ns")
    assert data.tof_axis_kind == "centers"
    assert data.tof_edges_us is None
    np.testing.assert_array_equal(data.tof_centers_us, [1., 3.])
    missing = str(tmp_path / "absent.h5")
    for load, args in [(nr.probe_nexus, ()), (nr.load_nexus_histogram, ()),
                       (nr.load_nexus_events, (2, 1., 3., 1, 2)),
                       (nr.load_nexus_bank_spectrum, ("monitor", 2, 1., 3.))]:
        with pytest.raises(FileNotFoundError):
            load(missing, *args)


@pytest.fixture
def events():
    return str(DATA / "io/events.h5")


def test_load_nexus_events(events):
    with pytest.raises(ValueError, match="Missing NeXus time units"):
        nr.load_nexus_events(events, 2, 1., 3., 1, 2)
    with pytest.raises(ValueError, match="Supplied"):
        nr.load_nexus_events(events, 2, 1., 3., 1, 2, tof_unit="foo")
    data = nr.load_nexus_events(events, 2, 1., 3., 1, 2, tof_unit="ns")
    np.testing.assert_array_equal(data.counts, [[[1, 0]], [[0, 2]]])
    np.testing.assert_array_equal(data.tof_edges_us, [1., 2., 3.])


def test_load_nexus_bank_spectrum(events):
    data = nr.load_nexus_bank_spectrum(events, "monitor", 2, 1., 3., [(0., 1.), (2., 3.)])
    np.testing.assert_array_equal(data.counts, [1, 1])
    assert (data.pulses_total, data.pulses_kept) == (3, 2)


def test_read_run_log(events):
    log = nr.read_run_log(events, "pause")
    np.testing.assert_array_equal(log.times, [0., 1., 2.])
    np.testing.assert_array_equal(log.values, [0., 1., 0.])


def test_run_health(events):
    assert nr.run_health(events).pause_fraction == pytest.approx(1 / 3)


def test_intervals_where():
    assert nr.intervals_where([0., 1., 2.], [0., 1., 0.], 3., min_value=1.) == [(1., 2.)]


def test_intervals_intersect():
    assert nr.intervals_intersect([(0., 2.), (4., 5.)], [(1., 4.)]) == [(1., 2.)]




def test_readers_release_gil(events):
    import sys
    import threading
    import time

    calls = [lambda: nr.nereids._read_tiff(str(DATA / "io/pages.tif"), None, True, "allow"),
             lambda: nr.load_nexus_histogram(str(DATA / "io/angles.h5"), "sum"),
             lambda: nr.load_nexus_events(events, 2, 1., 3., 1, 2, tof_unit="ns"),
             lambda: nr.probe_nexus(events),
             lambda: nr.read_run_log(events, "pause"),
             lambda: nr.load_nexus_bank_spectrum(events, "monitor", 2, 1., 3.)]
    previous = sys.getswitchinterval()
    try:
        sys.setswitchinterval(10.)
        for read in calls:
            ready, start, ran = (threading.Event() for _ in range(3))
            def witness():
                ready.set()
                start.wait()
                ran.set()
            thread = threading.Thread(target=witness)
            thread.start()
            ready.wait()
            start.set()
            deadline = time.monotonic() + .2
            while not ran.is_set() and time.monotonic() < deadline:
                read()
            observed = ran.is_set()
            thread.join()
            assert observed
    finally:
        sys.setswitchinterval(previous)
