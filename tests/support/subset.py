import hashlib
import logging

import numpy as np
import pytest

import nereids as nr


def check_subset(folder, energies, data_dir, caplog):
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
        prediction = nr.analysis.predict(energies, groups=[(group, .1)], temperature_k=0., resolution="none")
        expected = np.exp(-.1 * (.05845 * 5 + .02119 * 11) / divisor)
        np.testing.assert_allclose(prediction.predicted, expected, rtol=1e-12)
        meta = prediction.provenance.groups[0].subset
        assert [m.isotope.a for m in prediction.provenance.evaluations] == [54, 57]
        assert len({m.evaluation.sha256 for m in prediction.provenance.evaluations}) == 2
        data = nr.analysis.Dataset.transmission([expected] * 3, [.01] * 3, energies_ev=energies)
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
        prediction = nr.analysis.predict(energies, groups=[(group, .1)], temperature_k=0., resolution="none")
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
        data = nr.analysis.Dataset.transmission([expected] * 3, [.01] * 3, energies_ev=energies)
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
        previous = len(caplog.records)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            limit = nr.analysis.fit(low, pixel, [group], settings).provenance.scattering_limit
        assert limit.minimum_ev == 1.
        assert caplog.record_tuples[previous:].count(("nereids", logging.WARNING, limit.warning)) == 1
        from _evaluations import check_support, check_windows, check_spread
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
        check_spread(alt, fit, row, data)
        line = (data_dir / "synthetic/mf3_mt91_decreasing.endf").read_text().splitlines()[:6]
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
        assert screen.independent_gaussian_union_bound == pytest.approx(6*np.exp(-2.),rel=1e-5)
        matches = nr.analysis.residual_coincidences(result, control_maxima=[0., 1., 3.])
        assert "47–50 eV" in " ".join(result.result_notes.details)
        loud = nr.analysis.Dataset.transmission(values, [.001] * 8, energies_ev=np.arange(47., 55.))
        notes = nr.analysis.fit(loud, pixel, [group], settings).result_notes
        assert notes.cautions[0].startswith("High χ²")
        assert "47–50 eV" in notes.cautions[1]
        assert not any("Data below model" in s for s in notes.details)
        assert any("independent Gaussian" in s and "cannot identify" in s for s in result.result_notes.details)
        assert any("50 eV (inside" in s for s in matches["result_notes"])
        assert matches["control_upper_rank"] == .5
        assert any(x["library"] == "JENDL-5" and x["energy_ev"] == 50.
                   and x["in_fit"] and x["width_ev"] == pytest.approx(.95) for x in matches["lines"])
        assert nr.analysis.residual_coincidences(result)["control_upper_rank"] is None
        gap = nr.analysis.Dataset.transmission(values, [.01] * 8, energies_ev=[10., 11., 12., 13., 43., 44., 45., 46.])
        assert nr.analysis.fit(gap, pixel, [group], settings).provenance.residual_screen.trials == 2
        strong = nr.analysis.Dataset.transmission(values, [.001] * 8, energies_ev=np.arange(47., 55.))
        bound = nr.analysis.fit(strong, pixel, [group], settings).provenance.residual_screen
        assert bound.independent_gaussian_union_bound == pytest.approx(6*np.exp(-0.5*bound.deficit.score**2), rel=1e-5, abs=0.)
        extreme = nr.analysis.Dataset.transmission(values, [.0001] * 8, energies_ev=np.arange(47., 55.))
        notes = nr.analysis.fit(extreme, pixel, [group], settings).result_notes
        assert any("below numerical precision" in s for s in notes.details)
        alt.write_bytes((folder / "Fe-57.endf").read_bytes())
        wrong = nr.analysis.compare_libraries(fit)["members"][0]
        assert not wrong["comparisons"] and "JENDL-5" in wrong["errors"][0]
        alt.unlink()
        settings.spectrum.groups[0].subset.retained_fraction = .9
        with pytest.raises(nr.AnalysisError):
            nr.analysis.fit(data, pixel, [group], settings)
