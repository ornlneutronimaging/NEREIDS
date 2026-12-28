"""Build analysis cases from detector arrays and workflow settings."""

import numpy as np

from nereids import analysis
from nereids.mcp.settings import inputs


def counts(mode, sample, beam, edges, isotopes=None, **fields):
    if isotopes is not None:
        fields["isotopes"] = isotopes
    return case(mode, "counts", sample, beam, edges, fields)


def transmission(mode, times, values, sigma, isotopes=None, **fields):
    if isotopes is not None:
        fields["isotopes"] = isotopes
    return case(mode, "transmission", values, sigma, times, fields)


def case(mode, path, values, other, axis, fields):
    progress = fields.pop("progress", None)
    data, selection, items, settings, calibration = inputs(mode, path, values, other, axis, fields)
    if mode == "calibrate":
        return data, selection, items, settings, progress
    return data, selection, items, settings, calibration, progress


def check_table_ranges(items, edges, options):
    import pytest
    def run(bins, flux, pulse=None, excluded=None):
        d, sel, iso, cfg, *rest = transmission(
            "fit", None, [.5]*3, [.001]*3, items, bin_edges_us=bins, incident_flux=flux, **options)
        if pulse:
            cfg.instrument = pulse
        if excluded:
            cfg.spectrum.excluded = excluded
        return analysis.fit(d, sel, iso, cfg, *rest).provenance.as_dict().get("warnings", [])
    short = [(98., 1.), (103., 2.)]
    with pytest.warns(UserWarning, match="98–103 µs.*Selected centres span 99–105 µs.*held at the end value") as notes:
        assert len(run(edges[::-1], short)) == 1
    assert len(notes) == 1
    values = np.full((3, 1, 1), .5)
    d, _, iso, cfg, *rest = transmission("map", None, values, values/100, items,
        bin_edges_us=edges, incident_flux=short, **options)
    empty = analysis.map(d, [[False]], iso, cfg, *rest)
    assert not empty.provenance.as_dict().get("warnings")
    assert not run(edges, short, excluded=[False, False, True])
    assert not run(edges, [(99., 1.), (101.5, 2.)], excluded=[False, False, True])
    single = {"Tabulated": dict(energies=[10.], kernels=[([-.2,0.,.2],[0.,1.,0.])],
        reference_ev=10., width=[analysis.Param.fixed(1.), analysis.Param.fixed(.2)])}
    assert not run(edges, None, single)
    assert not run(edges, [(99., 2.), (103., 2.)])
    assert not run(edges, list(zip((edges[:-1]+edges[1:])/2, [1., 2., 3.])))
    pulse = {"Measured": {"Tabulated": dict(energies=[40., 50.], kernels=[
        ([-h, 0., h], [0., 1., 0.]) for h in (.2, .4)])}}
    with pytest.warns(UserWarning, match="Beam spectrum.*Tabulated pulse covers 40–50 eV.*Selected bin edges span") as notes:
        assert len(run(edges, short, pulse)) == 1
    assert len(notes) == 1
    shape = [analysis.Param.fixed(x) for x in (1., 1., .6, 0., 0., 0.)]
    grid = {"Moderator": dict(shape=shape, energy_bounds=[40., 50.], grid_shape=[16, 100])}
    with pytest.warns(UserWarning, match="Moderator grid covers 40–50 eV"):
        assert len(run(edges, None, grid)) == 1
    shape[0] = analysis.Param.fixed(0.)
    assert not run(edges, None, grid)


def bins(edges, isotopes=None, beam=None, refinement_level=0, **fields):
    if isotopes is not None:
        fields["isotopes"] = isotopes
    if beam is None:
        fields["bin_edges_us"] = edges
        y = np.ones(len(edges) - 1)
        data, _, items, settings, cal = inputs("predict", "transmission", y, y, None, fields)
    else:
        y = np.zeros(len(edges) - 1, dtype=np.uint64)
        data, _, items, settings, cal = inputs("predict", "counts", y, y, edges, fields)
    return analysis.predict_bins(data, items, settings, beam, level=refinement_level, calibration=cal)


def check_ratio_warning(reference):
    import pytest
    items, t, y, _ = reference
    from scripts.reference_flight import energy_at
    for mode in ("fit", "map"):
        data = y if mode == "fit" else y[:, None, None]
        args = transmission(mode, t + 2, data, np.full_like(data, .001), items,
                            family="none", temperature_k=0., fix_densities=True,
                            t0_us=(2.01, 1.8, 2.2), flight_path_m=(10.001, 9.9, 10.1),
                            normalization=[1., 0., 0.], fit_energy_range=(45.66, 55.56),
                            excluded=(np.arange(t.size) == 3).tolist())
        report = analysis.fit(*args) if mode == "fit" else analysis.map(*args).pixel(0, 0, args[0])
        origin = estimate(report, "time origin").value
        length = estimate(report, "flight path").value
        np.testing.assert_allclose(report.energies_ev, energy_at(t + 2 - origin, length), rtol=1e-11)
        np.testing.assert_array_equal(np.flatnonzero(np.isnan(report.predicted)), [0, 3])
        assert abs(origin - 2) < 1e-5 and report.energies_ev[-1] < 45.66
        if mode == "fit":
            from pathlib import Path
            from tempfile import TemporaryDirectory
            from unittest.mock import patch
            from nereids.mcp import workflow
            with TemporaryDirectory() as directory, patch.object(
                    workflow, "_inputs", return_value=(args[:5], ["Fe-56"], "sample")):
                saved = workflow._process_single_spectrum(None, None, Path(directory))
                with np.load(saved["output_npz"]) as archive:
                    expected = report.energies_ev.copy()
                    expected[[0, 3]] = np.nan
                    np.testing.assert_allclose(archive["energies_ev"], expected)
                    np.testing.assert_allclose(saved["energy_range_ev"], [expected[-1], expected[1]])
    times, values = t[:4], y[:4]
    settings = dict(family="none", normalization=[1., 0., 0.], temperature_k=0., t0_us=0., flight_path_m=10.)
    def fit(sn):
        return analysis.fit(*transmission("fit", times, values, values/np.sqrt(sn), items, **settings))
    with pytest.warns(UserWarning, match="same counts") as messages:
        result = fit([1., 2., 4., 100.])
    assert len(messages)==1 and "about 3 effective counts per bin across 4" in result.provenance.warnings[0]
    assert not getattr(fit([1., 4., 9., 30.]).provenance, "warnings", None)
    cube = np.broadcast_to(values[:, None, None], (4, 1, 3)).copy()
    cube[0, 0, 0] += .03
    sigma = cube / np.sqrt([4., 4., 100.])
    sigma[0, 0, 1] = np.inf
    mask = np.zeros(cube.shape, bool)
    mask[1, 0, 1] = True
    with pytest.warns(UserWarning, match="1 pixel meets the low-count condition") as messages:
        result = analysis.map(*transmission("map", times, cube, sigma, items, **settings), excluded=mask)
    assert len(messages)==1 and result.fitted.all()
    for other, errors, axis in [(cube + .1, sigma, times), (cube, sigma * 2, times), (cube, sigma, times + 1.)]:
        changed = analysis.Dataset.transmission(other, errors, times_us=axis, t0_us=0., flight_path_m=10.)
        with pytest.raises(analysis.AnalysisError, match="original inputs"):
            result.pixel(0, 0, changed)
    for col in (2, 0):
        warnings = result.pixel(0, col).provenance.warnings
        assert len(warnings) == 1 and "cannot be checked" in warnings[0]
    geometry = dict(family="none", temperature_k=0., t0_us=(.02, -.3, .3), flight_path_m=10.)
    with pytest.warns(UserWarning, match="may bias the fit") as messages:
        cal = analysis.calibrate(*transmission("calibrate", t, y, y/2, items, **geometry))
    assert len(messages) == 1 and "effective counts" in cal.provenance.warnings[0]
    flat = np.broadcast_to([[[.5, 1., 9.]]], (len(t), 1, 3))
    errors = np.broadcast_to([[[1., 2., 1.]]], flat.shape)
    with pytest.warns(UserWarning, match="shared region") as messages:
        region = analysis.map(*transmission("map", t, flat, errors, [(items[0][0], 0.)], family="none",
            temperature_k=0., fix_densities=True, t0_us=0., flight_path_m=10.,
            normalization=[(1., 0., 10.), 0., 0.], region_mask=[[True, True, False]]))
    assert len(messages) == 1 and "may bias the fit" in region.region_fit.provenance.warnings[0]
    assert len(region.provenance.warnings) == 1 and "pixel" not in region.provenance.warnings[0]
    # Each pixel has two bins with four effective counts. The region has four such bins.
    values = np.full((4, 1, 2), .75)
    errors = np.full_like(values, .375)
    errors[::2, 0, 0] = errors[1::2, 0, 1] = np.inf
    opts = dict(settings, normalization=[(1., 0., 10.), 0., 0.], fix_densities=True)
    args = ("map", times, values, errors, [(items[0][0], 0.)])
    assert not analysis.map(*transmission(*args, **opts)).provenance.as_dict().get("warnings")
    with pytest.warns(UserWarning, match="shared region.*4 effective counts per bin across 4") as notes:
        region = analysis.map(*transmission(*args, region_mask=[[True, True]], **opts))
    assert len(notes) == 1 and region.fitted.all()


def estimate(report, name):
    return next(e for e in report.estimates if e.name == name)


def densities(report):
    return [e.value for e in report.estimates if e.name.startswith("density of ")]


def density_plane(report):
    return next(v.value for k, v in report.estimates.items() if k.startswith("density of "))


def error(report, col):
    try:
        report.pixel(0, col)
    except analysis.AnalysisError as exc:
        return str(exc)
    raise AssertionError("Expected a failed detector pixel")


def reference(report):
    return report.calibration, report


def check_shared_missing(values, errors, times, isotope, settings):
    import pytest
    values, errors = values.copy(), errors.copy()
    errors[0, 0, 0] = errors[2, 0, 1] = 0.
    original = settings.region_nuisance
    settings.region_nuisance = dict(included=analysis.Selection.map([[False, True, False]]).Map,
                                    normalization=True, background=False, temperature=False)
    for expected in (r"pixel \(0, 1\), bin 3", "All selected points are dead or excluded"):
        d = analysis.Dataset.transmission(values, errors, times_us=times, t0_us=0., flight_path_m=10.)
        with pytest.raises(analysis.AnalysisError, match=expected):
            analysis.map(d, [[True]*3], isotope, settings)
        values[:, 0, 1] = errors[:, 0, 1] = 0.
    settings.region_nuisance = original


def check_region_uncertainties(flat, errors, times, isotope, settings, mask, warning):
    import pytest
    from nereids import analysis as a
    roi = a.Selection.region([(0, 1, 0, 2)])
    gaps = flat[:3].copy()
    gaps[:, 0, :2] = [[.5, .5], [.5, .5], [1., np.nan]]
    data = a.Dataset.transmission(gaps, None, times_us=times[:3], unweighted=True, t0_us=0., flight_path_m=10.)
    shared = a.map(data, mask, isotope, settings).region_fit
    assert shared.estimates[2].value == pytest.approx(2 / 3)
    weights = errors.copy()
    weights[:4, 0, 1] = [0., -.1, np.nan, -np.inf]
    bad = a.Dataset.transmission(flat, weights, times_us=times, t0_us=0., flight_path_m=10.)
    partial = a.map(bad, mask, isotope, settings)
    assert partial.status_counts.fitted == 2 and partial.region_fit.estimates[2].value == pytest.approx(.5)
    check_shared_missing(flat, errors, times, isotope, settings)
    with pytest.raises(a.AnalysisError, match="4 invalid points"):
        partial.pixel(0, 1)
    for outside in (False, True):
        with pytest.raises(a.AnalysisError, match="No usable pixel remains.*4 invalid points"):
            a.map(bad, [[False, True, outside]], isotope, settings)
    values, weights = flat.copy(), errors.copy()
    values[1:4, 0, 1], weights[1:4, 0, 1] = [np.nan, 0., 0.], [np.nan, 0., np.nan]
    values[6, 0, 2] = np.nan
    missing = a.Dataset.transmission(values, weights, times_us=times, t0_us=0., flight_path_m=10.)
    assert a.spectrum(missing, roi).values[1] == .5
    mapped = a.map(missing, mask, isotope, settings)
    assert "Omitted 4 missing transmission values" in mapped.region_warning
    assert "Omitted 3 missing transmission values" in mapped.region_fit.region_warning
    assert mapped.pixel(0, 0).region_warning is None
    assert mapped.pixel(0, 0, missing).region_warning is None
    assert mapped.pixel(0, 1, missing).region_warning.startswith("Omitted 3 missing transmission values.")
    assert mapped.pixel(0, 1).region_warning is None
    assert mapped.pixel(0, 1).dropped_bins == 3
    assert np.isnan(mapped.pixel(0, 1).predicted[1:4]).all()
    values[4:6, 0, 1] = [np.inf, -np.inf]
    infinite = a.Dataset.transmission(values, weights, times_us=times, t0_us=0., flight_path_m=10.)
    assert a.map(infinite, mask, isotope, settings).status_counts.fitted == 2
    preview = a.spectrum(infinite, roi)
    assert "2 invalid points" in preview.region_warning and "finite" in preview.region_warning
    np.testing.assert_array_equal(np.flatnonzero(np.isnan(preview.values)), [4, 5])
    ratios = a.Dataset.transmission(flat, errors, times_us=times, t0_us=0., flight_path_m=10.)
    settings.region_nuisance = None
    independent = a.map(missing, mask, isotope, settings)
    assert independent.region_warning.startswith("Omitted 4 missing transmission values.")
    np.testing.assert_array_equal(independent.dropped_bins, [[0, 3, 1]])
    for selection in (roi, a.Selection.pixel(0, 1)):
        with pytest.raises(a.AnalysisError, match=r"4 invalid points.*pixel \(0, 1\), bin 1"):
            a.fit(bad, selection, isotope, settings)
    assert a.spectrum(ratios, roi).region_warning == warning
    assert a.fit(ratios, roi, isotope, settings).region_warning == warning
    assert a.spectrum(ratios, a.Selection.pixel(0, 0)).region_warning is None


def check_paired_replay(data, settings, isotope, mask, times, sample, beam, partial):
    import pytest
    beam = beam.copy()
    beam[3, 0, 2] = 0.
    paired = analysis.Dataset(sample, open_beam=beam, times_us=times, exposure_ratio=2.,
                              t0_us=0., flight_path_m=10., detect_pixels=False)
    mapped = analysis.map(paired, mask, isotope, settings)
    replay = mapped.pixel(0, 2)
    assert np.isnan(replay.predicted[3])
    masked = analysis.map(paired, [[True, True, False]], isotope, settings)
    with pytest.raises(analysis.AnalysisError, match="masked"):
        masked.pixel(0, 2, analysis.Dataset(sample, open_beam=beam, times_us=times, exposure_ratio=3.,
                                            t0_us=0., flight_path_m=10., detect_pixels=False))
    np.testing.assert_equal(replay.predicted, mapped.pixel(0, 2, paired).predicted)
    with pytest.raises(analysis.AnalysisError, match="positive infinity"):
        partial.pixel(0, 1, data)
