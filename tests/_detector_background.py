from pathlib import Path

import numpy as np
import pytest

import nereids
from nereids import analysis as a
from scripts.reference_flight import energy_at

GEOMETRY = dict(flight_path_m=10., t0_us=2.)
MODEL = dict(pixel_pitch_mm=1., depth_mm=4., energy_exponent=.25, margin=(1, 2))
STRENGTH = .32
RATIO = 1.5


def _return(image, edges):
    t = (edges[:-1] + edges[1:]) / 2 - 2.
    widths = np.diff(edges)
    rates = np.pad(image / widths[:, None, None], ((0, 0), (1, 1), (2, 2)), mode="edge")
    result = np.zeros_like(image, dtype=float)
    for y, x in np.ndindex(image.shape[1:]):
        for j, k in np.ndindex(rates.shape[1:]):
            r2 = 16 + (j - 1 - y)**2 + (k - 2 - x)**2
            earlier = t * 10000 / (10004 + np.sqrt(r2))
            result[:, y, x] += np.interp(earlier, t, rates[:, j, k]) / r2
    factor = STRENGTH * widths * (energy_at(t, 10.) / 20)**.25 / (4 * np.pi)
    return result * factor[:, None, None]


def check_templates():
    _empty_area_support()
    page = Path(__file__).resolve().parents[1] / "docs/guide/src/python-api.md"
    section = page.read_text().split("### Estimate detector background from images")[1]
    example = {}
    exec(section.split("```python\n")[1].split("```")[0], example)
    for name in ("cal_settings", "settings"):
        assert example[name].background_shapes == example["bg"].background_shapes
    edges = np.linspace(99., 109., 41)
    edges[1::2] += .03
    empty = np.ones((3, 4), bool)
    empty[1, 1:3] = False
    foil = ~empty
    beam = np.full((40, 3, 4), 100_000_000, dtype=np.int64)
    beam[9:12] //= 2
    beam[:, 0] //= 2
    _series(beam, edges, empty)
    isotope = nereids.create_resonance_data(26, 56, 55., 1e-5, [(50., .5, .15, .8)], formalism="slbw")
    groups = [(isotope, .00012)]

    def pair(sample):
        return a.Dataset.counts(sample, beam, edges, exposure_ratio=RATIO, detect_pixels=False, **GEOMETRY)

    settings = a.defaults.fit(pair(beam), groups)
    settings.instrument = "None"
    spec = settings.spectrum
    spec.groups[0].density = a.Param.fixed(.00012)
    spec.normalization[0] = a.Param.fixed(1.)
    spec.temperature = a.Param.fixed(350.)
    bo = _return(beam, edges)
    direct = beam - bo
    primary = a.predict_bins(pair(beam), groups, settings, direct[:, foil].mean(axis=1))[1]
    sample = RATIO * beam
    for _ in range(8):
        bs = _return(sample, edges)
        sample[:, foil] = primary[:, None] + bs[:, foil]
    sample[:, empty] = (RATIO * direct + bs)[:, empty]
    data = np.rint(sample)
    result = a.detector_background(data, beam, edges, RATIO, empty, foil, **MODEL, **GEOMETRY)
    assert result.empty_pixels == empty.sum()
    assert result.strength == pytest.approx(STRENGTH, abs=.001)
    assert result.level == pytest.approx(1., abs=1e-5)
    assert 0 < result.standard_error < .01
    assert result.degrees_of_freedom == 37 and 0 <= result.chi_square < 1
    repeated = a.detector_background(np.stack([data, data]), [beam, beam], edges, RATIO,
                                     empty, foil, **MODEL, **GEOMETRY)
    assert repeated.strength == pytest.approx(result.strength)
    assert repeated.standard_error == pytest.approx(result.standard_error / np.sqrt(2))
    reference = np.array([b[:, foil].mean(axis=1) for b in (bo, bs)])
    measured = np.array(result.background_shapes)
    assert np.max(abs(measured - reference) / beam[:, 1, 1]) < .001
    settings.background_shapes = result.background_shapes
    spec.temperature = a.Param.free(300., 100., 600.)
    fit = a.fit(pair(data), a.Selection.region([(1, 2, 1, 3)]), groups, settings)
    assert fit.estimates[1].value == pytest.approx(350., abs=1.)

    def expand(x):
        return x.repeat(8, axis=-1).repeat(8, axis=-2)

    pixels = a.detector_background(expand(data / 64), expand(beam / 64), edges, RATIO,
                                   expand(empty), expand(foil), **GEOMETRY,
                                   **dict(MODEL, pixel_pitch_mm=.125, margin=(8, 16)))
    assert pixels.empty_pixels == 64 * result.empty_pixels
    assert np.max(abs(64 * np.array(pixels.background_shapes) - measured) / beam[:, 1, 1]) < .001
    beam[:, 0, 0] = beam[:, 1, 1] = 0
    beam[0, 1, 2] = 0
    with pytest.raises(a.AnalysisError, match="2 masked or without open counts"):
        a.detector_background(data, beam, edges, RATIO, empty, foil, **MODEL, **GEOMETRY)


def _series(beam, edges, empty):
    rng = np.random.default_rng(42)
    ratios = [.9, 1.5, 2.]
    samples, opens, shapes = [], [], []
    design = np.zeros((3, 40, 7))
    observed = np.empty((3, 40))
    separate = 0.
    time = (edges[1:] + edges[:-1]) / 2
    for i, c in enumerate(ratios):
        o = beam * (i + 1)
        s = c * o
        start = 5 + 10 * i
        s[start:start + 6, ~empty] *= .2 + .15 * i
        ho, hs = _return(o, edges), _return(s, edges)
        shapes.append([h[:, ~empty].mean(axis=1) for h in (ho, hs)])
        x = (hs / c - ho)[:, empty].sum(axis=1) / o[:, empty].sum(axis=1) / STRENGTH
        noise = rng.normal(0., (i + 1) * .00002, len(x))
        noise[start:start + 6] += (i - 1) * .00006
        y = 1 + (i - 1) * .001 * (time - 103) + STRENGTH * x + noise
        s[:, empty] *= y[:, None]
        samples.append(s)
        opens.append(o)
        w = 1 / (y**2 * (1 / s[:, empty].sum(axis=1) + 1 / o[:, empty].sum(axis=1)))
        columns = np.column_stack((x, np.ones_like(x), time - np.average(time, weights=w)))
        a_i = columns * np.sqrt(w[:, None])
        design[i, :, 0] = a_i[:, 0]
        design[i, :, 1 + 2 * i:3 + 2 * i] = a_i[:, 1:]
        observed[i] = y * np.sqrt(w)
        separate += np.linalg.lstsq(a_i, observed[i], rcond=None)[1].item()

    a_all = design.reshape(-1, 7)
    fit, residuals, *_ = np.linalg.lstsq(a_all, observed.ravel(), rcond=None)
    chi = residuals.item()
    between = (chi - separate) / 2
    assert between > max(1, chi / 113)
    error = np.sqrt(between * np.linalg.inv(a_all.T @ a_all)[0, 0])
    result = a.detector_background(samples, opens, edges, ratios, empty, ~empty, **MODEL, **GEOMETRY)
    repeated = a.detector_background(samples, opens, edges, ratios, [empty]*3, [~empty]*3, **MODEL, **GEOMETRY)
    assert result.as_dict() == repeated.as_dict()
    assert result.empty_counts == [empty.sum()] * 3
    slopes = [np.linalg.lstsq(x[:, [0, 2*i+1, 2*i+2]], y, rcond=None)[0][0]
              for i, (x, y) in enumerate(zip(design, observed))]
    np.testing.assert_allclose(result.strengths, slopes, atol=1e-6)
    moved = [empty, np.roll(empty, 1, axis=1), empty.copy()]
    moved[-1][0, 0] = False
    foil = [~mask for mask in moved]
    shifted = a.detector_background(samples, opens, edges, ratios, moved, foil, **MODEL, **GEOMETRY)
    assert shifted.empty_counts == [10, 10, 9]
    for i in range(3):
        one = a.detector_background(samples[i], opens[i], edges, ratios[i], moved[i], foil[i], **MODEL, **GEOMETRY)
        assert shifted.strengths[i] == pytest.approx(one.strength)
        np.testing.assert_allclose(np.array(shifted.background_shapes[i]) * one.strength,
                                   np.array(one.background_shapes) * shifted.strength)
    with pytest.raises(a.AnalysisError, match="Pair 3 has 1"):
        a.detector_background(samples, opens, edges, ratios, [*moved[:2], empty], foil, **MODEL, **GEOMETRY)
    with pytest.raises(a.AnalysisError, match="one per"):
        a.detector_background(samples, opens, edges, ratios, moved[:2], foil, **MODEL, **GEOMETRY)
    assert result.strength == pytest.approx(STRENGTH, abs=.005)
    assert result.strength == pytest.approx(fit[0], abs=1e-6)
    assert result.level == pytest.approx(fit[1::2])
    assert result.degrees_of_freedom == 113
    assert result.chi_square == pytest.approx(chi, rel=1e-4)
    assert result.standard_error == pytest.approx(error, rel=1e-4)
    reference = np.array(shapes) * fit[0] / STRENGTH
    assert np.max(abs(np.array(result.background_shapes) - reference) / beam[:, 1, 1]) < .001
    with pytest.raises(a.AnalysisError, match="matching"):
        a.detector_background(samples, opens[:-1], edges, ratios, empty, ~empty, **MODEL, **GEOMETRY)
    with pytest.raises(a.AnalysisError, match="at least one"):
        a.detector_background([], [], edges, [], empty, ~empty, **MODEL, **GEOMETRY)


def _empty_area_support():
    beam = np.full((8, 1, 2), 1000)
    empty = np.array([[True, False]])
    sample = beam.copy()
    sample[4, 0, 1] //= 2
    sample[:, 0, 0] = 1800

    def estimate(image, mask):
        return a.detector_background(image, beam, np.arange(100., 109.), RATIO, mask, ~empty, **MODEL, **GEOMETRY)

    with pytest.raises(a.AnalysisError, match="nonempty"):
        estimate(sample, empty & False)
    for invalid in (np.array([[np.nan, 0.]]), np.ma.array(empty, mask=empty)):
        with pytest.raises(a.AnalysisError, match="unmasked boolean"):
            estimate(sample, invalid)
    with pytest.raises(a.AnalysisError, match="contrast"):
        estimate(beam * RATIO, empty)
    with pytest.raises(a.AnalysisError, match="four"):
        estimate(sample * (np.arange(8)[:, None, None] < 3), empty)
    result = estimate(sample, empty)
    assert result.level == pytest.approx(1.2)
    assert result.strength == pytest.approx(0., abs=1e-10)
    assert result.standard_error > 0
