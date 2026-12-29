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
    with pytest.raises(a.AnalysisError, match="No open counts at 2 locations"):
        a.detector_background(data, beam, edges, RATIO, empty, foil, **MODEL, **GEOMETRY)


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
    with pytest.raises(a.AnalysisError, match="contrast"):
        estimate(beam * RATIO, empty)
    with pytest.raises(a.AnalysisError, match="four"):
        estimate(sample * (np.arange(8)[:, None, None] < 3), empty)
    result = estimate(sample, empty)
    assert result.level == pytest.approx(1.2)
    assert result.strength == pytest.approx(0., abs=1e-10)
    assert result.standard_error > 0
