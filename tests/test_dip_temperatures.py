import numpy as np
import pytest

import nereids
from nereids import analysis as a


@pytest.mark.server(tier="slow", reason="Four broadened spectra and finite difference predictions")
def test_dip_temperatures():
    edges = np.linspace(90., 168., 391)
    beam = np.full(len(edges) - 1, 1e7)
    lines = [(20., .5, .02, .1), (35., .5, .04, .1), (60., .5, .08, .1)]
    groups = [(nereids.create_resonance_data(26, 56, 55., .5, lines, formalism="slbw"), .0003)]

    def pair(y):
        return a.Dataset.counts(np.rint(y), beam, edges, flight_path_m=10., t0_us=0., exposure_ratio=1.)

    template = pair(beam)
    settings = a.defaults.fit(template, groups)
    settings.instrument = "None"
    spec = settings.spectrum
    spec.groups[0].density = a.Param.fixed(.0003)

    def predict(t, level=1):
        spec.temperature = a.Param.fixed(t)
        spec.normalization[0] = a.Param.fixed(1.)
        return a.predict_bins(template, groups, settings, beam, level=level)[1]

    def fit(y):
        spec.temperature = a.Param.free(300., 1., None)
        spec.normalization[0] = a.Param.free(1., .5, 1.5)
        return a.fit(pair(y), a.Selection.pixel(0, 0), groups, settings)

    means = predict(300.)
    y = np.rint(np.choose(np.searchsorted([105., 142.], edges[:-1]), [predict(285.), means, predict(315.)]))
    q = fit(y)
    s = q.counts.sensitivity
    t, norm = (e.value for e in q.estimates[1:3])
    ratio = q.predicted
    d = norm * (predict(t+.01, q.grid.level) - predict(t-.01, q.grid.level)) / (.02 * beam)
    cuts = [lo + ratio[lo:hi].argmax() for lo, hi in [(17, 161), (162, 358)]]
    groups_by_bin = np.eye(3)[np.searchsorted(cuts, np.arange(len(y)), side="right")]
    # Conditional binomial score and Fisher information in the sample/open ratio.
    root = np.sqrt((y + beam) / ratio) / (1 + ratio)
    local = root[:, None] * np.column_stack((groups_by_bin * d[:, None], ratio / norm))
    inverse = np.linalg.pinv(local)
    offsets = inverse[:3] @ ((y - beam * ratio) / np.sqrt((y + beam) * ratio))
    influence = np.linalg.pinv(root[:, None] * np.column_stack((d, ratio / norm)))[0]
    base = max(np.linalg.norm(influence), s.targets[1].robust_se)
    cov = inverse[:3] @ inverse[:3].T * (base / np.linalg.norm(influence))**2
    w = influence**2 @ groups_by_bin / (influence @ influence)
    contrast = np.diag(w) - np.outer(w, w)
    excess = (offsets @ contrast @ offsets - np.trace(contrast @ cov)) / np.trace(contrast)
    response = influence @ local[:, :3]
    assert [v.bin for v in s.dip_temperatures] == [16, 161, 358]
    np.testing.assert_allclose([v.temperature_k for v in s.dip_temperatures], t + offsets, atol=.001)
    np.testing.assert_allclose([v.standard_error for v in s.dip_temperatures], np.sqrt(cov.diagonal()), rtol=1e-4)
    assert s.temperature_error_with_scatter == pytest.approx(np.sqrt(base**2 + excess * (response @ response)), rel=1e-4)

    omitted = .003 * beam * np.exp(-((edges[:-1] + .1 - 93.35) / .4)**2)
    result = fit(means + omitted)
    estimate = result.estimates[1]
    check = result.counts.sensitivity
    assert estimate.standard_error < abs(estimate.value - 300.) < check.temperature_error_with_scatter
    assert "dips disagree" in check.note
    for stop, count in [(140., 2), (110., 0)]:
        spec.excluded = edges[:-1] > stop
        check = fit(y).counts.sensitivity
        assert len(check.dip_temperatures) == count
        assert (check.temperature_error_with_scatter is None) == (count == 0)
