import numpy as np
import pytest

from nereids import analysis as a


def test_correlations_across_a_peak():
    bins = np.arange(64)
    gain = np.array([1, 4, 25, 1, 4, 25])
    flat = (1+bins[:, None])*gain
    peak = 10 + 150*np.exp(-((bins-24)/5)**2)
    noisy = np.random.default_rng(82).poisson(peak[:, None]*gain)

    def check(x, skip=None, width=6, mask=None):
        d = a.Dataset.counts(x[:, None], flat[:, None], np.arange(100., 165.),
                             exposure_ratio=1., pixel_mask=mask, detect_pixels=False)
        return a.count_correlations(d, a.Selection.region([(0, 1, 0, width)]), skip)

    cube = 100 + (-1)**bins[:, None] * np.array([2, 1, -3, -3, 1, 2])
    r = check(cube)
    assert [p.correlation for p in r.sample.horizontal] == pytest.approx([7/24, -7/24, 7/24])
    assert r.sample.horizontal[0].expected == pytest.approx(-1/5)
    assert r.sample.same_pixel[0].expected == pytest.approx(-1/63)
    assert r.open_beam.horizontal[0].reason == "No residual variation."
    assert r.sample.vertical[0].reason == "No pairs."
    for arm in (check(cube, bins >= 2).sample, check(cube, width=2).sample):
        assert arm.horizontal[0].correlation is None and "opposite" in arm.horizontal[0].reason
    for skip, space, time in [(None, -.036415, -.089694), (abs(bins-22) > 1, .174185, -.529023)]:
        arm = check(noisy, skip).sample
        assert arm.horizontal[0].correlation == pytest.approx(space, abs=1e-6)
        assert arm.same_pixel[0].correlation == pytest.approx(time, abs=1e-6)
    assert arm.same_pixel[0].expected == pytest.approx(-.507238, abs=1e-6)
    assert [p.pairs for p in arm.horizontal] == [5*3, 2*5*2, 2*5]
    cube[2] = -1
    with pytest.raises(a.AnalysisError):
        check(cube)
    arm = check(cube, bins == 2, mask=[bins[:6] == 2]).sample
    assert arm.horizontal[0].pairs == 63*3 and arm.same_pixel[0].pairs == 61*5
