import numpy as np
import pytest

import nereids
import _spectra as cases
from test_nereids import _moderator_counts


def test_moderator_delay_on_linear_spectrum():
    times = np.linspace(230.0, 40.0, 761)
    energies = np.array([nereids.tof_to_energy(t, 25.0) for t in times])
    moderator = nereids.IkedaCarpenter(
        25.0, 1.0, 200.0, nereids.EnergyLaw.const(1.0), 0.25,
        nereids.EnergyLaw.const(0.25), 2, 400,
    )
    spectrum = 0.6 + 0.005 * (times - 200.0)
    measured = nereids.apply_resolution(energies, spectrum, moderator)
    assert abs(measured[120] - 0.58) < 1e-6


@pytest.mark.server(tier="slow", reason="Joint moderator and geometry calibration from two starts")
def test_storage_fraction_restart():
    levels = [(47., .5, .12, .40), (53., .5, .10, .35)]
    iron = nereids.create_resonance_data(26, 56, 55., 1e-5, levels, formalism="slbw")
    edges, sample, beam = _moderator_counts(
        .8, 0., .6, .22, edges=np.linspace(150., 178., 25), rate=1e7, levels=levels)

    def calibrate(t0, path, slope, rate, fraction, amplitude):
        return nereids.analysis.calibrate(*cases.counts(
            "calibrate", sample, beam, edges, [(iron, .00015)], c=1., temperature_k=0.,
            t0_us=t0, flight_path_m=path, family="moderator", grid=(5., 300., 4, 32),
            shape=[slope, 0., rate, fraction, 0., 0.], normalization=[amplitude, 0., 0.]))

    for start in (.999, .5):
        report = calibrate((.3, -5., 5.), (16.04, 15., 17.), (.53, .01, 3.),
                           (.51, 1e-8, None), (start, 0., 1.), (.95, .5, 1.5))
        assert report.statistic < .001 and not report.bound_parameters
        np.testing.assert_allclose(report.calibration.values, [0., 16., .8, .6, .22], atol=1e-5)

    for bounds, optimum in [((.05, 0., .1), .1), ((.5, .4, 1.), .4)]:
        report = calibrate(0., 16., .8, .6, bounds, 1.)
        assert report.calibration.values == [optimum]
        assert report.bound_parameters == ["storage fraction"]

    levels = [(195., .5, .3, 2.)]
    iron = nereids.create_resonance_data(26, 56, 55., 1e-5, levels, formalism="slbw")
    edges, sample, beam = _moderator_counts(
        .48, .27, .1, .049, edges=127.8 + .16*np.arange(12), rate=1e7, levels=levels, path=25., max_ev=300.)

    def early(start, upper, limit=200):
        return nereids.analysis.calibrate(*cases.counts(
            "calibrate", sample, beam, edges, [(iron, .00015)], c=1., temperature_k=0.,
            t0_us=0., flight_path_m=25., family="moderator", grid=(5., 300., 3, 32),
            shape=[.48, .27, .1, (start, .05, upper), 0., 0.], normalization=[1., 0., 0.],
            nodes_per_bin=4, max_iter=limit))

    with pytest.raises(nereids.AnalysisError, match="Too much of the pulse"):
        early(.525, 1.)
    for report in (early(.13, 1.), early(.13, .3, 1)):
        assert report.calibration.values == [.05]
        assert report.bound_parameters == ["storage fraction"]
        assert report.grid.max_pre_origin_fraction <= 1e-6
