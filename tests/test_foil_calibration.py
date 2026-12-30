from pathlib import Path

import numpy as np
import pytest

import nereids
from nereids import analysis as a


@pytest.mark.server(tier="slow", reason="Repeated reference fits with bounded and known densities")
def test_bounded_density():
    path = Path(__file__).resolve().parents[1] / "crates/nereids-counts/src/model_tests/detector_counts.csv"
    beam, sample = np.rint(np.loadtxt(path, delimiter=",").T * 1e7)
    t = np.arange(55., 124., .25)
    data = a.Dataset.counts(sample, beam, np.arange(97., 108.), exposure_ratio=1.3,
                            flight_path_m=10., t0_us=.01, incident_flux=list(zip(t, np.exp(.32 * (t - 102.)))))
    iron = nereids.create_resonance_data(26, 56, 55., 1e-5, [(50., .5, .15, .8)], formalism="slbw")
    settings = a.defaults.calibration(data, [(iron, .00015)])
    settings.reference.temperature_k = 0.
    settings.instrument = {"Gaussian": [a.Param.fixed(v) for v in (.6, 0., .7)]}
    settings.flight_path_m = a.Param.fixed(10.)
    settings.time_zero_us = a.Param.free(.01, -.2, .2)
    settings.nodes_per_bin = 4

    def solve(density):
        settings.reference.densities = [density]
        return a.calibrate(data, a.Selection.pixel(0, 0), [iron], settings)

    known = solve(.00015)
    assert not known.reference_densities
    assert solve(a.Param.fixed(.00015)).calibration.as_dict() == known.calibration.as_dict()
    bounded = solve(a.Param.free(.0001, .00005, .0003))
    assert bounded.calibration.t0_us == pytest.approx(0., abs=.002)
    assert bounded.degrees_of_freedom == known.degrees_of_freedom - 1
    assert bounded.statistic < solve(.0001).statistic
    assert not bounded.bound_parameters
    estimate, = bounded.reference_densities
    assert estimate.value == pytest.approx(.00015, rel=1e-4)
    assert estimate.standard_error > 0
    limited = solve(a.Param.free(.0001, .00005, .00011))
    upper, = limited.reference_densities
    assert upper.name in limited.bound_parameters and upper.bound == "Upper"
    assert upper.value == .00011 and upper.standard_error is None
    data = a.Dataset.counts(4 * sample, 4 * beam, data.axis.values, exposure_ratio=1.3,
                            flight_path_m=10., t0_us=.01, incident_flux=data.incident_flux)
    more, = solve(a.Param.free(.0001, .00005, .0003)).reference_densities
    assert more.standard_error == pytest.approx(estimate.standard_error / 2, rel=1e-4, abs=0.)
    for invalid in (a.Param.free(.0001, 0.), a.Param.free(.0001, -.001, .001)):
        with pytest.raises(a.AnalysisError, match="finite nonnegative bounds"):
            solve(invalid)
