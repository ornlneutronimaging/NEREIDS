import numpy as np
import pytest

import nereids
from scripts.reference_flight import energy_at


def check_window(c, stats, times, values, sigma, isotope):
    support = c.as_dict()["reference_support"]
    line, = support["lines"]
    assert (line["energy_ev"], line["bins"]) == (50., len(times))
    assert line["rms"] ** 2 * len(times) == pytest.approx(stats["chi_square"], abs=1e-19)
    assert support["window"]["gaps_ev"] == []
    cut = sigma.copy()
    cut[4:8] = np.inf
    partial, _ = nereids.calibrate_transmission(times, values, cut, isotope, family="none",
        temperature_k=0., t0_us=(.02, -.3, .3), flight_path_m=10.)
    gap, = partial.as_dict()["reference_support"]["window"]["gaps_ev"]
    np.testing.assert_allclose(gap, energy_at(times[[8, 3]] - partial.t0_us, 10.))
    inside = nereids.fit_transmission(times, values, sigma, isotope, calibration=partial,
                                      temperature_k=0., normalization=(1., 0., 0.))
    assert inside.provenance.calibration_coverage.extrapolated


def check_coverage(fit, c, args):
    assert not fit.provenance.calibration_coverage.extrapolated
    old = c.as_dict()
    del old["reference_support"]
    args["calibration"] = nereids.Calibration.from_dict(old)
    replay = nereids.fit_counts([80], [100], [100., 101.], [], c=1., **args)
    assert replay.provenance.calibration_coverage.status == "Unknown"
