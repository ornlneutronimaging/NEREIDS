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


def check_residuals(expected, pixel, group, settings):
    values = expected + np.repeat([-.01, .01], 4)
    scan = nereids.analysis.Dataset.transmission(values, [.01] * 8, energies_ev=np.arange(47., 55.))
    result = nereids.analysis.fit(scan, pixel, [group], settings)
    screen = result.provenance.residual_screen
    assert screen.trials == 6 and "unassessed" in screen.status
    assert screen.deficit.bins == 4 and screen.deficit.score == pytest.approx(2., abs=1e-5)
    np.testing.assert_allclose(screen.deficit.interval_ev, [47., 50.])
    assert screen.independent_gaussian_union_bound == pytest.approx(6*np.exp(-2.),rel=1e-5)
    matches = nereids.analysis.residual_coincidences(result, control_maxima=[0., 1., 3.])
    assert "47–50 eV" in " ".join(result.result_notes.details)
    loud = nereids.analysis.Dataset.transmission(values, [.001] * 8, energies_ev=np.arange(47., 55.))
    notes = nereids.analysis.fit(loud, pixel, [group], settings).result_notes
    assert notes.cautions[0].startswith("High χ²")
    assert "47–50 eV" in notes.cautions[1]
    assert not any("Data below model" in s for s in notes.details)
    assert any("independent Gaussian" in s and "cannot identify" in s for s in result.result_notes.details)
    assert any("50 eV (inside, isotope included in fit)." in s for s in matches["result_notes"])
    assert not any("used in fit" in s or "matching evaluation in JENDL-5" in s for s in matches["result_notes"])
    assert matches["control_upper_rank"] == .5
    assert any(x["library"] == "JENDL-5" and x["energy_ev"] == 50.
               and x["in_fit"] and not x["same_evaluation"] and x["width_ev"] == pytest.approx(.95) for x in matches["lines"])
    assert nereids.analysis.residual_coincidences(result)["control_upper_rank"] is None
    gap = nereids.analysis.Dataset.transmission(values, [.01] * 8, energies_ev=[10., 11., 12., 13., 43., 44., 45., 46.])
    assert nereids.analysis.fit(gap, pixel, [group], settings).provenance.residual_screen.trials == 2
    strong = nereids.analysis.Dataset.transmission(values, [.001] * 8, energies_ev=np.arange(47., 55.))
    bound = nereids.analysis.fit(strong, pixel, [group], settings).provenance.residual_screen
    assert bound.independent_gaussian_union_bound == pytest.approx(6*np.exp(-0.5*bound.deficit.score**2), rel=1e-5, abs=0.)
    extreme = nereids.analysis.Dataset.transmission(values, [.0001] * 8, energies_ev=np.arange(47., 55.))
    notes = nereids.analysis.fit(extreme, pixel, [group], settings).result_notes
    assert any("below numerical precision" in s for s in notes.details)
