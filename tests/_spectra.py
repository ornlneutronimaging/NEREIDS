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


def converged(report):
    return report.fitted & (report.termination != analysis._policy["roundoff_code"])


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
