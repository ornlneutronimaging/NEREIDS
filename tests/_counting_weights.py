import warnings

import numpy as np
import pytest

import nereids
from nereids.mcp.workflow import _fit_result_summary


def check(isotope, times, y):
    options = dict(family="none", t0_us=0., flight_path_m=10., temperature_k=0.)
    sigma = np.sqrt(y * (1. + y) / 30.)
    with pytest.warns(UserWarning, match="30 effective open counts") as caught:
        fit = nereids.fit_transmission(times, y, sigma, isotope, **options)
    assert len(caught) == 1
    assert fit.low_count_warning == str(caught[0].message) == _fit_result_summary(fit, ["Fe"])["low_count_warning"]
    messages = fit.error_summary["cautions"]
    assert messages.count(fit.low_count_warning) == messages.count(fit.weight_warning) == 1
    assert "biased upward" in fit.low_count_warning and "smooth or independent" in fit.low_count_warning
    cube = np.broadcast_to(y[:, None, None], (len(y), 1, 4))
    errors = np.stack([sigma, sigma * np.sqrt(.003), np.full_like(y, .15), sigma], axis=-1)[:, None]
    excluded = np.zeros(cube.shape, dtype=bool)
    excluded[2:, 0, 3] = True
    with pytest.warns(UserWarning, match="1 fitted pixel") as caught:
        mapped = nereids.map_transmission(times, cube, errors, isotope, excluded=excluded, **options)
    assert len(caught) == 1 and mapped.n_converged == 4
    assert mapped._report.pixel(0, 3).low_count_warning is None
    summary = mapped.error_summary
    assert summary["low_count_warning"] == str(caught[0].message) == summary["lines"][0]
    assert mapped._report.pixel(0, 0).low_count_warning == fit.low_count_warning
    pair = np.stack([sigma * np.sqrt(3.), sigma], axis=-1)[:, None]
    with pytest.warns(UserWarning, match="2 fitted pixels.*median among flagged pixels of about 20 effective open counts"):
        two = nereids.map_transmission(times, cube[..., :2], pair, isotope, **options)
    assert "about 10 effective open counts" in two._report.pixel(0, 0).low_count_warning
    assert two._report.pixel(0, 1).low_count_warning == fit.low_count_warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for i in (1, 2):
            assert mapped._report.pixel(0, i).low_count_warning is None
            assert nereids.fit_transmission(times, y, errors[:, 0, i], isotope, **options).low_count_warning is None
