import json

import numpy as np
import pytest

from nereids import analysis


def check_scores(fit):
    stored = json.loads(json.dumps(fit._report.as_dict(), default=lambda a: a.tolist()))
    stored["statistic"] = {stored.pop("statistic_kind"): stored["statistic"]}
    assert analysis.FitReport(**stored).counts.sensitivity.version == 1
    for key in ("software", "method", "cautions", "excluded"):
        del stored["counts"]["sensitivity"][key]
    for key in ("region_warning", "weight_warning", "low_count_warning"):
        stored.pop(key, None)
    summary = analysis.FitReport(**stored).error_summary
    assert any("Short spectrum" in s for s in summary["cautions"])
    assert summary["sensitivity"]["excluded"] is None
    assert any("not recorded" in s for s in summary["cautions"])
    stored["counts"]["sensitivity"]["version"] = 999
    with pytest.warns(UserWarning, match="count sensitivity"):
        recovered = analysis.FitReport(**stored)
    assert recovered.counts.sensitivity is None and recovered.statistic == fit._report.statistic


def check_correlations():
    field = 10 + np.outer((-1)**np.arange(128), [1, 1, -2, -2, 1, 1])[:, None, :]
    raw = analysis.Dataset.counts(field, field, np.arange(1.,130.), exposure_ratio=1., detect_pixels=False)
    selected = analysis.Selection.region([(0, 1, 0, 6)])
    view = analysis.count_correlations(raw, selected, [(0, 64), (64, 128)])
    assert view.sample[0].value == pytest.approx(2 / 11)
    assert view.open[1].pairs == 1260 and view.open[1].lag == 1
    assert view.selection.as_dict() == selected.as_dict()
    assert view.axis.values == list(range(1, 130))
    assert view.fold_bins == [64, 64] and view.groups == 4
    assert "jackknife" in view.method
    assert "does not establish" in view.cautions and "fit residuals" in view.cautions
    windows = json.loads(json.dumps(view.as_dict(), allow_nan=False))["windows"]
    assert analysis.count_correlations(raw, selected, windows).as_dict() == view.as_dict()
    for rect in [(0, 3, 2, 9), (0, 1, 6, 4)]:
        with pytest.raises(analysis.AnalysisError, match="rectangle"):
            analysis.count_correlations(raw, analysis.Selection.region([(0, 1, 0, 3), rect]))
    for edge in (40., 42.):
        bad = np.arange(1., 130.)
        bad[42] = edge
        with pytest.raises(analysis.AnalysisError, match="time edge"):
            malformed = analysis.Dataset.counts(field, field, bad, exposure_ratio=1., detect_pixels=False)
            analysis.count_correlations(malformed, selected)
    flat = np.broadcast_to(np.arange(10, 16), field.shape)
    static = analysis.Dataset.counts(flat, flat, np.arange(1., 130.), exposure_ratio=1., detect_pixels=False)
    check = analysis.count_correlations(static, selected, windows)
    assert all(row.value is None and row.standard_error is None and row.reason for row in check.sample)
    with pytest.raises(analysis.AnalysisError, match="Boolean"):
        analysis.count_correlations(raw, selected, mask=[True])
    single = analysis.count_correlations(raw, analysis.Selection.pixel(0, 0))
    assert single.sample[0].value is None and single.sample[0].reason
