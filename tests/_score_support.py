import json
from copy import deepcopy

import numpy as np
import pytest

from nereids import analysis, fit_counts


def check_score_support(options):
    masked = [i == 4 for i in range(32)]
    fit = fit_counts([78, 81, 82, 79] * 8, [100] * 32, np.arange(100., 133.), [], excluded=masked, **options)
    doc = json.loads(json.dumps(fit._report.as_dict(), default=lambda a: a.tolist()))
    doc["statistic"] = {doc.pop("statistic_kind"): doc["statistic"]}
    doc["residuals"]["values"][4] = None
    expected = analysis.FitReport(**doc)
    assert expected.counts.sensitivity.excluded == [4]
    assert expected.counts.sensitivity.pairs == [29, 28]
    assert any(t["robust_se"] is not None for t in expected.error_summary["estimates"])
    for source in ("scores", "settings", "residuals", "residuals_only", "settings_only", "fit_mask"):
        changed = deepcopy(doc)
        mask = changed["provenance"]["settings"]["spectrum"]
        values = changed["residuals"]["values"]
        if source == "settings":
            mask["excluded"][4:6] = [False, True]
        elif source == "residuals":
            values[4:6] = [0., None]
        else:
            changed["counts"]["sensitivity"]["excluded"] = [5]
            if source == "residuals_only":
                del mask["excluded"]
            if source in ("settings_only", "fit_mask"):
                values.clear()
            if source == "fit_mask":
                changed["fit_excluded"] = mask.pop("excluded")
        with pytest.warns(UserWarning, match="count sensitivity"):
            actual = analysis.FitReport(**changed)
        assert actual.counts.sensitivity is None
        assert actual.statistic == expected.statistic
        assert actual.estimates[0].as_dict() == expected.estimates[0].as_dict()
        np.testing.assert_array_equal(actual.counts.sample, expected.counts.sample)
    doc["fit_excluded"] = masked
    assert analysis.FitReport(**doc).counts.sensitivity.excluded == [4]
    del doc["fit_excluded"]
    del doc["counts"]["sensitivity"]["excluded"]
    del doc["provenance"]["settings"]["spectrum"]["excluded"]
    assert analysis.FitReport(**doc).counts.sensitivity.pairs == [29, 28]
