from pathlib import Path
import re
from runpy import run_path
from shutil import copyfile

import h5py
import numpy as np


def test_mapping_guide(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    example = root / "examples/density_mapping"
    generated = tmp_path / "generated"
    generated.mkdir()
    run_path(str(example / "make_example.py"))["write_acquisitions"](generated)
    for name in ("beam.h5", "reference.h5", "sample.h5"):
        with h5py.File(example / name) as stored, h5py.File(generated / name) as fresh:
            key = "entry/histogram/counts"
            np.testing.assert_array_equal(stored[key][...], fresh[key][...], strict=True)
        copyfile(example / name, tmp_path / name)
    monkeypatch.chdir(tmp_path)
    page = (root / "docs/guide/src/isotopic-density-mapping.md").read_text()
    namespace = {}
    for block in re.findall(r"^```python\n(.*?)^```", page, re.M | re.S):
        exec(block, namespace)
    assert abs(namespace["geometry"].t0_us) < .001
    for name in ("counts_map", "transmission_map"):
        result = namespace[name]
        np.testing.assert_array_equal(result.fitted & (result.termination != namespace["a"]._policy["roundoff_code"]), [[True, True]])
        np.testing.assert_allclose(result.estimates["density of Fe-56"].value, [[.0001, .0002]], rtol=.02)
        assert np.all(result.estimates["density of Fe-56"].standard_error > 0)
