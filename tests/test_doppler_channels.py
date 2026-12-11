import numpy as np
import pytest

import nereids
from _fixtures import _make_single_resonance


def test_doppler_channel_selection():
    material = _make_single_resonance()
    energies = np.array([6.674])
    cold = nereids.cross_sections(energies, material)
    for channel, values in cold.items():
        np.testing.assert_array_equal(nereids.doppler_broaden(energies, material, 0.0, channel), values)
    with pytest.raises(ValueError, match="capture"):
        nereids.doppler_broaden(energies, material, 300.0, "unknown")
