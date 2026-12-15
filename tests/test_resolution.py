import numpy as np

import nereids


def test_moderator_delay_on_linear_spectrum():
    times = np.linspace(230.0, 40.0, 761)
    energies = np.array([nereids.tof_to_energy(t, 25.0) for t in times])
    moderator = nereids.IkedaCarpenter(
        25.0, 1.0, 200.0, nereids.EnergyLaw.const(1.0), 0.25,
        nereids.EnergyLaw.const(0.25), 2, 400, extend_response_nearest=True,
    )
    spectrum = 0.6 + 0.005 * (times - 200.0)
    measured = nereids.apply_resolution(energies, spectrum, moderator, ends="nearest")
    assert abs(measured[120] - 0.58) < 1e-6
