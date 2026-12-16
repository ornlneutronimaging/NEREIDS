import numpy as np
import pytest

import nereids as nr
from scripts.reference_flight import time_at


def check_support(group, settings, expected, options):
    values = np.full((4, 1, 2), expected)
    errors = np.full_like(values, .01)
    errors[0, 0, 1] = np.inf
    mixed = nr.analysis.Dataset.transmission(values, errors, energies_ev=[3., 6., 7., 8.])
    with pytest.warns(UserWarning, match="below 5 eV"):
        image = nr.analysis.map(mixed, [[True, True]], [group], settings)
    assert image.provenance.scattering_limit.minimum_ev == pytest.approx(3.)
    for source in (None, mixed):
        assert image.pixel(0, 0, source).provenance.scattering_limit.minimum_ev == pytest.approx(3.)
        assert image.pixel(0, 1, source).provenance.scattering_limit is None
    for origin in (512., 4096.):
        shifted = dict(options, t0_us=origin)
        for energy in (1., 5.):
            end = origin + nr.energy_to_tof(energy, 10.)
            bins = [end - 1., end]
            for result in (nr.predict_binned_transmission(bins, **shifted),
                           nr.predict_counts(bins, [100.], c=1., **shifted)):
                limit = result.provenance.get("scattering_limit")
                if energy == 1.:
                    assert limit["minimum_ev"] == 1.
                else:
                    assert limit is None


def check_windows(source, alternate, group, fit, expected):
    energies = np.array([53., 52., 50., 48., 47.])
    times = time_at(energies, 10.) + 37.
    data = nr.analysis.Dataset.transmission([expected] * 5, [.01] * 5, times_us=times, t0_us=37., flight_path_m=10.)
    settings = nr.analysis.defaults.fit(data, [(group, .09)])
    settings.instrument = "None"
    settings.spectrum.temperature = nr.analysis.Param.fixed(300.)
    settings.spectrum.normalization = [nr.analysis.Param.fixed(v) for v in (1., 0., 0.)]
    settings.spectrum.excluded = [False, False, True, False, False]
    warm = nr.analysis.fit(data, nr.analysis.Selection.pixel(0, 0), [group], settings)
    report = nr.analysis.compare_libraries(warm)
    assert report["temperature_k"] == 300.
    pair, = report["members"][0]["comparisons"]
    assert pair["cold_peaks"] is pair["cold_wings"] is None
    centres = pair["doppler_at_centres"]
    assert centres["points"] == 4
    retained = np.array([47., 48., 52., 53.])
    xs = nr.doppler_broaden(retained, nr.load_endf_file(str(alternate)), 300., channel="capture")
    assert centres["capture"]["energy_ev"] == pytest.approx(retained[np.argmax(xs)])
    assert centres["capture"]["absolute_difference_b"] == pytest.approx(float(np.max(xs)), rel=1e-10)
    raw = source.read_bytes()
    source.unlink()
    try:
        gone = nr.analysis.compare_libraries(fit)["members"][0]
        assert not gone["matching_libraries"]
        assert any("fitted evaluation" in w and "JEFF-3.3" in w for w in gone["warnings"])
    finally:
        source.write_bytes(raw)
