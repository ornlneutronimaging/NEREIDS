import numpy as np
import pytest

import nereids as nr
from nereids import analysis as engine
import _spectra as cases
from scripts.reference_flight import time_at


def check_support(group, settings, expected, options):
    values = np.full((5, 1, 3), expected)
    errors = np.full_like(values, .01)
    errors[:2, 0, 1] = np.inf
    errors[0, 0, 2] = np.inf
    mixed = nr.analysis.Dataset.transmission(values, errors, energies_ev=[3., 4., 6., 7., 8.])
    with pytest.warns(UserWarning, match="below 5 eV.*Minimum energy: 3"):
        image = nr.analysis.map(mixed, [[True, True, True]], [group], settings)
    assert image.provenance.scattering_limit.minimum_ev == pytest.approx(3.)
    for source in (None, mixed):
        assert image.pixel(0, 0, source).provenance.scattering_limit.minimum_ev == pytest.approx(3.)
        assert image.pixel(0, 1, source).provenance.scattering_limit is None
        assert image.pixel(0, 2, source).provenance.scattering_limit.minimum_ev == pytest.approx(4.)
    for origin in (512., 4096.):
        shifted = dict(options, t0_us=origin)
        for energy in (1., 5.):
            end = origin + nr.energy_to_tof(energy, 10.)
            bins = [end - 1., end]
            for result in (cases.bins(bins, **shifted),
                           cases.bins(bins, c=1., **shifted, beam=[100.])):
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


def check_spread(alt, fit, row, data):
    alt.write_text(alt.read_text().replace(row(" 3  1", .001, 9, 1e6, 9), row(" 3  1", 46, 1, 54, 6)))
    member, = nr.analysis.compare_libraries(fit)["members"]
    pair, = member["comparisons"]
    peak = pair["doppler_at_centres"]["total"]
    assert peak["energy_ev"] == pytest.approx(47.)
    assert peak["second_minus_first_b"] == pytest.approx(-3.375)
    assert peak["absolute_difference_b"] == pytest.approx(3.375)
    synthetic = nr.create_resonance_data(26, 54, 54., 1e-5, [(50., .5, .15, .8)], formalism="slbw")
    settings = nr.analysis.defaults.fit(data, [synthetic])
    settings.instrument = "None"
    settings.spectrum.temperature = nr.analysis.Param.fixed(0.)
    settings.spectrum.groups[0].density = nr.analysis.Param.fixed(0.)
    result = nr.analysis.fit(data, nr.analysis.Selection.pixel(0, 0), [synthetic], settings)
    unknown, = nr.analysis.compare_libraries(result)["members"]
    assert any("no recorded digest" in text for text in unknown["warnings"])


def check_cold_dip(source, alternate, group, row):
    def table(middle):
        return (row(" 1451", 26054, 54, 0, 0, 0, 0) + row(" 3  1", 26054, 54, 0, 0, 0, 0)
                + row(" 3  1", 0, 0, 0, 0, 1, 3) + row(" 3  1", 3, 2)
                + row(" 3  1", 1, 10, 2, middle, 3, 10))

    data = nr.analysis.Dataset.transmission([.9] * 3, [.01] * 3, energies_ev=[1., 2., 3.])
    settings = nr.analysis.defaults.fit(data, [(group, .1)])
    settings.instrument = "None"
    settings.spectrum.temperature = nr.analysis.Param.fixed(0.)
    settings.spectrum.normalization = [nr.analysis.Param.fixed(v) for v in (1., 0., 0.)]
    with pytest.warns(UserWarning):
        fit = nr.analysis.fit(data, nr.analysis.Selection.pixel(0, 0), [group], settings)
    original = source.read_bytes(), alternate.read_bytes()
    try:
        source.write_text(table(10))
        alternate.write_text(table(1))
        with pytest.warns(UserWarning):
            pair, = nr.analysis.compare_libraries(fit)["members"][0]["comparisons"]
        assert pair["doppler_at_centres"]["total"]["absolute_difference_b"] == pytest.approx(9.)
        assert pair["cold_peaks"] is pair["cold_wings"] is None
    finally:
        source.write_bytes(original[0])
        alternate.write_bytes(original[1])
