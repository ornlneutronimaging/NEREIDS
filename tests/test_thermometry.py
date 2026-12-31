from dataclasses import replace
from functools import lru_cache
from math import hypot

import numpy as np
import pytest

import nereids
from nereids import analysis as a, thermometry as th
from _detector_background import MODEL, RATIO, STRENGTH, _return
from scripts.reference_flight import energy_at
from test_nereids import slbw

EDGES = np.linspace(94., 118., 97)
LINES = (42., 50., 56.)
DENSITY = .00015
DEBYE = 300.
FREE = a.Param.free
GEO = dict(t0_us=FREE(2., 1., 3.), flight_path_m=a.Param.fixed(10.))
WINDOW = (38., 62.)


def _effective(k):
    # Debye integral and free-gas convolution independent of the native solver.
    z, w = np.polynomial.legendre.leggauss(48)
    x = (1 + z) / 2
    return .75 * DEBYE * (x**3 / np.tanh(DEBYE * x / (2 * k))) @ w


def _transmission(k):
    effective = _effective(k)
    z, w = np.polynomial.legendre.leggauss(8)
    time = EDGES[:-1, None] + np.diff(EDGES)[:, None] * (1 + z) / 2
    v = np.sqrt(energy_at(time - 2., 10.))[:, :, None]
    nodes, weights = np.polynomial.hermite.hermgauss(160)
    speed = v + np.sqrt(8.617333262e-5 * effective / 55.) * nodes
    sigma = sum(slbw(speed**2, e) for e in LINES)
    broadened = (sigma * (speed / v)**2) @ weights / np.sqrt(np.pi)
    return np.exp(-DENSITY * broadened) @ w / 2


@lru_cache
def _means(k, column):
    beam = np.full((len(EDGES) - 1, 3, 4), 1e6)
    foil = np.zeros(beam.shape[1:], bool)
    foil[1, column:column + 2] = True
    return _illuminate(k, beam, foil)


def _illuminate(k, beam, foil):
    primary = RATIO * (beam - _return(beam, EDGES))
    primary[:, foil] *= _transmission(k)[:, None]
    sample = primary
    for _ in range(9):
        sample = primary + _return(np.where(foil, sample, RATIO * beam), EDGES)
    return sample, beam, foil


def _pairs(seed=None):
    draw = np.rint if seed is None else np.random.default_rng(seed).poisson
    for i, k in enumerate((300., 550.)):
        sample, beam, foil = _means(k, i)
        yield draw(sample), draw(beam), EDGES, EDGES, RATIO, ~foil, foil


def _spectra(pairs, window=WINDOW):
    return th.spectra(pairs, block=1, window_ev=window, **GEO, **MODEL)


def _calibrate(ref, error=2., density=FREE(DENSITY, .0001, .0002), instrument="None"):
    material = nereids.create_resonance_data(26, 56, 55., 1e-5,
        [(e, .5, .15, .8) for e in LINES], formalism="slbw")
    return th.calibrate(ref, material, density, instrument=instrument, debye_k=DEBYE,
                        reference_k=300., reference_error_k=error)


def _read(run, cal):
    return th.read(run, cal, temperature=FREE(400., 150., 1000.))


def test_one_dip():
    def reading(pairs):
        pairs = list(pairs)
        ref, run = _spectra(pairs, (48., 52.))
        cal = _calibrate(ref, error=0., density=a.Param.fixed(DENSITY))
        squares = th.map(run, pairs[1], cal, block=1, side=1, temperature=FREE(400., 150., 1000.))
        return _read(run, cal), squares

    result, trimmed = reading(_pairs())
    assert result.sample_k == pytest.approx(550., abs=.02)
    assert result.interval_k is None and "dips" in result.note
    assert (trimmed.status == "stationary").sum() == 2

    def full(start):
        prefix = np.arange(start, EDGES[0], .25)
        edges = np.r_[prefix, EDGES]
        for s, o, _, _, c, empty, foil in _pairs():
            beam = np.full((len(prefix), *foil.shape), 1e6)
            beam[0] *= 100
            sample = c * beam
            sample[0, foil] /= 2
            yield np.vstack((sample, s)), np.vstack((beam, o)), edges, edges, c, empty, foil

    for start in (3., 1.):
        value, squares = reading(full(start))
        assert value.sample_k == pytest.approx(result.sample_k, abs=.1)
        np.testing.assert_equal(squares.status, trimmed.status)
        np.testing.assert_allclose(squares.sample_k, trimmed.sample_k, atol=.1, rtol=0.)


def _detector_pairs():
    pairs = list(_pairs())
    ref, run = _spectra(pairs)
    assert ref.background.strength == pytest.approx(STRENGTH, abs=1e-4)
    assert ref.background.empty_counts == [10, 10]
    for spectrum, (s, o, _, _, _, clear, foil) in zip((ref, run), pairs):
        # Each source block consists of four raw pixels with the same total.
        def expand(x):
            return np.pad(x[:, :, None, :, None], ((0, 0), (0, 0), (0, 1), (0, 0), (0, 1))).reshape(-1, 6, 8)

        pair = expand(s), expand(o), EDGES, EDGES, RATIO, clear, foil
        single, = th.spectra([pair], block=2, window_ev=WINDOW,
                              **GEO, **dict(MODEL, pixel_pitch_mm=.5))
        np.testing.assert_equal(single.data.values, spectrum.data.values)
        np.testing.assert_equal(single.data.open_beam[:, 0, 0], o[:, foil].sum(1))
        direct = [_return(beam, EDGES)[:, foil].sum(1) for beam in (o, np.where(foil, s, RATIO * o))]
        np.testing.assert_allclose(spectrum.shapes, direct, rtol=1e-4)
    with pytest.raises(nereids.EdgeMismatchError, match="sample.*open beam"):
        _spectra([(s, o, EDGES, EDGES + 1, RATIO, clear, foil)])
    with pytest.raises(nereids.EdgeMismatchError, match="Pair 2.*time edges.*pair 1"):
        _spectra([pairs[0], (s, o, EDGES + 1, EDGES + 1, RATIO, clear, foil)])
    sparse = s.copy()
    sparse[3:-1, clear] = 0
    reason = r"Pair 2.*four empty-area bins.*45\.5–52 eV.*wider window.*larger empty area"
    with pytest.raises(a.AnalysisError, match=reason):
        _spectra([pairs[0], (sparse, *pairs[1][1:])], (45.5, 52.))
    for sample, beam, empty, reason in [
        (s, o, clear | foil, "2 locations in both masks"),
        (s, o, clear & foil, "Pair 1 has no blocks in the empty mask"),
        (s + .5, o, clear, "whole counts"),
        (s, o * foil, clear, "10 masked or without open counts"),
        (s * (np.arange(len(s)) < 3)[:, None, None], o, clear, "four empty-area bins"),
        (RATIO * o, o, clear, "contrast"),
    ]:
        with pytest.raises(a.AnalysisError, match=reason):
            _spectra([(sample, beam, EDGES, EDGES, RATIO, empty, foil)])
    return ref, run


@pytest.mark.server(tier="slow", reason="Paired recalibrations and fits for each uncertainty source")
def test_thermometry(tmp_path):
    ref, run = _detector_pairs()
    cal = _calibrate(ref)
    result = _read(run, cal)
    assert result.sample_k == pytest.approx(550., abs=.02)
    assert result.interval_k[0] < 550. < result.interval_k[1]
    assert result.error_k == pytest.approx(np.diff(result.interval_k)[0] / 2)
    assert result.note == ""
    cal.report.statistic /= 2
    repeated = _read(replace(run), replace(cal))
    assert repeated.note == result.note and repeated.interval_k == result.interval_k
    assert repeated.sample_k == result.sample_k
    np.testing.assert_allclose(result.conversion.lines, [(e, .95, 55.) for e in LINES])
    dips = result.fit.counts.sensitivity.dip_temperatures
    np.testing.assert_allclose([dip.energy_ev for dip in dips], LINES[::-1], atol=.15)
    errors = result.effective_errors_k
    assert errors["scatter"] == result.fit.counts.sensitivity.temperature_error_with_scatter
    pixel = a.Selection.pixel(0, 0)

    def refit(dt=0., ds=0., origin=0.):
        bg = ref.background
        scale = 1. + ds * bg.standard_error / bg.strength
        saved = cal.report.calibration
        if origin:
            record = saved.as_dict()
            record["t0_us"] += origin * np.sqrt(saved.covariance[0][0])
            record["values"] = [record["t0_us"]]
            saved = a.Calibration.from_dict(record)
        else:
            cfg = a.defaults.calibration(ref.data, cal.material)
            cfg.instrument = "None"
            cfg.flight_path_m, cfg.time_zero_us = ref.flight_path_m, ref.t0_us
            cfg.reference.temperature_k = _effective(300. + dt)
            cfg.reference.densities = [FREE(DENSITY, .0001, .0002)]
            cfg.background_shapes = ref.shapes * scale
            saved = a.calibrate(ref.data, pixel, cal.material, cfg).calibration
        cfg = a.defaults.fit(run.data, cal.material)
        cfg.background_shapes = run.shapes * scale
        cfg.spectrum.temperature = FREE(400., 150., 1000.)
        fit = a.fit(run.data, pixel, cal.material, cfg, calibration=saved)
        return next(e.value for e in fit.estimates if e.name == "temperature")

    for name, shift in [("calibration", (0., 0., 1.)), ("reference", (2., 0., 0.)), ("strength", (0., 1., 0.))]:
        diff = refit(*shift) - refit(*np.negative(shift))
        assert errors[name] == pytest.approx(abs(diff) / 2, abs=1e-5)
    np.testing.assert_allclose([_effective(t) for t in result.interval_k],
                               _effective(result.sample_k) + np.array([-1, 1]) * hypot(*errors.values()))

    pairs = list(_pairs())
    pairs[1][0][0, pairs[1][-1]] += 30000
    ref, run = _spectra(pairs)
    assert "twice" in _read(run, _calibrate(ref)).note

    # Excess reference deviance with two correlated geometry parameters.
    table = tmp_path / "delay.txt"
    table.write_text("triangular\n-----\n35.0 0\n-.02 0\n0 1\n.02 0\n\n65.0 0\n-.02 0\n0 1\n.02 0\n")
    pairs = list(_pairs())
    pairs[0][0][0, pairs[0][-1]] += 30000
    ref, run = th.spectra(pairs, block=1, window_ev=WINDOW, t0_us=GEO["t0_us"],
                          flight_path_m=FREE(10., 9., 11.), **MODEL)
    cal = _calibrate(ref, instrument=a.measured_response(nereids.load_resolution(str(table), 10.)))
    report = cal.report
    ratio = report.statistic / report.degrees_of_freedom
    assert ratio > 1.
    saved = report.calibration
    assert saved.as_dict()["covariance_roles"] == ["TimeZero", "FlightPath"]
    (v, c), (_, w) = np.array(saved.covariance) * ratio

    def shifted(dt, dl):
        record = saved.as_dict()
        record["t0_us"] += dt
        record["flight_path_m"] += dl
        record["values"] = [record["t0_us"], record["flight_path_m"]]
        cfg = a.defaults.fit(run.data, cal.material)
        cfg.spectrum.temperature = FREE(400., 150., 1000.)
        cfg.background_shapes = run.shapes
        fit = a.fit(run.data, pixel, cal.material, cfg, calibration=a.Calibration.from_dict(record))
        return next(e.value for e in fit.estimates if e.name == "temperature")

    directions = [(np.sqrt(v), c / np.sqrt(v)), (0., np.sqrt(w - c*c/v))]
    shifts = [(shifted(t, l) - shifted(-t, -l)) / 2 for t, l in directions]
    assert _read(run, cal).effective_errors_k["calibration"] == pytest.approx(hypot(*shifts), abs=1e-5)


@pytest.mark.server(tier="slow", reason="Fits without usable calibration errors")
def test_missing_interval():
    ref, run = _spectra(_pairs())
    limited = _calibrate(ref, density=FREE(.0001, .00008, .00012))
    assert "density group 1 (Z=26, A=56) (upper)" in limited.note
    early, _ = th.spectra(_pairs(), block=1, window_ev=WINDOW,
                          **dict(GEO, t0_us=FREE(1.975, 1.95, 1.99)), **MODEL)
    assert "time origin (upper)" in _calibrate(early).note
    with pytest.raises(a.AnalysisError, match="same spectra"):
        _read(_spectra(_pairs())[1], limited)
    with pytest.raises(a.AnalysisError, match="another pair"):
        _read(ref, limited)
    with pytest.raises(a.AnalysisError, match="free effective"):
        th.read(run, limited, temperature=a.Param.fixed(500.))
    for cal, reason in [(limited, "bound"), (_calibrate(ref, error=310.), "positive")]:
        result = _read(run, cal)
        assert result.error_k is result.interval_k is None and reason in result.note


@pytest.mark.server(tier="slow", reason="64 Poisson series with calibration and uncertainty refits")
def test_series_coverage():
    covered = 0
    for seed in range(64):
        ref, run = _spectra(_pairs(seed))
        result = _read(run, _calibrate(ref))
        lo, hi = result.interval_k
        covered += lo <= 550. <= hi
    assert covered >= 35, covered


@pytest.mark.server(tier="slow", reason="Whole-foil probes and independent single-square fits")
def test_temperature_map():
    pairs = []
    for col, k in enumerate((300., 550.)):
        beam = np.full((len(EDGES) - 1, 5, 9), 1e6)
        beam[:, :, 6:] *= np.linspace(.4, .9, len(beam))[:, None, None]
        foil = np.zeros((5, 9), bool)
        foil[2:4, 2 * col:2 * col + 6] = True
        foil[4, 4] = True
        sample, _, _ = _illuminate(k, beam, foil)
        pairs.append((np.rint(sample), np.rint(beam), EDGES, EDGES, RATIO, ~foil, foil))
    ref, run = _spectra(pairs)
    cal = _calibrate(ref)
    pair = pairs[1]
    sample, beam, edges, _, ratio, empty, foil = pair
    temp = FREE(400., 150., 1000.)

    def measure(p=pair, side=2, progress=None):
        return th.map(run, p, cal, block=1, side=side, temperature=temp, progress=progress)

    for p in [
        pairs[0],
        (sample + foil, beam, *pair[2:]),
        (sample, beam + foil, *pair[2:]),
        (sample, beam, edges + 1., edges + 1., *pair[4:]),
        (*pair[:4], ratio * 2, empty, foil),
        (*pair[:5], empty & False, foil),
        (sample.transpose(0, 2, 1), beam.transpose(0, 2, 1), edges, edges, ratio, empty.T, foil.T),
    ]:
        with pytest.raises(a.AnalysisError, match="original pair"):
            measure(p)
    with pytest.raises(a.AnalysisError, match="positive square"):
        measure(side=0)

    result = measure()
    assert result.complete
    valid = np.zeros((3, 5), bool)
    valid[1, 1:4] = True
    np.testing.assert_equal(result.status, np.where(valid, "stationary", "masked"))
    assert np.isnan(result.sample_k[~valid]).all()
    np.testing.assert_allclose(result.sample_k[valid], 550., atol=.05)
    assert result.whole.effective_errors_k == _read(run, cal).effective_errors_k
    for key in zip(*np.where(valid)):
        mask = np.zeros_like(foil)
        y, x = key
        mask[2 * y:2 * y + 2, 2 * x:2 * x + 2] = True
        square, = _spectra([(*pair[:-1], mask)])
        cfg = a.defaults.fit(square.data, cal.material)
        cfg.spectrum.temperature = temp
        cfg.background_shapes = square.shapes * (run.background.strength / square.background.strength)
        fit = a.fit(square.data, a.Selection.pixel(0, 0), cal.material, cfg,
                    calibration=cal.report.calibration)
        estimate = next(e for e in fit.estimates if e.name == "temperature")
        k = result.sample_k[key]
        slope = .2 / (_effective(k + .1) - _effective(k - .1))
        assert _effective(k) == pytest.approx(estimate.value)
        assert result.counting_error_k[key] == pytest.approx(estimate.standard_error * slope)
        scatter = fit.counts.sensitivity.temperature_error_with_scatter
        assert result.scatter_error_k[key] == pytest.approx(scatter * slope)
    spread = result.sample_k[valid].std(ddof=1)
    errors = result.counting_error_k[valid]
    rms = np.sqrt(np.mean(errors**2))
    assert np.median(errors) != pytest.approx(errors.mean())
    assert rms != pytest.approx(errors.mean())
    assert rms != pytest.approx(np.median(errors))
    assert result.spread_between_squares_k == pytest.approx(spread)
    assert result.rms_counting_error_k == pytest.approx(rms)
    assert result.ratio == pytest.approx(spread / rms)

    partial = measure(progress=lambda done, total, statistic: done == 1)
    assert not partial.complete and partial.status[1, 2] == "unvisited"
    assert partial.spread_between_squares_k is None and partial.ratio is None
    assert partial.rms_counting_error_k == result.counting_error_k[1, 1]
    masked = measure(side=4)
    assert masked.complete and (masked.status == "masked").all()
    assert masked.status.shape == (2, 3) and masked.rms_counting_error_k is None
