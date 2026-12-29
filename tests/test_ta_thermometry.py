import nereids as nr
import numpy as np
import pytest


@pytest.mark.server(tier="slow", reason="calibrate and fit paired counts with a moderator pulse")
def test_tantalum_thermometry():
    from examples.thermometry.thermo_recipe import correct, read

    levels = [(10.4, 3., .005, .05), (15., 4., .003, .055), (21., 3., .004, .05),
              (24., 4., .006, .06), (35., 3., .02, .05), (39., 4., .05, .05)]
    ta = nr.create_resonance_data(73, 181, 179.394, .78, levels, target_spin=3.5, formalism="slbw")
    edges = np.linspace(256., 571., 421)
    beam = np.full(len(edges) - 1, 2e5)
    analysis = nr.analysis
    fixed = analysis.Param.fixed
    ds = analysis.Dataset.counts(beam, beam, edges, exposure_ratio=1., t0_us=1.01, flight_path_m=25.)
    items = [(ta, .000704)]
    cfg = analysis.defaults.fit(ds, items)
    cfg.spectrum.groups[0].density = fixed(.000704)
    cfg.spectrum.normalization = [fixed(.94), fixed(0.), fixed(0.)]
    cfg.background = [fixed(.04), fixed(.08)] + [fixed(0.)]*3
    cfg.background_shapes = [beam*.1, beam*(.08 + .02*np.cos(edges[1:]/9))]
    pulse = [fixed(v) for v in (.55, 0., .28, .15, .35/np.sqrt(6), 0.)]
    cfg.instrument = {"Moderator": dict(energy_bounds=[5., 300.], grid_shape=[32, 129], shape=pulse)}
    pairs = []
    for effective in (308.323993, 902.790987):
        cfg.spectrum.temperature = fixed(effective)
        open_counts, sample = analysis.predict_bins(ds, items, cfg, beam)
        pairs.append((sample.round(), open_counts.round(), edges, 1., *cfg.background_shapes))
    readings = read(ta, 300., pairs)
    np.testing.assert_allclose(readings[:, 0], [300., 900.], atol=3.)
    draws = np.tile(readings, (17, 1, 1))
    draws[:, :, 0] -= 8.
    draws[1:, :, 0] += np.arange(16)[:, None]
    draws[1:, 1, 0] += np.tile([-1., 1.], 8)
    values, errors = correct(300., draws)
    np.testing.assert_allclose(values, [300., 900.], atol=3.)
    np.testing.assert_allclose(errors, [0., np.sqrt(sum(readings[:, 1]**2) + 14)])


@pytest.mark.server(tier="slow", reason="estimate detector return from paired image stacks")
def test_detector_background(tmp_path):
    from examples.thermometry.thermo_recipe import backgrounds

    scale, delay = .1, 1.
    flight = nr.energy_to_tof(20., 24.95)
    edges = np.r_[50., 1.01 + flight + .2*np.arange(-60, 61), 800.]
    time = (edges[1:] + edges[:-1])/2 - 1.01
    frequency = 2*np.pi/8
    phase = frequency*(time - flight)
    source = .85 + .08*np.cos(phase)
    empty = 1 + scale*.08*np.cos(phase - frequency*delay*time/flight)
    foil = np.indices((512, 512))[1] < 256
    beam = np.full((len(time), 512, 512), 40000, dtype=np.uint16)
    sample = np.empty_like(beam)
    # Equal halves give the direct mean (1 + foil transmission)/2.
    sample[:, :, :256] = np.rint(40000*((2 + scale)*source - 1))[:, None, None]
    sample[:, :, 256:] = np.rint(40000*empty)[:, None, None]
    path = tmp_path / "pair.npz"
    np.savez(path, sample=sample, open=beam, foil=foil, empty=~foil, edges_us=edges, exposure_ratio=1.)
    _, counts, _, _, bo, bs = next(backgrounds([path]))[0]
    np.testing.assert_allclose(bo/counts, scale, atol=.002)
    shift = np.angle(bs @ np.exp(1j*phase[1:-1]))/frequency
    assert shift == pytest.approx(delay, abs=.05)
