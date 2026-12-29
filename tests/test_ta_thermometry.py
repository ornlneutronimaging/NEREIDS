import nereids as nr
import numpy as np
import pytest


@pytest.mark.server(tier="slow", reason="calibrate and fit paired counts with a moderator pulse")
def test_tantalum_thermometry():
    from examples.thermometry.thermo_recipe import read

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
    pulse = [fixed(v) for v in (.55, 0., .28, .15, 0., 0.)]
    cfg.instrument = {"Moderator": dict(energy_bounds=[5., 300.], grid_shape=[32, 129], shape=pulse)}
    pairs = []
    for effective in (308.323993, 902.790987):
        cfg.spectrum.temperature = fixed(effective)
        open_counts, sample = analysis.predict_bins(ds, items, cfg, beam)
        pairs.append((sample.round(), open_counts.round(), edges, 1., *cfg.background_shapes))
    readings = read(ta, 300., pairs)
    np.testing.assert_allclose(readings[:, 0], [300., 900.], atol=3.)
