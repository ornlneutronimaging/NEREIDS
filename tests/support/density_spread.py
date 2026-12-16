import numpy as np
import pytest

import nereids


def check_spread(isotope, times, values, sigma, arms):
    split = values[:, None, None] ** np.array([.7, 1.3])
    def spread(noise):
        return nereids.map_transmission(times, split, np.broadcast_to(noise[:, None, None], split.shape),
                                        **arms)._report.provenance.thickness
    observed = spread(sigma)
    assert observed.pixels == 2 and "not checked for uneven thickness" in observed.status
    assert "0.5 statistical" in observed.status
    density, = observed.density_sd
    assert density.name == "density of Fe-56" and density.sd == pytest.approx(.3*.00015, rel=1e-4)
    regional = nereids.fit_transmission(times, split.mean(axis=(1,2)), sigma/np.sqrt(2.), isotope,
                         family="none", temperature_k=0., t0_us=0., flight_path_m=10., normalization=(1., 0., 0.))
    assert "no fitted map" in regional.provenance.thickness.status
    xs = -np.log(values)/.00015
    model = np.exp(-xs*regional.densities[0])
    slope = -xs*model
    projection = slope @ (0.5*model*(xs*.3*.00015)**2) / (slope @ slope)
    effect, = observed.shifts
    assert effect.shift == pytest.approx(projection, rel=2e-4)
    assert effect.statistical_sd == pytest.approx(regional.uncertainties[0], rel=1e-5)
    assert effect.flagged and not spread(sigma*1000).shifts[0].flagged
    edges = np.linspace(97., 107., 42)
    beam = np.broadcast_to([10_000_000, 30_000_000], (41, 2))
    sample = np.empty_like(beam)
    options = dict(c=1., family="none", t0_us=0., flight_path_m=10., temperature_k=0.,
                   normalization=[1., 0., 0.])
    for i, n in enumerate([.000135, .000165]):
        predicted = nereids.predict_counts(edges, beam[:, i], [(isotope[0][0], n)], **options)
        sample[:, i] = np.rint(predicted[1])
    counts = nereids.map_counts(sample[:, None, :], beam[:, None, :], edges, isotope, detect_pixels=False, **options)
    pooled = nereids.fit_counts(sample.sum(1), beam.sum(1), edges, isotope, **options)
    assert any("Possible pooled shift" in s for s in counts.result_notes["cautions"])
    assert any("Observed spread" in s for s in counts.result_notes["details"])
    weighted, = counts._report.provenance.thickness.shifts
    assert weighted.flagged and weighted.shift == pytest.approx(pooled.densities[0] - .0001575, rel=.05)
