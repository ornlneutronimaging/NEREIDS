"""First-hit adapters and map profiling on retained independent raw counts."""
import json
from pathlib import Path
import numpy as np
import pytest
import nereids as n

HERE = Path(__file__).parent / 'data' / 'sammy-ta181'


def setup():
    truth = json.loads((HERE / 'lattice_chain_reference.json').read_text())
    raw = json.loads((HERE / 'first_hit_reference.json').read_text())
    edges = np.asarray(truth['edges_us'])
    shutters = [(edges[k], edges[k+20], raw['triggers']) for k in range(0, 300, 20)]
    known = n.Value.known
    material = n.Material(
        isotopes=[(n.load_endf_file(str(HERE / 'Ta-181-mf2.endf')), known(truth['density_per_barn']))],
        temperature_k=n.Value.fitted(1000.0), lattice=n.PhononSpectrum.debye(240.0))
    calibration = n.Calibration(t0_us=known(0), flight_path_m=known(25),
        pulse=n.Pulse(alpha0=known(0), alpha1=known(2), beta0=known(0), beta1=known(.5),
                      r=known(.2), fwhm_squared_us2=known(0), energy_span_ev=(.3, 1000)))
    return truth, raw, edges, shutters, material, calibration


def test_cropped_first_hit_counts_keep_history_and_recover_temperature():
    truth, raw, edges, shutters, material, calibration = setup()
    known = n.Value.known
    # Leave four preceding bins out of the fit; retain their counts in the risk set.
    inputs = dict(open_counts=raw['open'][4:], sample_counts=raw['sample'][4:], pixels=1.,
        background=[known(0)]*3, gamma_transmission=known(1), material=material,
        open_first_hit=n.FirstHit(shutters, sum(raw['open'][:4])),
        sample_first_hit=n.FirstHit(shutters, sum(raw['sample'][:4])))
    def fit(**changes):
        region = n.Region(**(inputs | changes))
        return n.fit_counts(n.Measurement(time_edges_us=edges[4:], charge_ratio=1.,
                            normalization=known(1), regions=[region]), calibration)
    result = fit()
    assert result.converged, result.unconverged
    # Fixed ceiling for this frozen synthetic case, independent of fitted
    # covariance. This is not an experimental accuracy claim.
    assert abs(result.regions[0].temperature_k-truth['runs'][1]['temperature_k']) < .5
    for changes in [dict(pixels=2), dict(open_live=[1.]*296),
                    dict(open_first_hit=n.FirstHit(shutters)),
                    dict(sample_first_hit=n.FirstHit(shutters, raw['triggers']+1))]:
        with pytest.raises(ValueError):
            fit(**changes)
    with pytest.raises((TypeError, OverflowError)):
        n.FirstHit([(800., 950., 1.5)])


@pytest.mark.parametrize("poisson_open", [False, True])
def test_first_hit_map_profiles_the_same_shared_normalization_as_joint_counts(poisson_open):
    _, raw, edges, shutters, material, calibration = setup()
    known, fitted = n.Value.known, n.Value.fitted
    # Reuse the recorded open spectrum for a numerical equivalence check.
    # This is not an independent ensemble or a covariance-coverage claim.
    open_counts = np.asarray(raw['open'], float)[:, None, None].repeat(2, axis=2)
    sample_counts = np.stack([raw['sample'], raw['open']], axis=-1)[:, None, :].astype(float)
    metadata = n.MapFirstHit(shutters)
    open_metadata = metadata
    if poisson_open:
        # The ordinary count mode estimates its dispersion; the first-hit
        # sample retains unit weight. Check profiling with these different laws.
        rng = np.random.default_rng(20261205)
        open_counts = rng.poisson(rng.gamma(5e7/4., 4., (300, 1, 2))).astype(float)
        open_metadata = None
    kwargs = dict(time_edges_us=edges, open_counts=open_counts, sample_counts=sample_counts,
        excluded=np.zeros((1, 2), bool), sample=np.array([[True, False]]), empty=np.array([[False, True]]),
        material=material, charge_ratio=1., normalization=fitted(1), background=[known(0)]*3,
        open_first_hit=open_metadata, sample_first_hit=metadata)
    mapped = n.fit_map(n.MapMeasurement(**kwargs), calibration)
    assert mapped.converged, mapped.unconverged
    acquisition = n.FirstHit(shutters)
    regions = [n.Region(open_counts=open_counts[:, 0, k], sample_counts=sample_counts[:, 0, k],
        pixels=1., background=[known(0)]*3, gamma_transmission=known(1),
        material=material if k == 0 else None, open_first_hit=None if poisson_open else acquisition, sample_first_hit=acquisition)
        for k in range(2)]
    joint = n.fit_counts(n.Measurement(time_edges_us=edges, charge_ratio=1.,
                                     normalization=fitted(1), regions=regions), calibration)
    assert joint.converged, joint.unconverged
    sd = np.sqrt(np.diag(joint.covariance))
    assert abs(mapped.temperature_k[0, 0]-joint.regions[0].temperature_k) <= .01*sd[0]
    assert abs(mapped.normalization-joint.normalization) <= .01*sd[1]
    assert abs(mapped.temperature_sd_k[0, 0]/sd[0]-1) < 1e-3
    assert all(r.overdispersion[1] is None and r.likelihood_weights[1] == 1 for r in joint.regions)
    if poisson_open:
        assert all(r.overdispersion[0] > 2 for r in joint.regions)
    else:
        assert all(r.overdispersion[0] is None for r in joint.regions)
    for changes in [dict(binning=2), dict(empty=np.ones((1, 2), bool)),
                    dict(sample_live=np.ones_like(open_counts)),
                    dict(open_first_hit=n.MapFirstHit(shutters, np.zeros((2, 2), np.uint64)))]:
        with pytest.raises(ValueError):
            n.fit_map(n.MapMeasurement(**(kwargs | changes)), calibration)
