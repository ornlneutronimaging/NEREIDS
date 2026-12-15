import numpy as np
import pytest

import nereids
from support.transmission_reference import _reference


def _moderator_calibration(counts_path, index, truth, *, precise=True):
    isotopes, _, _, _ = _reference()
    edges = np.arange(100., 105.01, .5)
    common = dict(family="moderator", extend_response_nearest=True, temperature_k=0., flight_path_m=10., grid=(5., 300., 2, 32))
    shape = [.48, .27, .2, 0., 0., 0.]
    shape[index] = truth
    if counts_path:
        common["c"] = 1.
        if precise:
            common.update(nodes_per_bin=8, pre_origin_limit=1e-10)
        opened, sample = nereids.predict_counts(
            edges, 1e9*np.diff(edges), isotopes, fix_densities=True, shape=shape, t0_us=0., **common)
        args = (np.floor(sample), np.floor(opened), edges, isotopes)
        calibrate = nereids.calibrate_counts
    else:
        dummy = np.full(len(edges)-1, 500_000_000)
        sigma = np.full(len(dummy), .001)
        common["bin_edges_us"] = edges
        data = nereids.fit_transmission(None, dummy, sigma, isotopes,
                                        fix_densities=True, shape=shape, t0_us=0., **common)
        args = (None, data.predicted, sigma, isotopes)
        calibrate = nereids.calibrate_transmission

    def recover(start, bound):
        shape[index] = (start, 0., 1.)
        origin = (.001, -.1, .1) if truth == 0. else 0.
        cal, stats = calibrate(*args, t0_us=origin, shape=shape, **common)
        assert stats["threads_used"] == 1
        tolerance = 2e-6 if precise else 2e-5
        assert cal.as_dict()["values"][-1] == pytest.approx(truth if bound == "free" else 0., abs=tolerance)
        assert cal.active_bounds == (["free", bound] if truth == 0. else [bound])
        if bound == "lower":
            assert stats["errors_conditional"] and cal.covariance_roles[-1] in stats["bound_parameters"]
            assert stats["degrees_of_freedom"] == len(edges) - 4
        assert abs(cal.t0_us) < 1e-6

    return recover


def _pre_origin_calibration(storage_tail):
    material = nereids.create_resonance_data(26, 56, 55., 1e-5, [(195., .5, .3, 2.)], formalism="slbw")
    isotopes = [(material, .00015)]
    edges = 127.8 + .16*np.arange(12)
    dummy = np.full(11, 1_600_000)
    sigma = np.full(11, 1e-5)
    options = dict(family="moderator", extend_response_nearest=True, flight_path_m=25., temperature_k=0., grid=(5., 300., 3, 32))
    limit = storage_tail * (1 + 1e-6)
    for rate in [.102, .098]:
        truth = (.48, .27, rate, .13, 0., 0.)
        predicted = nereids.fit_transmission(None, dummy, sigma, isotopes, bin_edges_us=edges,
                                             fix_densities=True, shape=truth, t0_us=0., **options).predicted
        opened, sample = nereids.predict_counts(
            edges, 1e8*np.diff(edges), isotopes, c=1., fix_densities=True, shape=truth, t0_us=0.,
            **options)
        fit = dict(**options, pre_origin_limit=limit,
                   shape=(.48, .27, (.1, .08, .2), .13, 0., 0.))
        def transmission():
            return nereids.calibrate_transmission(None, predicted, sigma, isotopes, bin_edges_us=edges, t0_us=0., **fit)
        def paired():
            return nereids.calibrate_counts(np.rint(sample), np.rint(opened),
                                            edges, isotopes, c=1., t0_us=0., **fit)
        for call, error in [(transmission, nereids.TransmissionPreOriginLimitError),
                            (paired, nereids.CountsPreOriginLimitError)]:
            if rate > .1:
                cal, _ = call()
                assert cal.as_dict()["values"][0] == pytest.approx(rate, abs=2e-5)
            else:
                with pytest.raises(error, match="pressing against the pre-origin limit") as stop:
                    call()
                assert str(stop.value) == stop.value.summary
                assert "127.800000" in stop.value.detail and "pre_origin_limit" in stop.value.detail
                assert stop.value.pre_origin_limit == limit
                assert stop.value.fraction > limit
                assert stop.value.time_us == edges[0]
                assert stop.value.bin_end_us == edges[1]
                fit["shape"] = (.48, .27, (.1, .08, .1), .13, 0., 0.)
                with pytest.raises(error, match="pressing against the pre-origin limit"):
                    call()
                if call is paired:
                    fit["shape"] = (.48, .27, (.15, .08, .2), .13, 0., 0.)
                    fit["max_iter"] = 12
                    with pytest.raises(error, match="pressing against the pre-origin limit"):
                        call()
                fit["shape"] = (.48, .27, (.1, .08, .2), .13, 0., 0.)
