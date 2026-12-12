import os
from pathlib import Path

import numpy as np
import pytest

import nereids


def _isotope():
    return nereids.create_resonance_data(26, 56, 55, 1e-5, [(50.0, 0.5, 0.15, 0.8)], formalism="slbw")


def test_measured_edges_and_reference_only_geometry(tmp_path):
    counts = np.array([10, 20, 30, 40])
    for edges in (None, [101, 102, 103, 104]):
        with pytest.raises(nereids.CountsFitError, match="edges"):
            nereids.fit_counts(counts, counts, edges, [])
    with pytest.raises(nereids.CountsFitError, match="edges"):
        nereids.fit_counts(counts, counts, energies=np.arange(4), isotopes=[])
    with pytest.raises(nereids.CountsFitError, match="calibrate_counts"):
        nereids.fit_counts(counts, counts, np.arange(100, 105), [], fit_energy_scale=True)

    calibration = nereids.Calibration.from_dict(dict(t0_us=0., flight_path_m=10., gaussian=[0., 0., 0.], covariance_roles=[], values=[], active_bounds=[], covariance=[]))
    spectrum = np.array([100])
    cube = spectrum[:, None, None]
    for fit, args in [(nereids.fit_counts, (spectrum, spectrum, [100., 101.], [])),
                      (nereids.map_counts, (cube, cube, [100., 101.], [])),
                      (nereids.fit_transmission, ([100.], [1.], [.01], [])),
                      (nereids.map_transmission, ([100.], cube, cube, []))]:
        for conflict in ({"t0_us": 0.}, {"flight_path_m": 10.}, {"delta_t_us": 0.},
                         {"delta_e_us": 0.}, {"delta_l_m": 0.}, {"resolution": object()}):
            with pytest.raises(ValueError, match="specify a calibration or instrument parameters"):
                fit(*args, calibration=calibration, **conflict)
    for fit, args in [(nereids.calibrate_counts, (spectrum, spectrum, [100., 101.], [])),
                      (nereids.calibrate_transmission, ([100.], [1.], [.01], []))]:
        with pytest.raises(ValueError, match="known temperature"):
            fit(*args, t0_us=0., flight_path_m=10., fit_temperature=True)

    options = dict(isotopes=[(_isotope(), 0.)], temperature_k=0., t0_us=0.,
                   fixed_log_beam={"knots_us": [99., 108.], "coefficients": [0.] * 4})
    def calibrate(**instrument):
        return nereids.calibrate_counts([100, 100], [100, 100], [99., 100., 101.],
                                        **options, **instrument)[0].as_dict()
    gaussian = calibrate(flight_path_m=10., delta_t_us=.6, delta_l_m=.01, delta_e_us=.7)
    assert gaussian["gaussian"] == pytest.approx([.6, .01, .7])
    table = tmp_path / "delay.txt"
    table.write_text("triangular\n-----\n50.0 0\n-1 0\n0 1\n1 0\n\n100.0 0\n-1 0\n0 1\n1 0\n")
    record = calibrate(resolution=nereids.load_resolution(str(table), 10.))
    assert record["flight_path_m"] == 10.
    assert record["ref_energies"] == [50., 100.]


def test_fixed_transmission_normalization_and_pixel_errors():
    edges = [100.0, 101.0]
    kwargs = dict(flight_path_m=10, c=2, baseline=True, fit_b1=False, fit_b2=False, b0_bounds=(0.01, 2.0), fixed_log_beam={"knots_us": [99., 108.], "coefficients": [0.0] * 4})
    fit = nereids.fit_counts([80], [100], edges, [], **kwargs)
    assert fit.normalization[0] == pytest.approx(0.4)
    assert fit.half_deviance == pytest.approx(0.0, abs=1e-11)
    assert fit.degrees_of_freedom == 0
    expected = nereids.predict_counts(edges, [np.log(100.)], [], flight_path_m=10.,
                                      c=2, normalization=(.4,0.,0.), fixed_log_beam=kwargs["fixed_log_beam"])
    np.testing.assert_allclose(expected, [[100.], [80.]])
    for cal in (False, True):
        func = nereids.calibrate_counts if cal else nereids.fit_counts
        # An active lower bound requires a gain update before convergence.
        options = dict(kwargs, b0_bounds=(.6, 2.))
        if cal:
            options["t0_us"] = 0.
        with pytest.raises(nereids.CountsDidNotConverge) as initial:
            func([80], [100], edges, [], **options, b0_init=1.17, progress=lambda *_: True)
        start = dict(zip(initial.value.parameter_names, initial.value.parameters))
        assert start["normalization coefficient 1"] == 1.17
        assert start["beam gain"] == pytest.approx(np.log(100.))
        for cancelled, limit in ((False, 1), (True, 10)):
            history = []
            def report(iteration, statistic, change):
                history.append((iteration, statistic, change))
                return cancelled and iteration == 1
            with pytest.raises(nereids.CountsDidNotConverge) as stopped:
                func([80], [100], edges, [], **options, progress=report, max_iter=limit)
            err = stopped.value
            assert history[0][2] == 0. and history[-1][2] > 0.
            assert err.iterations == history[-1][0] == 1
            assert not err.no_progress and err.insensitive == []
            assert err.statistic == history[-1][1] and err.cancelled == cancelled
            assert err.moving and len(err.parameters) == len(err.parameter_names) == len(err.active_bounds)
    with pytest.raises(nereids.CountsFitError) as invalid:
        nereids.fit_counts([80], [100], edges, [], flight_path_m=10.,
                          normalization=[-1., 0., 0.], fixed_log_beam={"knots_us": [99., 108.], "coefficients": [0.] * 4})
    assert (invalid.value.arm, invalid.value.time_us, invalid.value.value) == ("sample", 100.5, -1.)
    result = nereids.map_counts([[[80, 0]]], [[[100, 0]]], edges, [], **kwargs)
    assert result.statistic_map[0, 0] == pytest.approx(fit.statistic)
    assert result.n_converged == 1
    assert result.n_failed == 1
    assert isinstance(result.errors[0, 1], nereids.CountsFitError)
    assert "no included counts" in str(result.errors[0, 1])
    assert result.fits[0, 0].normalization[0] == pytest.approx(0.4)

    sample, beam = np.array([115, 103, 106]), np.array([102, 104, 108])
    options = dict(flight_path_m=10., fixed_log_beam={"knots_us": [99., 108.], "coefficients": [0.] * 4}, fix_densities=True,
                   temperature_k=0., open_beam_background_shape=[1., 2., 4.],
                   open_beam_background_scale=2., sample_background_shape=[5., 1., 2.],
                   sample_background_scale=3.)
    args = ([100., 101., 102., 103.], [(_isotope(), 0.)])
    single = nereids.fit_counts(sample, beam, *args, **options)
    lean = nereids.map_counts(sample[:, None, None], beam[:, None, None], *args, **options)
    assert lean.fits[0, 0].expected_open == lean.fits[0, 0].expected_sample == []
    mapped = nereids.map_counts(sample[:, None, None], beam[:, None, None], *args, keep_map_spectra=True, **options)
    for fit in [single, mapped.fits[0, 0]]:
        np.testing.assert_allclose(fit.expected_open, beam, rtol=1e-7)
        np.testing.assert_allclose(fit.expected_sample, sample, rtol=1e-7)
        assert fit.fitted_background == pytest.approx([2., 3.])
    cal, statistics = nereids.calibrate_counts(sample, beam, *args, t0_us=0., **options)
    assert cal.flight_path_m == 10.
    assert statistics["deviance"] == pytest.approx(single.statistic)

    beam = np.full((1, 1, 3), 100)
    seen = []
    def stop(done, total):
        seen.append((done, total))
        return done == 1
    options = dict(flight_path_m=10., fixed_log_beam={"knots_us": [99., 108.], "coefficients": [0.] * 4})
    result = nereids.map_counts(beam, beam, [100., 101.], [], progress=stop, **options)
    assert seen == [(0, 3), (1, 3)]
    assert not result.complete and result.n_converged == 1 and result.n_failed == 0
    assert result.fits[0, 1] is None
    seen.clear()
    def finish(done, total):
        seen.append((done, total))
        return done == total
    result = nereids.map_counts(beam, beam, [100., 101.], [], progress=finish, **options)
    assert seen == [(0, 3), (1, 3), (2, 3), (3, 3)]
    assert result.complete and result.n_converged == 3

    def interrupt(*args):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        nereids.map_counts(beam, beam, [100., 101.], [], progress=interrupt, **options)


@pytest.mark.skipif(os.getenv("NEREIDS_COUNTS_COVERAGE") != "1", reason="slow: 160 joint thermometry fits")
def test_joint_density_temperature_coverage():
    path = Path(__file__).resolve().parents[1] / "crates/nereids-counts/src/model_tests/thermal_counts.csv"
    means = np.loadtxt(path, delimiter=",")
    edges = np.linspace(98, 106, 33)
    isotope = _isotope()
    rng = np.random.default_rng(17531)
    covered = np.zeros(2, dtype=int)
    for _ in range(160):
        open_beam, sample = rng.poisson(means).T
        fit = nereids.fit_counts(sample, open_beam, edges, [(isotope, 0.00014)],
                                 temperature_k=350, fit_temperature=True, flight_path_m=10,
                                 fixed_log_beam={"knots_us": [99., 108.], "coefficients": [np.log(2e6)] * 4})
        covered += [abs(fit.densities[0] - 0.00015) <= fit.uncertainties[0],
                    abs(fit.temperature_k - 400) <= fit.temperature_uncertainty]
    assert np.all((covered >= 88) & (covered <= 129)), covered


@pytest.mark.skipif(not os.getenv("NEREIDS_COUNTS_CUBE"), reason="open: measured counts cube requires the external NEREIDS_COUNTS_CUBE fixture")
def test_measured_counts_cube():
    with np.load(os.environ["NEREIDS_COUNTS_CUBE"], allow_pickle=False) as cube:
        isotope = nereids.load_endf_file(str(cube["endf_file"].item()))
        result = nereids.map_counts(cube["sample_counts"], cube["open_beam_counts"],
                                    cube["tof_edges_us"], [(isotope, float(cube["density_start"]))],
                                    c=float(cube["exposure_ratio"]), flight_path_m=float(cube["flight_path_m"]))
    assert result.n_converged > 0
    assert np.all(result.half_deviance_map[result.converged_map] >= 0)


def test_measured_histogram_requires_recorded_edges():
    filename = Path(__file__).parent / "data/venus/aggregated_hf_120min.npz"
    with np.load(filename) as archive:
        sample, beam = archive["sample_counts"], archive["open_beam_counts"]
        with pytest.raises(nereids.CountsFitError, match="edges"):
            nereids.fit_counts(sample, beam, archive["energies_ev"], [])
        if edges_file := os.getenv("NEREIDS_MEASURED_EDGES"):
            measured_edges = np.load(edges_file, allow_pickle=False)
            isotope = nereids.load_endf_file(str(Path(__file__).parent / "data/endf/Hf-177.endf"))
            result = nereids.fit_counts(sample[::-1], beam[::-1], measured_edges,
                                        [(isotope, 1e-5)], c=float(archive["pc_ratio"]),
                                        flight_path_m=25, delta_t_us=0.5, delta_l_m=0.005)
            assert 1e-5 < result.densities[0] < 1e-4


def test_grouped_fixed_density_has_held_covariance():
    group = nereids.IsotopeGroup.from_data("mixture", [(_isotope(), 0.25), (_isotope(), 0.75)])
    result = nereids.fit_counts([100], [100], [100, 101], groups=[group],
                                initial_densities=[0.0], fix_densities=True,
                                temperature_k=0, flight_path_m=10, fixed_log_beam={"knots_us": [99., 108.], "coefficients": [0.0] * 4})
    assert result.densities == [0.0]
    assert result.roles[0] == "density group 1 (Z=26, A=56 + Z=26, A=56)"
    assert np.asarray(result.covariance).shape == (len(result.roles), len(result.roles))
    assert np.isnan(result.covariance[0]).all()
    assert result.statistic == pytest.approx(2 * result.half_deviance)
    assert result.expected_sample == pytest.approx([100])
    assert result.beam_shape_held
    assert result.max_grid_shift == pytest.approx(0.)
    coeff = nereids.fit_open_beam_shape(np.full(8, 100), np.arange(99., 108.), flight_path_m=10.)
    assert coeff["knots_us"] == [99., 107.]
    with pytest.raises(nereids.CountsFitError, match="Refit the open-beam shape"):
        nereids.fit_counts([1]*8, [1]*8, np.arange(99., 108.), [], flight_path_m=10., fixed_log_beam=coeff["coefficients"])
    np.testing.assert_allclose(np.exp(coeff["coefficients"]), np.full(4, 100.), rtol=1e-7)

    edges = np.arange(99., 108.)
    energy = lambda t: .5 * 1.67492749804e-27 * 1e14 / (1.602176634e-19 * t**2)
    group = nereids.IsotopeGroup.from_data("Fe", [(_isotope(), 1.)])
    settings = dict(groups=[group], initial_densities=[0.], fix_densities=True,
                    temperature_k=0., flight_path_m=10.)
    sample = np.full(8, 80)
    sample[[0, 2, 7]] = 999
    fit = nereids.fit_counts(sample, np.full(8, 100), edges, **settings,
                             excluded=[False, False, True, False, False, False, False, False],
                             fit_energy_range=(energy(106.), energy(100.)),
                             fixed_log_beam={"knots_us": [99., 108.], "coefficients": [0.] * 4}, normalization=[(1., .1, 2.), 0., 0.])
    assert fit.normalization[0] == pytest.approx(.8)
    assert fit.statistic == pytest.approx(0., abs=1e-10)
    trend = np.arange(-7, 8, 2)
    beam = np.stack((100 + trend, 50 - trend), axis=-1)[:, None, :]
    mapped = nereids.map_counts(beam, beam, edges, **settings, interior_knots=2, shared_beam_shape=True, keep_map_spectra=True)
    np.testing.assert_array_equal(mapped.converged_map, [[True, True]])
    for pixel, level in enumerate([100., 50.]):
        fit = mapped.fits[0, pixel]
        assert fit.densities == [0.]
        assert len(fit.beam_coefficients) == 6
        np.testing.assert_allclose(fit.expected_open, np.full(8, level), rtol=1e-6)


def test_counts_bindings_receive_numpy(monkeypatch):
    from nereids import counts
    calls = []
    def capture(mode, sample, beam, *options):
        assert isinstance(sample, np.ndarray) and sample.dtype == np.uint64
        assert isinstance(beam, np.ndarray) and beam.dtype == np.uint64
        calls.append(sample.copy())
        records = [(None, None)] * len(sample)
        return (records, True) if mode == "map" else records
    monkeypatch.setattr(counts, "_counts", capture)
    y = np.arange(6, dtype=np.uint64)[::2]
    counts.fit_counts(y, y, range(4), [])
    counts.calibrate_counts(y, y, range(4), [], t0_us=0., flight_path_m=10.)
    counts.map_counts(y[:, None, None], y[:, None, None], range(4), [])
    for row in calls:
        np.testing.assert_array_equal(row, y[None, :])
