"""Numerical-reference generation must measure precision, not assume it."""
from pathlib import Path
import importlib

import numpy as np
import pytest


@pytest.fixture
def reference(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent / 'data' / 'sammy-ta181'))
    return importlib.import_module('counts_reference')


def test_sample_transmission_is_evaluated_on_each_refined_grid(reference, monkeypatch, tmp_path):
    import generate_phase1 as g

    grids = {0: ['10.0', '4.0', '1.0'], 1: ['10.0', '6.0', '4.0', '2.0', '1.0']}
    monkeypatch.setattr(reference, 'nodes', lambda level: (grids[level], np.ones(len(grids[level]))))
    calls = []

    def run(exe, work, name, spec, keep):
        calls.append((spec['kelvin'], spec['energies']))
        return ['0.5'] * len(spec['energies']), g.SAMMY_BUILD

    monkeypatch.setattr(g, 'run_case', run)
    reference.sammy_transmission(tmp_path / 'unused', tmp_path, jobs=1, keep=False)
    for kelvin in reference.TEMPERATURES:
        for grid in grids.values():
            assert (kelvin, grid) in calls, 'sample refinement needs actual SAMMY values at the refined energies'


def test_derivative_reference_retains_step_and_grid_errors(reference, monkeypatch):
    def counts(energies, weights, transmission, edges, p):
        # Exact nonlinear parameter dependence and a known grid-dependent error.
        return np.array([np.sum(p*p+p), np.sum(p*p*p+p)]) + weights[0] * p.sum()

    monkeypatch.setattr(reference, 'counts', counts)
    grid = (np.array([1.0]), np.array([0.0]), np.array([0.5]))
    finer = (np.array([1.0]), np.array([1e-8]), np.array([0.5]))
    result = reference.jacobian([grid, finer], np.array([0.0, 1.0, 2.0]))
    assert result.values.shape == (2, len(reference.NAMES))
    np.testing.assert_allclose(result.values[0], 2*reference.NOMINAL+1, atol=1e-5)
    np.testing.assert_allclose(result.values[1], 3*reference.NOMINAL**2+1, rtol=1e-3)
    assert result.step_error.shape == result.values.shape
    assert result.grid_error.shape == result.values.shape
    assert np.all(np.isfinite(result.step_error))
    assert np.all(result.grid_error >= 0)
    assert np.any(result.grid_error > 0)


def test_missing_derivative_refinement_is_not_zero_error(reference, monkeypatch):
    monkeypatch.setattr(reference, 'counts', lambda e, w, t, edges, p: np.array([p.sum()]))
    grid = (np.array([1.0]), np.array([1.0]), np.array([0.5]))
    result = reference.jacobian([grid, None], np.array([0.0, 1.0]))
    assert result.grid_error is None


@pytest.mark.parametrize('left,right', [([], []), ([float('nan')], [0.0]), ([0.0], [float('inf')]), ([1.0], [])])
def test_invalid_refinement_cannot_supply_a_precision_estimate(reference, left, right):
    import generate_phase1 as g
    with pytest.raises((ValueError, SystemExit)):
        g.largest(left, right)


def valid_precision(reference):
    import copy
    record = reference.error_estimate(grid=1e-8, sammy=2e-8, step=0.0, tail=0.0)
    return {
        'schema_version': 1,
        'counts': {name: copy.deepcopy(record) for name in ('open', *reference.TEMPERATURES)},
        'derivatives': {f'{run}_{name}': copy.deepcopy(record)
                        for run in ('open', '300', '1100') for name in reference.NAMES},
    }


@pytest.mark.parametrize('value', [None, -1.0, float('nan'), float('inf')])
def test_unmeasured_or_invalid_precision_is_not_publishable(reference, value):
    document = valid_precision(reference)
    document['counts']['300']['grid'] = value
    with pytest.raises(ValueError):
        reference.validate_precision(document)


def test_precision_columns_must_match_the_reference(reference):
    document = valid_precision(reference)
    reference.validate_precision(document)
    document['counts']['301.5'] = document['counts'].pop('301')
    with pytest.raises(ValueError, match='temperature stencil'):
        reference.validate_precision(document)
    document = valid_precision(reference)
    document['derivatives'].pop('300_t0')
    with pytest.raises(ValueError, match='parameters'):
        reference.validate_precision(document)


def test_precision_sum_uses_the_same_component_order_as_the_rust_reader(reference):
    # Python's compensated sum can differ from sequential IEEE-754 addition.
    record = reference.error_estimate(grid=1e16, sammy=1.0, step=1.0, tail=0.0)
    assert record['total'] == ((1e16 + 1.0) + 1.0) + 0.0
    document = valid_precision(reference)
    document['counts']['300'] = dict(reversed(list(record.items())))
    reference.validate_precision(document)


def test_a_local_sammy_rebuild_requires_a_matching_pinned_identity(reference, tmp_path):
    import hashlib
    import json
    import generate_phase1 as g

    exe = tmp_path / 'binary'
    exe.write_bytes(b'identity test; not executable')
    manifest = tmp_path / 'build.json'
    identity = {'source_commit': g.SAMMY_SOURCE_COMMIT, 'version': g.SAMMY_BUILD,
                'executable_sha256': hashlib.sha256(exe.read_bytes()).hexdigest(),
                'executable_md5': hashlib.md5(exe.read_bytes()).hexdigest()}
    with pytest.raises(ValueError, match='manifest'):
        g.verified_build(exe)
    manifest.write_text(json.dumps(identity))
    assert g.verified_build(exe, manifest)['source_commit'] == g.SAMMY_SOURCE_COMMIT
    for field in identity:
        altered = dict(identity, **{field: 'mismatch'})
        manifest.write_text(json.dumps(altered))
        with pytest.raises(ValueError, match=field):
            g.verified_build(exe, manifest)


def test_writer_retains_complete_precision_and_binds_output_hashes(reference, monkeypatch, tmp_path):
    import hashlib
    import json
    import generate_phase1 as g

    monkeypatch.setattr(g, 'verified_build', lambda *args: {'source_commit': g.SAMMY_SOURCE_COMMIT, 'executable_sha256': 'test-double'})
    # This schema test replaces the numerical kernels; their optional runtime
    # packages need not be installed in the bindings test environment.
    monkeypatch.setattr(importlib.metadata, 'version', lambda name: f'test-{name}')
    monkeypatch.setattr(reference, 'nodes', lambda level: (['4.0', '3.0'], np.array([0.5, 0.5])))
    monkeypatch.setattr(reference, 'bin_edges', lambda: (np.array([1., 2., 3.]), np.array([4., 3.])))
    monkeypatch.setattr(reference, 'sammy_transmission', lambda *args: {
        (level, nxtra, k): np.array([0.5, 0.6]) + level*1e-8 + (nxtra-3)*1e-9
        for level, nxtra in [(0, 3), (1, 3), (0, 7)] for k in reference.TEMPERATURES})

    def counts(e, w, t, edges, p, tail=36.0):
        return np.array([np.sum(w*t), 2*np.sum(w*t)]) * (1+0.01*p.sum()) + (tail-36)*1e-10

    monkeypatch.setattr(reference, 'counts', counts)
    output = tmp_path / 'result'
    reference.write(tmp_path / 'binary', tmp_path / 'work', 1, False, output)
    document = json.loads((output / 'p1b_precision.json').read_text())
    reference.validate_precision(document)
    assert document['software'] == {name: f'test-{name}' for name in ('numpy', 'scipy', 'numba')}
    assert document['counts']['300']['grid'] > 0
    assert document['counts']['300']['sammy'] > 0
    assert document['counts']['open']['sammy'] == 0
    for name, expected in document['outputs_sha256'].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == expected
    with pytest.raises(ValueError, match='already exists'):
        reference.write(tmp_path / 'binary', tmp_path / 'work', 1, False, output)


def test_derivative_steps_resolve_a_weak_signal_above_evaluation_roundoff(reference, monkeypatch):
    slope = 0.0123456789

    def counts(e, w, t, edges, p):
        # A linear oracle with a known evaluation precision, as for a small
        # derivative of a large count prediction. Halving below the precision
        # floor can give a false zero derivative.
        return np.array([np.round(1000.0 + slope*p.sum(), 10)])

    monkeypatch.setattr(reference, 'counts', counts)
    grid = (np.array([1.0]), np.array([1.0]), np.array([0.5]))
    result = reference.jacobian([grid, grid], np.array([0.0, 1.0]))
    np.testing.assert_allclose(result.values, slope, rtol=1e-3, atol=0.0)


def test_sammy_output_requires_finite_matching_energies(reference, monkeypatch, tmp_path):
    import types
    import generate_phase1 as g

    exe = tmp_path / 'binary'
    exe.write_bytes(b'test identity; never executed')

    def run(*args, **kwargs):
        row = ['0.0'] * (g.TRANSMISSION_COLUMN+1)
        row[0] = 'nan'
        row[g.TRANSMISSION_COLUMN] = '0.5'
        (kwargs['cwd'] / 'SAMMY.LST').write_text(' '.join(row)+'\n')
        return types.SimpleNamespace(returncode=0, stdout='Normal finish to SAMMY', stderr='')

    monkeypatch.setattr(g.subprocess, 'run', run)
    monkeypatch.setattr(g, 'check_lpt', lambda *args: g.SAMMY_BUILD)
    with pytest.raises((ValueError, SystemExit), match='energy'):
        g.run_case(exe, tmp_path / 'work', 'nan-energy', {'energies': ['4.0'], 'inp': 'test'}, False)
