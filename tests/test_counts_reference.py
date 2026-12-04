"""Numerical-reference generation must measure precision, not assume it."""
from pathlib import Path
import copy
import importlib

import numpy as np
import pytest
from _fixtures import _refused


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
    monkeypatch.setattr(reference, 'hdf5_reader_identity', lambda *args: {})
    monkeypatch.setattr(reference, 'read_binary_transmission', lambda case, energies, values, kelvin, reader: (np.array(values, dtype=float), {}))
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


def test_derivative_refinement_resolves_a_narrow_smooth_response(reference, monkeypatch):
    width = 0.002
    monkeypatch.setattr(reference, 'NAMES', ('shape',))
    monkeypatch.setattr(reference, 'NOMINAL', np.array([1.0]))
    monkeypatch.setattr(reference, 'counts', lambda e, w, t, edges, p:
                        np.array([2 + np.arctan((p[0] - 1) / width)]))
    grid = (np.ones(1), np.ones(1), np.ones(1))
    result = reference.jacobian([grid, grid], np.array([0.0, 1.0]))
    step = result.steps[0]
    # The first passing three-step comparison needs thirteen halvings.
    assert step == 0.2 / 2**13
    exact = 1 / width
    error = abs(result.values[0, 0] - exact)
    # atan(x)/x differs from 1 by at most x**2/3 for positive x.
    assert error <= step**2 / (3 * width**3)
    assert error <= result.step_error[0, 0] <= 1e-3 * abs(result.values[0, 0])
    np.testing.assert_array_equal(result.grid_error, np.zeros((1, 1)))


def test_derivative_refinement_rejects_an_unresolved_smooth_response(reference, monkeypatch):
    monkeypatch.setattr(reference, 'NAMES', ('shape',))
    monkeypatch.setattr(reference, 'NOMINAL', np.array([1.0]))
    monkeypatch.setattr(reference, 'counts', lambda e, w, t, edges, p:
                        np.array([2 + np.arctan((p[0] - 1) / 1e-12)]))
    grid = (np.ones(1), np.ones(1), np.ones(1))
    with pytest.raises(SystemExit, match='shape: the central difference did not converge'):
        reference.jacobian([grid, grid], np.array([0.0, 1.0]))


def test_invalid_refinement_cannot_supply_a_precision_estimate(reference):
    import generate_phase1 as g
    for left, right in [([], []), ([float('nan')], [0.0]), ([0.0], [float('inf')]), ([1.0], [])]:
        _refused(f'{left} {right}', lambda: g.largest(left, right), (ValueError, SystemExit))


def valid_precision(reference):
    import copy
    record = reference.error_estimate(grid=1e-8, sammy=2e-8, step=0.0, tail=0.0)
    return {
        'schema_version': 1,
        'counts': {name: copy.deepcopy(record) for name in ('open', *reference.TEMPERATURES)},
        'derivatives': {f'{run}_{name}': copy.deepcopy(record)
                        for run in ('open', '300', '1100') for name in reference.NAMES},
    }


def test_unmeasured_or_invalid_precision_is_not_publishable(reference):
    for value in [None, -1.0, float('nan'), float('inf')]:
        document = valid_precision(reference)
        document['counts']['300']['grid'] = value
        _refused(f'grid {value}', lambda: reference.validate_precision(document))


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
    monkeypatch.setattr(reference, 'sammy_transmission', lambda *args, **kwargs: {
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
    assert set(document['outputs_sha256']) == {'p1b_counts.txt', 'p1b_counts_eps.txt', 'p1b_jacobian.txt'}
    assert set(document['sources_sha256']) == {'counts_reference.py', 'counts_kernel.py', 'generate_phase1.py', 'generate.py', 'Ta-181-mf2.endf'}
    for name, expected in document['outputs_sha256'].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == expected
    with pytest.raises(ValueError, match='already exists'):
        reference.write(tmp_path / 'binary', tmp_path / 'work', 1, False, output)


def test_derivative_steps_resolve_a_weak_signal_above_evaluation_roundoff(reference, monkeypatch):
    slope = 0.0123456789

    def counts(e, w, t, edges, p):
        # Linear oracle with a known evaluation precision: halving below the
        # precision floor can give a false zero derivative.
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


@pytest.fixture
def binary_case(reference, monkeypatch, tmp_path):
    import hashlib
    import types
    import generate_phase1 as g

    case = tmp_path / 'case'
    case.mkdir()
    for name in ('SAMMY.H5', 'SAMMY.LST', 'SAMMY.LPT', 'sammy.out', 'case.inp',
                 'data.dat', 'sammy.md5', g.ENDF_FILE):
        (case / name).write_bytes(b'test fixture')
    tool = tmp_path / 'h5dump'
    tool.write_bytes(b'test reader')
    reader = {'path': str(tool), 'sha256': hashlib.sha256(tool.read_bytes()).hexdigest()}
    state = {'theory': np.array([0.6543210987654, 0.1234567890123]),
             'experimental_data': np.array([1., 4., 1., 1.]),
             'experimental_condition_double_data': np.array([g.RADIUS_FM, 300., g.THICKNESS_PER_B]),
             'attribute': {}, 'dtype': 'H5T_IEEE_F64LE', 'bad_shape': False,
             'truncate': False, 'mutate': None}

    def run(command, **kwargs):
        assert kwargs['check'] is True and kwargs['timeout'] <= 60
        if '-a' in command:
            name = command[command.index('-a') + 1].rsplit('/', 1)[-1]
            expected = {'reaction_description': 'TRANSMISSION', 'data_column': 1,
                        'num_points_per_energy': 1, 'num_data_points': 2}
            value = state['attribute'].get(name, expected[name])
            if isinstance(value, str):
                dtype, data = 'H5T_STRING { STRSIZE 81; }', f'"{value}   "'
            else:
                dtype, data = 'H5T_STD_I32LE', str(value)
            stdout = f'ATTRIBUTE "{name}" {{ DATATYPE {dtype}\n DATASPACE SCALAR DATA {{ (0): {data} }} }}'
        else:
            name = command[command.index('-d') + 1].rsplit('/', 1)[-1]
            values = state[name]
            raw = values.astype('<f8').tobytes()
            Path(command[command.index('-o') + 1]).write_bytes(raw[:-1] if state['truncate'] else raw)
            n = len(values) + int(state['bad_shape'])
            stdout = f'DATATYPE {state["dtype"]}\n DATASPACE SIMPLE {{ ( {n} ) / ( {n} ) }}'
        if state['mutate']:
            (case / state['mutate']).write_bytes(b'changed during extraction')
        return types.SimpleNamespace(stdout=stdout, returncode=0)

    monkeypatch.setattr(reference.subprocess, 'run', run)
    return case, reader, state


def read_binary_case(reference, binary_case):
    case, reader, _ = binary_case
    return reference.read_binary_transmission(case, [4., 1.], [0.1234567890, 0.6543210988], 300., reader)


def test_binary_reader_preserves_values_below_lst_precision(reference, binary_case):
    values, record = read_binary_case(reference, binary_case)
    np.testing.assert_array_equal(values, binary_case[2]['theory'][::-1])
    assert values[0] != 0.1234567890
    assert set(record['files_sha256']) >= {'SAMMY.H5', 'SAMMY.LST', 'case.inp', 'sammy.md5'}


def test_binary_reader_rejects_incompatible_or_changed_case(reference, binary_case):
    _, _, state = binary_case
    pristine = copy.deepcopy(state)
    # 'changed' rewrites SAMMY.H5, so it runs last.
    for kind in ['energy', 'data', 'temperature', 'radius', 'thickness',
                 'nan', 'bound', 'lst', 'dtype', 'shape', 'size',
                 'reaction', 'column', 'points', 'length', 'changed']:
        state.clear()
        state.update(copy.deepcopy(pristine))
        _reject_binary_case(reference, binary_case, state, kind)


def _reject_binary_case(reference, binary_case, state, kind):
    if kind == 'energy':
        state['experimental_data'][0] = 1.001
    elif kind == 'data':
        state['experimental_data'][2] = 0.9
    elif kind in ('temperature', 'radius', 'thickness'):
        index = {'radius': 0, 'temperature': 1, 'thickness': 2}[kind]
        state['experimental_condition_double_data'][index] *= 1.01
    elif kind in ('nan', 'bound', 'lst'):
        state['theory'][0] = {'nan': float('nan'), 'bound': 1.01, 'lst': 0.5}[kind]
    elif kind == 'dtype':
        state['dtype'] = 'H5T_IEEE_F32LE'
    elif kind == 'shape':
        state['bad_shape'] = True
    elif kind == 'size':
        state['truncate'] = True
    elif kind == 'changed':
        state['mutate'] = 'SAMMY.H5'
    else:
        name, value = {'reaction': ('reaction_description', 'TOTAL'),
                       'column': ('data_column', 2), 'points': ('num_points_per_energy', 2),
                       'length': ('num_data_points', 3)}[kind]
        state['attribute'][name] = value
    _refused(kind, lambda: read_binary_case(reference, binary_case))


def test_binary_reader_requires_hdf5_and_unchanged_tool(reference, binary_case):
    case, reader, _ = binary_case
    (case / 'SAMMY.H5').unlink()
    with pytest.raises(FileNotFoundError):
        read_binary_case(reference, binary_case)
    Path(reader['path']).write_bytes(b'changed tool')
    with pytest.raises(ValueError, match='identity'):
        read_binary_case(reference, binary_case)


def test_binary_reader_validates_public_inputs(reference, binary_case):
    case, reader, _ = binary_case
    for energy, lst, temperature in [([], [], 300.), ([1., 4.], [.5, .5], 300.),
            ([4., 1.], [.5], 300.), ([[4., 1.]], [[.5, .5]], 300.), ([4., float('nan')], [.5, .5], 300.),
            ([4., 0.], [.5, .5], 300.), ([4., 1.], [.5, float('inf')], 300.), ([4., 1.], [.5, .5], float('nan'))]:
        _refused(f'{energy} {lst} {temperature}',
                 lambda: reference.read_binary_transmission(case, energy, lst, temperature, reader), match='inputs')


def test_missing_binary_reader_stops_before_sammy(reference, monkeypatch, tmp_path):
    import generate_phase1 as g

    def unexpected(*args, **kwargs):
        pytest.fail('SAMMY must not start without a binary reader')

    monkeypatch.setattr(reference.shutil, 'which', lambda name: None)
    monkeypatch.setattr(g, 'run_case', unexpected)
    with pytest.raises(ValueError, match='h5dump is required'):
        reference.sammy_transmission(tmp_path / 'sammy', tmp_path, 1, False)


def _integrated_lagrange_weights(reference, energies):
    """Independent high-precision integration of the three Lagrange bases."""
    from decimal import Decimal as D, localcontext

    with localcontext() as context:
        context.prec = 80
        mass, ev = D(reference.NEUTRON_MASS_KG), D(reference.EV_TO_JOULES)
        path = D(reference.FLIGHT_PATH_M)
        cap, coefficient = D(reference.STEP_CAP_US), D(reference.STEP_COEFF_PER_US)
        u = [path / (2 * D(float(e)) * ev / mass).sqrt() / D('0.000001') for e in energies]
        w = [-1 / (coefficient * t) + t / cap for t in u]
        jacobian = [1 / (1 / (coefficient * t * t) + 1 / cap) for t in u]
        result = []
        for i in range(3):
            j, k = [n for n in range(3) if n != i]

            def primitive(x):
                return x**3 / 3 - (w[j] + w[k]) * x*x / 2 + w[j] * w[k] * x

            integral = (primitive(w[2]) - primitive(w[0])) / ((w[i] - w[j]) * (w[i] - w[k]))
            result.append(float(integral * jacobian[i]))
        return np.array(result)


def test_serialized_incident_nodes_use_their_own_weights(reference):
    energies, weights = reference.nodes(0)
    expected = _integrated_lagrange_weights(reference, np.asarray(energies[:3], dtype=float))
    # The first node belongs to one panel. The oracle integrates the actual
    # serialized coordinates; pre-rounding Simpson weights fail this check.
    assert abs(weights[0] / expected[0] - 1) <= 32 * np.finfo(float).eps


@pytest.mark.parametrize('transformed_nodes', [(1., 2.5, 5.), (1., 3., 5.), (50., 51.25, 53.)])
def test_actual_node_weights_integrate_unequal_lagrange_panels(reference, transformed_nodes):
    u = reference.grid_u(np.asarray(transformed_nodes))
    energies = reference.energy_ev(u, reference.FLIGHT_PATH_M)
    expected = _integrated_lagrange_weights(reference, energies)
    actual = reference._actual_node_weights(energies)
    np.testing.assert_allclose(actual, expected, rtol=32*np.finfo(float).eps, atol=0.)


def test_actual_node_weights_reject_invalid_grids(reference):
    for energies in [[], [1.], [2., 1.], [[3., 2., 1.]],
                     [3., 2., 2.], [3., float('nan'), 1.],
                     [3., float('inf'), 1.], [3., 0., -1.],
                     [1., 2., 3.], [1000., 999.9999, .4]]:
        _refused(f'{energies}', lambda: reference._actual_node_weights(energies))


def test_transmission_api_preserves_binary_digits(reference, monkeypatch, tmp_path):
    import generate_phase1 as g
    exact = {(0, reference.NXTRA_P1B, '300'): np.array([0.1234567890123, 0.6543210987654]),
             (1, reference.NXTRA_P1B, '300'): np.array([0.2234567890123, 0.7543210987654]),
             (0, reference.NXTRA_REFINED, '300'): np.array([0.3234567890123, 0.8543210987654])}
    by_name = {f'p1b_T{k}_g{level}_n{nxtra}': values for (level, nxtra, k), values in exact.items()}
    monkeypatch.setattr(reference,'nodes',lambda level: (['4.0','1.0'],np.ones(2)))
    monkeypatch.setattr(g,'run_case',lambda exe,work,name,spec,keep: ([f'{value:.10f}' for value in by_name[name]],g.SAMMY_BUILD))
    monkeypatch.setattr(reference,'hdf5_reader_identity',lambda *args: {},raising=False)
    monkeypatch.setattr(reference,'read_binary_transmission',lambda case,*args: (by_name[case.name].copy(),{}),raising=False)
    result=reference.sammy_transmission(tmp_path/'unused',tmp_path,1,False,temperatures=('300',))
    assert set(result) == set(exact)
    for key, values in result.items():
        np.testing.assert_array_equal(values,exact[key])
