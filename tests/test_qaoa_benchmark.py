"""The uniform benchmark uses actual Aer shots with the original BQM labels."""
import importlib.util
import json
import os
from pathlib import Path

import dimod
import numpy as np
import pytest

import run_benchmark as rb
import solve_qubo_via_qaoa as sampler

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def aer():
    if any(importlib.util.find_spec(name) is None for name in ('qiskit', 'qiskit_aer')):
        if os.environ.get('REQUIRE_QAOA_BACKENDS'):
            pytest.fail('Qiskit/Aer required in this lane')
        pytest.skip('optional Qiskit/Aer backend')
    import qaoa_qiskit
    return qaoa_qiskit


@pytest.mark.parametrize('options', [{'shots': 0}, {'reps': 0}, {'maxiter': 3},
    {'reps': 2, 'maxiter': 5}, {'seed': -1}, {'max_qubits': 25}, {'reps': True},
    {'threads': 0}, {'threads': -1}, {'threads': True}])
def test_invalid_options_fail_before_backend_import(options, monkeypatch):
    import builtins
    original = builtins.__import__
    def guard(name, *args, **kwargs):
        if name in ('qaoa_common', 'qaoa_qiskit'):
            pytest.fail('backend work dispatched')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guard)
    with pytest.raises(ValueError):
        sampler.solve_bqm_qaoa(dimod.BQM({'a': 1}, {}, 0, 'BINARY'), **options)


def test_direct_qaoa_sampler_rejects_oversized_bqm():
    big = dimod.BQM({f'x_{i}': 1 for i in range(14)}, {}, 0, 'BINARY')
    with pytest.raises(ValueError, match='1..13 variables'):
        sampler.solve_bqm_qaoa(big, max_qubits=13)


def test_qaoa_options_seed_collision_raises_value_error():
    with pytest.raises(ValueError, match='qaoa_options'):
        rb.run_case(str(ROOT / 'testcases/tiny_a.flow'), 1, 6, 'brute', ['qaoa'],
                    qaoa_options={'seed': 7})
    graph, src, tgt = rb.ni.read_flow_file(ROOT / 'testcases/tiny_a.flow')
    with pytest.raises(ValueError, match='qaoa_options'):
        rb.ni.qubo_verify_parameters('tiny_a', graph, 6, src, tgt, B=1,
                                     solver='qaoa', seed=0, qaoa_options={'seed': 7})


def test_oversized_qaoa_case_skips_qaoa_without_aborting_batch(aer, tmp_path):
    import csv
    out = tmp_path / 'batch_skip.csv'
    small = str(ROOT / 'testcases/tiny_a.flow') + ':1:6'
    oversized = str(ROOT / 'testcases/tiny_b.flow') + ':2:auto'
    # tiny_a has 14 vars (<= 16), tiny_b has 21 vars (> 16).
    assert rb.main(['--exact', 'brute', '--solvers', 'sa,qaoa', '--baselines', 'greedy',
                    '--seed', '0', '--qaoa-shots', '64', '--qaoa-maxiter', '4',
                    '--qaoa-max-qubits', '16', '--qaoa-threads', '1',
                    '--case', small, '--case', oversized, '--case', small,
                    '--out', str(out)]) == 0
    text = out.read_text()
    assert 'threads=1' in text
    assert 'skipped QAOA pass (> --qaoa-max-qubits 16):' in text
    assert 'tiny_b.flow B=2' in text
    rows = list(csv.DictReader(line for line in text.splitlines() if not line.startswith('#')))
    assert len(rows) == 3
    # Both small rows ran SA and QAOA; the middle oversized row kept exact/SA/greedy
    # and left every QAOA_* column blank.
    for idx in (0, 2):
        assert rows[idx]['QAOA_metadata'] != ''
        meta = json.loads(rows[idx]['QAOA_metadata'])
        assert meta['max_parallel_threads'] == 1
        assert meta['max_parallel_experiments'] == 1
        assert meta['max_parallel_shots'] == 1
    assert rows[1]['Opt_NIP'] == '5'
    assert rows[1]['SA_NIP_Greedy'] != ''
    assert rows[1]['Greedy'] != ''
    assert all(value == '' for key, value in rows[1].items() if key.startswith('QAOA_'))


def test_oversized_empty_window_case_leaves_qaoa_blank_without_error(monkeypatch, tmp_path):
    from test_lambda_window import write_two_equal_paths
    monkeypatch.setattr(sampler, 'solve_bqm_qaoa', lambda *a, **k: pytest.fail('QAOA dispatched'))
    path = tmp_path / 'equal.flow'
    write_two_equal_paths(path)
    # tiny_a-sized equal graph has 14 vars > max_qubits=10 AND empty strict lambda window.
    row = rb.run_case(str(path), 1, 'auto', 'brute', ['qaoa'],
                      qaoa_options={'max_qubits': 10})
    assert row['Opt_NIP'] == 5 and row['lambda'] == ''
    assert all(value == '' for key, value in row.items() if key.startswith('QAOA_'))


def test_aer_samples_match_independent_cost_phases_and_bit_order(aer):
    bqm = dimod.BQM({'last': -3, 'first': 1, 'middle': 2},
                    {('last', 'first'): -5, ('first', 'middle'): 1.5}, 11, 'BINARY')
    samples = sampler.solve_bqm_qaoa(bqm, shots=8192, maxiter=8, seed=7)
    meta = samples.info['qaoa_metadata']
    variables = meta['variables']
    bits = np.array([[(i >> q) & 1 for q in range(3)] for i in range(8)])
    energies = bqm.energies((bits, variables))
    beta, gamma = meta['theta']
    # Constant phase is immaterial. Direct BQM energies avoid the Ising converter.
    psi = np.exp(-1j*gamma*energies/meta['hamiltonian_scale']) / np.sqrt(8)
    for q in range(3):
        psi = np.cos(beta)*psi - 1j*np.sin(beta)*psi[np.arange(8) ^ (1 << q)]
    expected = np.abs(psi)**2
    observed = np.zeros(8)
    for record in samples.data():
        index = sum(int(record.sample[v]) << q for q, v in enumerate(variables))
        observed[index] += record.num_occurrences / 8192
        assert record.energy == bqm.energy(record.sample)
    assert observed == pytest.approx(expected, abs=0.025)
    assert meta['expected_energy'] == pytest.approx(float(expected @ energies), abs=1e-10)
    assert sum(samples.record.num_occurrences) == 8192
    assert 1 <= meta['evaluations'] <= 8
    assert meta['num_qubits'] == 3 and meta['two_qubit_gates'] == 2
    assert all(meta[name] >= 0 for name in (
        'import_time_sec', 'build_time_sec', 'train_time_sec', 'sample_time_sec'))
    assert meta['max_parallel_threads'] == 1
    assert variables == sorted(variables)


def test_same_seed_reproduces_angles_and_counts_across_variable_order_and_hash_seed(aer):
    import subprocess
    import sys
    bqm1 = dimod.BQM({'b': 1, 'a': -3, 'c': 2}, {('a', 'b'): 2, ('b', 'c'): -1}, 5, 'BINARY')
    bqm2 = dimod.BQM({'c': 2, 'b': 1, 'a': -3}, {('c', 'b'): -1, ('b', 'a'): 2}, 5, 'BINARY')
    first = sampler.solve_bqm_qaoa(bqm1, shots=128, maxiter=6, seed=9)
    second = sampler.solve_bqm_qaoa(bqm2, shots=128, maxiter=6, seed=9)
    assert first.info['qaoa_metadata']['variables'] == ['a', 'b', 'c']
    assert first.info['qaoa_metadata']['variables'] == second.info['qaoa_metadata']['variables']
    assert first.info['qaoa_metadata']['theta'] == second.info['qaoa_metadata']['theta']
    assert np.array_equal(first.record, second.record)

    # Cross-process PYTHONHASHSEED invariance on nip_to_qubo().
    snippet = (
        "import json, network_interdiction as ni, solve_qubo_via_qaoa as sq; "
        "g, s, t = ni.read_flow_file('testcases/tiny_a.flow'); "
        "bqm = ni.nip_to_qubo(1, g, s, t, 6, 7); "
        "res = sq.solve_bqm_qaoa(bqm, shots=64, maxiter=4, seed=0, threads=1); "
        "m = res.info['qaoa_metadata']; "
        "print(json.dumps({'vars': m['variables'], 'theta': m['theta'], "
        "'records': [(r.sample.tolist(), float(r.energy), int(r.num_occurrences)) "
        "for r in res.record]}))"
    )
    outputs = []
    for hash_seed in ('1', '2'):
        env = dict(os.environ, PYTHONHASHSEED=hash_seed)
        proc = subprocess.run([sys.executable, '-c', snippet], cwd=str(ROOT),
                              env=env, capture_output=True, text=True, check=True)
        outputs.append(json.loads(proc.stdout.strip().splitlines()[-1]))
    assert outputs[0] == outputs[1]
    assert outputs[0]['vars'] == sorted(outputs[0]['vars'])


def test_multirep_qaoa_matches_exact_statevector_and_cli_rejects_bad_args(aer, tmp_path):
    bqm = dimod.BQM({'x': -2, 'y': 1}, {('x', 'y'): 3}, 4, 'BINARY')
    samples = sampler.solve_bqm_qaoa(bqm, reps=2, shots=256, maxiter=6, seed=3, threads=1)
    meta = samples.info['qaoa_metadata']
    assert len(meta['theta']) == 4
    betas, gammas = meta['theta'][:2], meta['theta'][2:]
    variables = meta['variables']
    bits = np.array([[(i >> q) & 1 for q in range(2)] for i in range(4)])
    energies = bqm.energies((bits, variables))
    psi = np.ones(4, dtype=complex) / 2.0
    for beta, gamma in zip(betas, gammas):
        psi = np.exp(-1j * gamma * energies / meta['hamiltonian_scale']) * psi
        for q in range(2):
            psi = np.cos(beta) * psi - 1j * np.sin(beta) * psi[np.arange(4) ^ (1 << q)]
    expected_energy = float(np.abs(psi) ** 2 @ energies)
    assert meta['expected_energy'] == pytest.approx(expected_energy, abs=1e-10)

    with pytest.raises(SystemExit) as err:
        rb.main(['--exact', 'brute', '--solvers', 'qaoa', '--qaoa-threads', '0',
                 '--case', str(ROOT / 'testcases/tiny_a.flow') + ':1:6',
                 '--out', str(tmp_path / 'unused.csv')])
    assert err.value.code == 2


def test_qiskit_backend_validates_and_pins_aer_thread_options(aer):
    from types import SimpleNamespace
    problem = SimpleNamespace(h=np.array([1.0, -1.0]), J={(0, 1): 0.5},
                              offset=0.0, scale=1.0, num_qubits=2)
    for bad in (0, -1, True):
        with pytest.raises(ValueError, match='max_parallel_threads'):
            aer.QiskitBackend(problem, 1, max_parallel_threads=bad)
    backend = aer.QiskitBackend(problem, 1, max_parallel_threads=1)
    assert backend.backend_options['max_parallel_threads'] == 1
    assert backend.backend_options['max_parallel_experiments'] == 1
    assert backend.backend_options['max_parallel_shots'] == 1
    assert backend.estimator.options.backend_options['max_parallel_threads'] == 1
    assert backend.estimator.options.backend_options['max_parallel_experiments'] == 1
    assert backend.estimator.options.backend_options['max_parallel_shots'] == 1
    assert backend.simulator.options.max_parallel_threads == 1
    assert backend.simulator.options.max_parallel_experiments == 1
    assert backend.simulator.options.max_parallel_shots == 1


def test_qaoa_benchmark_scores_actual_shots_against_shared_reference(aer):
    row = rb.run_case(str(ROOT / 'testcases/tiny_a.flow'), 1, 6, 'brute', ['qaoa'],
                      sa_seed=0, qaoa_options={'shots': 128, 'maxiter': 4})
    assert row['Opt_NIP'] == 5
    assert row['QAOA_NIP_Greedy'] >= row['Opt_NIP']
    assert row['QAOA_QUBO'] >= row['Opt_QUBO']
    records = json.loads(row['QAOA_raw_samples'])
    assert 1 <= len(records) <= 20
    graph, src, tgt = rb.ni.read_flow_file(ROOT / 'testcases/tiny_a.flow')
    for record in records:
        assert record['flow'] == rb.max_flow(graph, src, tgt, record['interdicted_edges'])
        assert record['budget_feasible'] == (len(record['interdicted_edges']) <= 1)
    assert row['QAOA_raw_samples'] == row['QAOA_pre_greedy_samples']
    meta = json.loads(row['QAOA_metadata'])
    assert meta['shots'] == 128 and meta['evaluations'] <= 4
    assert row['QAOA_time_sec'] >= sum(meta[field] for field in
                                     ('import_time_sec', 'build_time_sec',
                                      'train_time_sec', 'sample_time_sec'))
    assert all(row[c] == '' for solver in ('sa', 'qa', 'qci') for c in rb.SOLVER_COLUMNS[solver])


def test_unselected_qaoa_and_empty_window_remain_unmeasured(monkeypatch, tmp_path):
    from test_lambda_window import write_two_equal_paths
    monkeypatch.setattr(sampler, 'solve_bqm_qaoa', lambda *a, **k: pytest.fail('QAOA dispatched'))
    path = tmp_path / 'equal.flow'
    write_two_equal_paths(path)
    for instance, lam, solvers in [(path, 'auto', ['qaoa']),
                                  (ROOT / 'testcases/tiny_a.flow', 6, [])]:
        row = rb.run_case(str(instance), 1, lam, 'brute', solvers)
        assert all(value == '' for key, value in row.items() if key.startswith('QAOA_'))
