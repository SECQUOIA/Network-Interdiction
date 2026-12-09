"""Actual Runtime local jobs and routed classical-bit semantics, without HTTP."""
import importlib.util
import json
import os
from types import SimpleNamespace

import dimod
import numpy as np
import pytest

import qaoa_ibm as ibm


@pytest.fixture
def sdk(monkeypatch):
    if any(importlib.util.find_spec(name) is None for name in
           ('qiskit', 'qiskit_aer', 'qiskit_ibm_runtime')):
        if os.environ.get('REQUIRE_IBM_BACKEND'):
            pytest.fail('IBM SDK and Aer required in this lane')
        pytest.skip('optional IBM Runtime dependencies')
    import requests
    monkeypatch.setattr(requests.sessions.Session, 'request',
                        lambda *a, **k: pytest.fail('HTTP is forbidden in offline IBM tests'))
    import qiskit_ibm_runtime.executor_sampler
    return qiskit_ibm_runtime.executor_sampler


@pytest.fixture
def bqm():
    return dimod.BQM({'last': -3, 'first': 1, 'middle': 2},
                    {('last', 'first'): -5, ('first', 'middle'): 1.5,
                     ('middle', 'last'): 2}, 11, 'BINARY')


@pytest.mark.parametrize('options', [dict(theta=[1]), dict(theta=[float('nan'), 1]),
    dict(theta=[1, 2], shots=0), dict(theta=[1, 2], max_depth=True),
    dict(theta=[1, 2], result_timeout_sec=0), dict(theta=[1, 2], result_timeout_sec='10'),
    dict(theta=[1, 2], poll_interval_sec=0), dict(theta=[1, 2], allow_hardware='yes'),
    dict(theta=[1, 2], max_execution_time_sec=10801)])
def test_invalid_controls_before_optional_import(options, bqm):
    with pytest.raises(ValueError):
        ibm.solve_bqm_ibm(bqm, backend=None, **options)
    with pytest.raises(ValueError, match='backend'):
        ibm.solve_bqm_ibm(bqm, backend=None, theta=[0.2, 0.4])


def test_routed_counts_keep_logical_bit_order_and_original_energies(sdk, bqm, monkeypatch):
    from qiskit.providers.fake_provider import GenericBackendV2
    from qiskit_aer import AerSimulator
    import qiskit.transpiler.preset_passmanagers as managers
    target = GenericBackendV2(5, coupling_map=[[i, j] for i in range(5) for j in range(5)
        if abs(i-j) == 1], basis_gates=['id', 'rz', 'sx', 'x', 'cx'], noise_info=False, seed=0)
    backend = AerSimulator.from_backend(target)
    original = managers.generate_preset_pass_manager
    def placed(**kwargs):
        return original(initial_layout=[4, 2, 0], **kwargs)
    monkeypatch.setattr(managers, 'generate_preset_pass_manager', placed)
    theta = [0.31, 0.73]
    samples = ibm.solve_bqm_ibm(bqm, backend=backend, theta=theta, shots=8192)
    meta = samples.info['qaoa_metadata']
    assert meta['final_layout'] != [0, 1, 2]
    assert meta['active_physical_qubits'] > len(bqm)
    variables = meta['variables']
    bits = np.array([[(i >> q) & 1 for q in range(3)] for i in range(8)])
    energies = bqm.energies((bits, variables))
    psi = np.exp(-1j*theta[1]*energies/meta['hamiltonian_scale'])/np.sqrt(8)
    for q in range(3):
        psi = np.cos(theta[0])*psi - 1j*np.sin(theta[0])*psi[np.arange(8) ^ (1 << q)]
    observed = np.zeros(8)
    for record in samples.data():
        index = sum(int(record.sample[v]) << q for q, v in enumerate(variables))
        observed[index] += record.num_occurrences / 8192
        assert record.energy == bqm.energy(record.sample)
    assert observed == pytest.approx(np.abs(psi)**2, abs=0.025)
    assert meta['job_id'] and meta['execution'] == 'local'
    assert meta['runtime_usage'] is None and meta['usage_status'] == 'not_applicable'
    assert meta['shots'] == 8192


def test_real_fake_backend_job_and_target_instruction_audit(sdk, bqm):
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2
    backend = FakeManilaV2()
    circuit, variables, meta = ibm.prepare_circuit(bqm, backend, theta=[0.2, 0.4])
    for item in circuit.data:
        if item.operation.name != 'barrier':
            assert backend.target.instruction_supported(operation_name=item.operation.name,
                qargs=tuple(circuit.find_bit(q).index for q in item.qubits))
    assert circuit.num_clbits == len(variables) == len(bqm)
    samples = ibm.solve_bqm_ibm(bqm, backend=backend, theta=[0.2, 0.4], shots=128)
    assert sum(samples.record.num_occurrences) == 128
    assert meta['two_qubit_gates'] > 3


def test_oversize_and_depth_fail_before_sampler(sdk, bqm, monkeypatch):
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2
    monkeypatch.setattr(sdk, 'Sampler', lambda **k: pytest.fail('sampler dispatched'))
    backend = FakeManilaV2()
    with pytest.raises(ValueError, match='1..5 variables'):
        ibm.solve_bqm_ibm(dimod.BQM({i: 1 for i in range(6)}, {}, 0, 'BINARY'),
                          backend=backend, theta=[0.2, 0.4])
    with pytest.raises(ValueError, match='routed depth'):
        ibm.solve_bqm_ibm(bqm, backend=backend, theta=[0.2, 0.4], max_depth=1)


@pytest.mark.parametrize('failure', ['timeout', 'error', 'malformed'])
def test_failures_preserve_receipt_without_resubmitting(sdk, bqm, monkeypatch, failure):
    from qiskit_aer import AerSimulator
    calls = []
    class Job:
        def job_id(self): return 'retained-job-17'
        def in_final_state(self): return failure != 'timeout'
        def result(self):
            if failure == 'error': raise ValueError('untrusted response secret')
            return [SimpleNamespace(data=SimpleNamespace(meas=SimpleNamespace(get_counts=lambda: {'11': 128})))]
    class Sampler:
        def __init__(self, **kwargs): pass
        def run(self, pubs, shots):
            calls.append((pubs, shots))
            return Job()
    monkeypatch.setattr(sdk, 'Sampler', Sampler)
    with pytest.raises(RuntimeError, match='retained-job-17') as error:
        ibm.solve_bqm_ibm(bqm, backend=AerSimulator(), theta=[0.2, 0.4], shots=128,
                          result_timeout_sec=0.001)
    assert len(calls) == 1 and 'untrusted response secret' not in str(error.value)


def test_shared_benchmark_uses_runtime_samples_and_exact_reference(sdk):
    from qiskit_aer import AerSimulator
    import run_benchmark as rb
    row = rb.run_case('testcases/tiny_a.flow', 1, 6, 'brute', ['qaoa'], sa_seed=0,
        qaoa_options=dict(engine='ibm', backend=AerSimulator(), theta=[0.3, 0.7], shots=128))
    assert row['Opt_NIP'] == 5 and row['QAOA_NIP_Greedy'] >= 5
    meta = json.loads(row['QAOA_metadata'])
    assert meta['execution'] == 'local' and meta['method'] == 'runtime-fixed-angle'
    assert meta['shots'] == 128 and meta['num_qubits'] == 14
    assert row['QAOA_time_sec'] >= meta['transpile_time_sec'] + meta['sample_time_sec']
    records = json.loads(row['QAOA_raw_samples'])
    graph, source, sink = rb.ni.read_flow_file('testcases/tiny_a.flow')
    for record in records:
        assert record['flow'] == rb.max_flow(graph, source, sink, record['interdicted_edges'])
    assert row['QAOA_raw_samples'] == row['QAOA_pre_greedy_samples']


def test_runtime_size_guard_skips_oversized_case_without_aborting_batch(sdk, monkeypatch):
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2
    import run_benchmark as rb
    monkeypatch.setattr(sdk, 'Sampler', lambda **k: pytest.fail('sampler dispatched'))
    row = rb.run_case('testcases/tiny_a.flow', 1, 'auto', 'brute', ['qaoa'],
        qaoa_options=dict(engine='ibm', backend=FakeManilaV2(), theta=[0.3, 0.7]))
    assert row['Opt_NIP'] == 5
    assert all(value == '' for key, value in row.items() if key.startswith('QAOA_'))
    with pytest.raises(ValueError, match='qaoa_options'):
        rb.run_case('testcases/tiny_a.flow', 1, 6, 'brute', ['qaoa'],
            qaoa_options=dict(engine='ibm', backend=FakeManilaV2(), theta=[0.3, 0.7],
                              seed_transpiler=1))
    with pytest.raises(ValueError, match='backend'):
        rb.run_case('testcases/tiny_a.flow', 1, 6, 'brute', ['qaoa'],
            qaoa_options=dict(engine='ibm', theta=[0.3, 0.7]))


def test_active_routing_qubits_guard_local_simulation(sdk, bqm, monkeypatch):
    from qiskit_aer import AerSimulator
    monkeypatch.setattr(ibm, 'prepare_circuit', lambda *a, **k:
                        (None, list(bqm.variables), {'active_physical_qubits': 25}))
    monkeypatch.setattr(sdk, 'Sampler', lambda **k: pytest.fail('sampler dispatched'))
    with pytest.raises(ValueError, match='active routed qubits'):
        ibm.solve_bqm_ibm(bqm, backend=AerSimulator(), theta=[0.2, 0.4])


def test_cli_missing_angles_fails_before_service(sdk, monkeypatch, tmp_path):
    import qiskit_ibm_runtime
    import run_benchmark as rb
    monkeypatch.setattr(qiskit_ibm_runtime, 'QiskitRuntimeService',
                        lambda: pytest.fail('service created'))
    with pytest.raises(SystemExit) as error:
        rb.main(['--case', 'testcases/tiny_a.flow:1:6', '--solvers', 'qaoa',
                 '--qaoa-engine', 'ibm', '--ibm-backend', 'explicit-device',
                 '--out', str(tmp_path/'out.csv')])
    assert error.value.code == 2


def test_hardware_spend_guards_refuse_without_opt_in_and_enforce_batch_caps(
        sdk, bqm, monkeypatch, tmp_path):
    from qiskit.providers.fake_provider import GenericBackendV2
    import qiskit_ibm_runtime
    import run_benchmark as rb

    # GenericBackendV2 is recognized as local directly (not hardware).
    generic = GenericBackendV2(5, coupling_map=[[i, i+1] for i in range(4)],
                               basis_gates=['id', 'rz', 'sx', 'x', 'cx'],
                               noise_info=False, seed=0)
    assert ibm.is_local_backend(generic)

    # Non-local mock hardware backend refused unless allow_hardware=True.
    class FakeRemoteBackend:
        name = 'ibm_mock_qpu'
        num_qubits = 5
        target = generic.target
        coupling_map = generic.coupling_map
        dt = None
        @property
        def operation_names(self): return generic.operation_names

    remote = FakeRemoteBackend()
    assert not ibm.is_local_backend(remote)
    monkeypatch.setattr(sdk, 'Sampler', lambda **k: pytest.fail('hardware sampler dispatched'))
    with pytest.raises(ValueError, match='allow_hardware'):
        ibm.solve_bqm_ibm(bqm, backend=remote, theta=[0.2, 0.4])

    # CLI refuses live IBM hardware without --allow-ibm-hardware, enforces
    # --ibm-max-jobs and --ibm-max-total-execution-time, and supports --ibm-dry-run.
    monkeypatch.setattr(qiskit_ibm_runtime, 'QiskitRuntimeService',
                        lambda: pytest.fail('service contacted'))
    base_cmd = ['--exact', 'brute', '--solvers', 'qaoa', '--qaoa-engine', 'ibm',
                '--ibm-backend', 'ibm_mock_qpu', '--ibm-theta', '0.2', '0.4',
                '--out', str(tmp_path / 'out.csv')]
    with pytest.raises(SystemExit) as err:
        rb.main(base_cmd + ['--case', 'testcases/tiny_a.flow:1:6'])
    assert err.value.code == 2
    with pytest.raises(SystemExit) as err:
        rb.main(base_cmd + ['--allow-ibm-hardware', '--ibm-max-jobs', '1',
                            '--case', 'testcases/tiny_a.flow:1:6',
                            '--case', 'testcases/tiny_a.flow:1:6'])
    assert err.value.code == 2
    with pytest.raises(SystemExit) as err:
        rb.main(base_cmd + ['--allow-ibm-hardware', '--ibm-max-jobs', '2',
                            '--ibm-max-execution-time', '200',
                            '--ibm-max-total-execution-time', '300',
                            '--case', 'testcases/tiny_a.flow:1:6',
                            '--case', 'testcases/tiny_a.flow:1:6'])
    assert err.value.code == 2
    assert rb.main(base_cmd + ['--ibm-dry-run', '--case', 'testcases/tiny_a.flow:1:6']) == 0


def test_receipt_persistence_timeout_resume_and_transient_poll_retry(
        sdk, bqm, monkeypatch, tmp_path):
    from qiskit.providers.fake_provider import GenericBackendV2
    from qiskit_aer import AerSimulator
    import qiskit_ibm_runtime
    import run_benchmark as rb

    generic = GenericBackendV2(5, coupling_map=[[i, i+1] for i in range(4)],
                               basis_gates=['id', 'rz', 'sx', 'x', 'cx'],
                               noise_info=False, seed=0)
    class FakeRemoteBackend:
        name = 'ibm_mock_qpu'
        num_qubits = 5
        target = generic.target
        coupling_map = generic.coupling_map
        dt = None
        @property
        def operation_names(self): return generic.operation_names

    remote = FakeRemoteBackend()
    monkeypatch.setattr(ibm, 'prepare_circuit', lambda b, bk, **k: (
        SimpleNamespace(name='isa'), ibm._canonical_variables(b),
        {'backend': bk.name, 'num_qubits': len(b), 'variables': ibm._canonical_variables(b),
         'transpile_time_sec': 0.01}))

    # 1. Submit once, persist receipt, time out on slow queue, then resume via
    # retrieve_bqm_ibm (tolerating a transient poll error) without resubmitting.
    submits = []
    poll_states = iter([False, False, False])
    class SlowThenDoneJob:
        def __init__(self, states, metrics_fn):
            self._states = states
            self._metrics_fn = metrics_fn
        def job_id(self): return 'paid-job-42'
        def in_final_state(self):
            val = next(self._states)
            if isinstance(val, Exception):
                raise val
            return val
        def result(self):
            return [SimpleNamespace(data=SimpleNamespace(
                meas=SimpleNamespace(get_counts=lambda: {'001': 30, '101': 98})))]
        def metrics(self):
            return self._metrics_fn()

    class MockSampler:
        def __init__(self, **kwargs): pass
        def run(self, pubs, shots):
            submits.append(shots)
            return SlowThenDoneJob(poll_states, lambda: {'usage': {'status': 'ok', 'seconds': 4}})

    monkeypatch.setattr(sdk, 'Sampler', MockSampler)
    receipt = tmp_path / 'receipt_42.json'
    with pytest.raises(RuntimeError, match='paid-job-42') as err:
        ibm.solve_bqm_ibm(bqm, backend=remote, theta=[0.2, 0.4], shots=128,
                          result_timeout_sec=0.01, poll_interval_sec=0.005,
                          allow_hardware=True, receipt_path=receipt)
    assert len(submits) == 1
    assert str(receipt) in str(err.value)
    saved = json.loads(receipt.read_text())
    assert saved['job_id'] == 'paid-job-42' and saved['status'] == 'submitted'

    # Resume with transient poll exception followed by completion + metrics.
    resume_states = iter([ConnectionError('transient 502'), True])
    resume_job = SlowThenDoneJob(resume_states, lambda: {
        'usage': {'status': 'final', 'seconds': 7, 'quantum_seconds': 3}})
    service = SimpleNamespace(job=lambda jid: resume_job if jid == 'paid-job-42' else None)
    recovered = ibm.retrieve_bqm_ibm(bqm, receipt_path=receipt, service=service,
                                     result_timeout_sec=None, poll_interval_sec=0.001)
    assert len(submits) == 1  # never resubmitted!
    assert sum(recovered.record.num_occurrences) == 128
    rmeta = recovered.info['qaoa_metadata']
    assert rmeta['job_id'] == 'paid-job-42' and rmeta['execution'] == 'hardware'
    assert rmeta['runtime_usage'] == {'status': 'final', 'seconds': 7, 'quantum_seconds': 3}
    assert rmeta['usage_status'] == 'final'
    assert json.loads(receipt.read_text())['status'] == 'completed'

    # Metrics failure / None usage must not discard validated samples.
    for metrics_fn, expected_status in [
        (lambda: {'usage': None}, 'unavailable'),
        (lambda: (_ for _ in ()).throw(RuntimeError('metrics 500')), 'unavailable'),
    ]:
        j = SlowThenDoneJob(iter([True]), metrics_fn)
        s = ibm.retrieve_bqm_ibm(bqm, receipt_path=receipt, job=j, poll_interval_sec=0.001)
        assert s.info['qaoa_metadata']['usage_status'] == expected_status
        assert sum(s.record.num_occurrences) == 128

    # End-to-end CLI --ibm-resume writes benchmark CSV from saved receipt without submitting.
    tiny_g, tiny_s, tiny_t = rb.ni.read_flow_file('testcases/tiny_a.flow')
    tiny_bqm = rb.ni.nip_to_qubo(1, tiny_g, tiny_s, tiny_t, 6, 7)
    tiny_vars = ibm._canonical_variables(tiny_bqm)
    best_sample = dimod.ExactSolver().sample(tiny_bqm).first.sample
    bitstring = ''.join(str(int(best_sample[v])) for v in reversed(tiny_vars))
    tiny_receipt = tmp_path / 'tiny_receipt.json'
    tiny_receipt.write_text(json.dumps({
        'schema': 1, 'status': 'submitted', 'job_id': 'paid-tiny-1',
        'backend': 'ibm_mock_qpu', 'execution': 'hardware', 'shots': 64,
        'variables': tiny_vars, 'bqm_sha256': ibm._bqm_digest(tiny_bqm, tiny_vars),
        'metadata': {'backend': 'ibm_mock_qpu', 'reps': 1, 'theta': [0.3, 0.7],
                     'max_qubits': 24, 'max_depth': 10000, 'seed_transpiler': 5,
                     'max_execution_time_sec': 120,
                     'num_qubits': len(tiny_vars), 'transpile_time_sec': 0.02}}))
    tiny_job = SimpleNamespace(
        job_id=lambda: 'paid-tiny-1',
        in_final_state=lambda: True,
        result=lambda: [SimpleNamespace(data=SimpleNamespace(
            meas=SimpleNamespace(get_counts=lambda: {bitstring: 64})))],
        metrics=lambda: {'usage': {'status': 'ok', 'seconds': 2}})
    monkeypatch.setattr(qiskit_ibm_runtime, 'QiskitRuntimeService',
                        lambda: SimpleNamespace(job=lambda jid: tiny_job))
    out_csv = tmp_path / 'resumed.csv'
    assert rb.main(['--exact', 'brute', '--solvers', 'qaoa', '--baselines', 'none',
                    '--qaoa-engine', 'ibm', '--ibm-resume', str(tiny_receipt),
                    '--ibm-timeout', '0', '--case', 'testcases/tiny_a.flow:1:6',
                    '--out', str(out_csv)]) == 0
    csv_text = out_csv.read_text()
    assert 'resumed from saved receipt' in csv_text
    assert f'receipt={tiny_receipt}' in csv_text
    assert 'backend=ibm_mock_qpu' in csv_text
    assert 'shots=64' in csv_text
    assert 'theta=[0.3, 0.7]' in csv_text
    assert 'transpiler seed=5' in csv_text
    assert 'backend=None' not in csv_text
    assert 'shots=2500' not in csv_text
    assert 'paid-tiny-1' in csv_text


def test_remote_poll_backoff_bounded_errors_and_receipt_hint(sdk, bqm, monkeypatch, tmp_path, capsys):
    # 1. Verify remote non-final polling sleeps strictly increase toward 30s cap.
    sleeps = []
    monkeypatch.setattr(ibm.time, 'sleep', lambda sec: sleeps.append(sec))
    states = iter([False, False, False, False, False, False, True])
    variables = ibm._canonical_variables(bqm)
    job = SimpleNamespace(
        job_id=lambda: 'backoff-job-1',
        in_final_state=lambda: next(states),
        result=lambda: [SimpleNamespace(data=SimpleNamespace(
            meas=SimpleNamespace(get_counts=lambda: {'001': 16})))],
        metrics=lambda: {'usage': {'status': 'ok', 'seconds': 1}})
    samples = ibm.collect_ibm_job(
        bqm, job, variables, {'backend': 'ibm_mock_qpu'}, shots=16, local=False,
        result_timeout_sec=None)
    assert sum(samples.record.num_occurrences) == 16
    assert sleeps == pytest.approx([5.0, 7.5, 11.25, 16.875, 25.3125, 30.0])

    # 2. Successful poll resets consecutive error count.
    sleeps.clear()
    mixed_states = iter([ConnectionError('502'), ConnectionError('503'), False,
                         ConnectionError('504'), ConnectionError('502'), True])
    mixed_job = SimpleNamespace(
        job_id=lambda: 'mixed-job-2',
        in_final_state=lambda: (_ for _ in ()).throw(val) if isinstance((val := next(mixed_states)), Exception) else val,
        result=lambda: [SimpleNamespace(data=SimpleNamespace(
            meas=SimpleNamespace(get_counts=lambda: {'001': 16})))],
        metrics=lambda: {'usage': {'status': 'ok', 'seconds': 1}})
    samples2 = ibm.collect_ibm_job(
        bqm, mixed_job, variables, {'backend': 'ibm_mock_qpu'}, shots=16, local=False,
        result_timeout_sec=None, max_poll_errors=3)
    assert sum(samples2.record.num_occurrences) == 16

    # 3. Persistent poll errors terminate cleanly under result_timeout_sec=None
    # without leaking error text; receipt_path controls --ibm-resume mention.
    poll_calls = []
    def permanent_auth_error():
        poll_calls.append(1)
        raise PermissionError('401 secret-bearer-token')
    broken_job = SimpleNamespace(job_id=lambda: 'broken-job-3', in_final_state=permanent_auth_error)
    receipt = tmp_path / 'broken_receipt.json'
    with pytest.raises(RuntimeError, match='broken-job-3') as err:
        ibm.collect_ibm_job(
            bqm, broken_job, variables, {'backend': 'ibm_mock_qpu'}, shots=16, local=False,
            result_timeout_sec=None, max_poll_errors=4, receipt_path=receipt)
    assert len(poll_calls) == 4
    assert '401 secret-bearer-token' not in str(err.value)
    assert str(receipt) in str(err.value)
    assert '--ibm-resume' in str(err.value)
    assert 'PermissionError' in capsys.readouterr().err

    poll_calls.clear()
    with pytest.raises(RuntimeError, match='broken-job-3') as err_no_receipt:
        ibm.collect_ibm_job(
            bqm, broken_job, variables, {'backend': 'ibm_mock_qpu'}, shots=16, local=False,
            result_timeout_sec=None, max_poll_errors=2, receipt_path=None)
    assert len(poll_calls) == 2
    assert '--ibm-resume' not in str(err_no_receipt.value)
    assert 'retrieve_bqm_ibm' in str(err_no_receipt.value)


def test_cli_defaults_unlimited_timeout_auto_receipt_dir_and_unique_receipts(
        sdk, monkeypatch, tmp_path):
    from qiskit.providers.fake_provider import GenericBackendV2
    import qiskit_ibm_runtime
    import run_benchmark as rb

    generic = GenericBackendV2(16, coupling_map=[[i, i+1] for i in range(15)],
                               basis_gates=['id', 'rz', 'sx', 'x', 'cx'],
                               noise_info=False, seed=0)
    class FakeRemoteBackend:
        name = 'ibm_mock_qpu'
        num_qubits = 16
        target = generic.target
        coupling_map = generic.coupling_map
        dt = None
        @property
        def operation_names(self): return generic.operation_names

    remote = FakeRemoteBackend()
    tiny_g, tiny_s, tiny_t = rb.ni.read_flow_file('testcases/tiny_a.flow')
    tiny_bqm = rb.ni.nip_to_qubo(1, tiny_g, tiny_s, tiny_t, 6, 7)
    tiny_vars = ibm._canonical_variables(tiny_bqm)
    best_sample = dimod.ExactSolver().sample(tiny_bqm).first.sample
    bitstring = ''.join(str(int(best_sample[v])) for v in reversed(tiny_vars))

    observed_timeouts = []
    orig_collect = ibm.collect_ibm_job
    def spy_collect(*args, **kwargs):
        observed_timeouts.append(kwargs.get('result_timeout_sec'))
        return orig_collect(*args, **kwargs)
    monkeypatch.setattr(ibm, 'collect_ibm_job', spy_collect)
    monkeypatch.setattr(ibm, 'prepare_circuit', lambda b, bk, **k: (
        SimpleNamespace(name='isa'), ibm._canonical_variables(b),
        {'backend': bk.name, 'reps': 1, 'theta': [0.2, 0.4], 'max_qubits': 24,
         'max_depth': 10000, 'seed_transpiler': 0, 'num_qubits': len(b),
         'variables': ibm._canonical_variables(b), 'transpile_time_sec': 0.01}))

    job_counter = [0]
    class MockSampler:
        def __init__(self, **kwargs): pass
        def run(self, pubs, shots):
            job_counter[0] += 1
            jid = f'auto-job-{job_counter[0]}'
            return SimpleNamespace(
                job_id=lambda: jid,
                in_final_state=lambda: True,
                result=lambda: [SimpleNamespace(data=SimpleNamespace(
                    meas=SimpleNamespace(get_counts=lambda: {bitstring: shots})))],
                metrics=lambda: {'usage': {'status': 'ok', 'seconds': 1}})

    monkeypatch.setattr(sdk, 'Sampler', MockSampler)
    monkeypatch.setattr(qiskit_ibm_runtime, 'QiskitRuntimeService',
                        lambda: SimpleNamespace(backend=lambda name: remote))

    out_csv = tmp_path / 'ibm_out.csv'
    cmd = ['--exact', 'brute', '--solvers', 'qaoa', '--baselines', 'none',
           '--qaoa-engine', 'ibm', '--ibm-backend', 'ibm_mock_qpu',
           '--ibm-theta', '0.2', '0.4', '--qaoa-shots', '32',
           '--allow-ibm-hardware', '--case', 'testcases/tiny_a.flow:1:6',
           '--out', str(out_csv)]
    assert rb.main(cmd) == 0
    assert rb.main(cmd) == 0
    assert observed_timeouts == [None, None]
    receipt_dir = tmp_path / 'ibm_receipts'
    receipts = sorted(receipt_dir.glob('ibm_receipt_*.json'))
    assert len(receipts) == 2
    saved_ids = {json.loads(path.read_text())['job_id'] for path in receipts}
    assert saved_ids == {'auto-job-1', 'auto-job-2'}


def test_resume_validation_bqm_digest_and_post_completion_receipt_error(
        sdk, bqm, monkeypatch, tmp_path, capsys):
    import qiskit_ibm_runtime
    import run_benchmark as rb

    # 1. Missing/malformed --ibm-resume fails before contacting QiskitRuntimeService.
    monkeypatch.setattr(qiskit_ibm_runtime, 'QiskitRuntimeService',
                        lambda: pytest.fail('service contacted on invalid receipt'))
    missing = tmp_path / 'does_not_exist.json'
    with pytest.raises(SystemExit) as err:
        rb.main(['--exact', 'brute', '--solvers', 'qaoa', '--qaoa-engine', 'ibm',
                 '--ibm-resume', str(missing), '--case', 'testcases/tiny_a.flow:1:6',
                 '--out', str(tmp_path / 'out.csv')])
    assert err.value.code == 2
    bad_json = tmp_path / 'bad.json'
    bad_json.write_text('{not valid json')
    with pytest.raises(SystemExit) as err:
        rb.main(['--exact', 'brute', '--solvers', 'qaoa', '--qaoa-engine', 'ibm',
                 '--ibm-resume', str(bad_json), '--case', 'testcases/tiny_a.flow:1:6',
                 '--out', str(tmp_path / 'out.csv')])
    assert err.value.code == 2

    # 2. retrieve_bqm_ibm rejects duplicate variables, invalid controls, and wrong BQM digest.
    variables = ibm._canonical_variables(bqm)
    dummy_job = SimpleNamespace(
        job_id=lambda: 'val-job-1', in_final_state=lambda: True,
        result=lambda: [SimpleNamespace(data=SimpleNamespace(
            meas=SimpleNamespace(get_counts=lambda: {'001': 16})))],
        metrics=lambda: {})
    with pytest.raises(ValueError, match='variables'):
        ibm.retrieve_bqm_ibm(bqm, job=dummy_job, variables=['first', 'first', 'last', 'middle'], shots=16)
    with pytest.raises(ValueError, match='shots'):
        ibm.retrieve_bqm_ibm(bqm, job=dummy_job, variables=variables, shots=True)
    with pytest.raises(ValueError, match='poll_interval_sec'):
        ibm.retrieve_bqm_ibm(bqm, job=dummy_job, variables=variables, shots=16, poll_interval_sec=0)
    with pytest.raises(ValueError, match='result_timeout_sec'):
        ibm.retrieve_bqm_ibm(bqm, job=dummy_job, variables=variables, shots=16, result_timeout_sec=-1)

    other_bqm = dimod.BQM({'last': -9, 'first': 1, 'middle': 2},
                          {('last', 'first'): -5, ('first', 'middle'): 1.5,
                           ('middle', 'last'): 2}, 11, 'BINARY')
    digest_receipt = tmp_path / 'digest_receipt.json'
    digest_receipt.write_text(json.dumps({
        'schema': 1, 'status': 'submitted', 'job_id': 'val-job-1',
        'backend': 'ibm_mock_qpu', 'execution': 'hardware', 'shots': 16,
        'variables': variables, 'bqm_sha256': ibm._bqm_digest(bqm, variables),
        'metadata': {'backend': 'ibm_mock_qpu'}}))
    with pytest.raises(ValueError, match='BQM digest'):
        ibm.retrieve_bqm_ibm(other_bqm, receipt_path=digest_receipt, job=dummy_job)

    # 3. Post-completion receipt write failure logs warning and still returns validated samples.
    monkeypatch.setattr(ibm, '_atomic_write_json',
                        lambda *a, **k: (_ for _ in ()).throw(OSError('disk full')))
    recovered = ibm.retrieve_bqm_ibm(bqm, receipt_path=digest_receipt, job=dummy_job)
    assert sum(recovered.record.num_occurrences) == 16
    assert 'failed to update completed IBM receipt' in capsys.readouterr().err


def test_canonical_variable_and_record_order_in_ibm_path(sdk, monkeypatch):
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2
    backend = FakeManilaV2()
    bqm1 = dimod.BQM({'last': -3, 'first': 1, 'middle': 2},
                     {('last', 'first'): -5, ('first', 'middle'): 1.5}, 11, 'BINARY')
    bqm2 = dimod.BQM({'first': 1, 'middle': 2, 'last': -3},
                     {('middle', 'first'): 1.5, ('first', 'last'): -5}, 11, 'BINARY')
    _, vars1, meta1 = ibm.prepare_circuit(bqm1, backend, theta=[0.2, 0.4], seed_transpiler=0)
    _, vars2, meta2 = ibm.prepare_circuit(bqm2, backend, theta=[0.2, 0.4], seed_transpiler=0)
    assert vars1 == vars2 == ['first', 'last', 'middle']
    assert meta1['circuit_depth'] == meta2['circuit_depth']
    assert meta1['two_qubit_gates'] == meta2['two_qubit_gates']
    assert meta1['final_layout'] == meta2['final_layout']

    # Permuted count-dict insertion orders yield identical SampleSet.record.
    s1 = ibm._decode_counts_to_sampleset(bqm1, vars1, {'001': 10, '100': 10, '010': 20}, 40)
    s2 = ibm._decode_counts_to_sampleset(bqm1, vars1, {'100': 10, '010': 20, '001': 10}, 40)
    assert np.array_equal(s1.record, s2.record)


def test_profile_ibm_resources_cli_handles_fit_too_wide_too_deep_and_cwd(sdk, tmp_path, monkeypatch):
    from pathlib import Path
    import profile_ibm_resources as prof
    repo_root = Path(prof.__file__).resolve().parent
    monkeypatch.chdir(tmp_path)  # verify CWD-independent git/source hashing
    out_json = tmp_path / 'fit.json'
    assert prof.main([
        '--snapshot', 'sherbrooke', '--seed', '0', '--max-depth', '10000',
        '--case', f'{repo_root / "testcases/tiny_a.flow"}:1:10',
        '--case', f'{repo_root / "testcases/50.planarflow"}:5:10',
        '--out', str(out_json)]) == 0
    rep = json.loads(out_json.read_text())
    assert [r['status'] for r in rep['rows']] == ['transpiled', 'too_wide']
    assert rep['rows'][0]['variables'] == sorted(rep['rows'][0]['variables'])

    out_deep = tmp_path / 'deep.json'
    assert prof.main([
        '--snapshot', 'sherbrooke', '--seed', '0', '--max-depth', '1',
        '--case', f'{repo_root / "testcases/tiny_a.flow"}:1:10',
        '--out', str(out_deep)]) == 0
    assert json.loads(out_deep.read_text())['rows'][0]['status'] == 'too_deep'

    with pytest.raises(SystemExit) as err:
        prof.main(['--case', f'{repo_root / "testcases/tiny_a.flow"}:1:auto',
                   '--out', str(tmp_path / 'bad.json')])
    assert err.value.code == 2
