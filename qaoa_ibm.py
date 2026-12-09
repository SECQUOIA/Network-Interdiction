"""Fixed-angle penalty-QAOA through IBM Runtime's client-side Sampler.

Preparation is offline. Sampling submits one job to the supplied backend; a
FakeBackendV2, GenericBackendV2, or Aer backend uses the SDK's local mode.
Non-local hardware submission requires explicit ``allow_hardware=True`` to
guard against accidental QPU spend. When ``receipt_path`` is supplied, a
durable receipt JSON is atomically persisted immediately upon job submission so
queued or timed-out paid jobs can be retrieved later with ``retrieve_bqm_ibm``
without resubmitting. No service/account is created here, and there is no
optimization loop or automatic job resubmission.
"""
import importlib.metadata
import json
import math
import numbers
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

import dimod
import numpy as np

from solve_qubo_via_qaoa import _canonical_variables, validate_bqm


def _atomic_write_json(path, payload):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile('w', dir=str(target.parent),
                                         prefix='.tmp-', suffix='.json',
                                         delete=False) as handle:
            tmp_path = handle.name
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write('\n')
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def _validate_backend(backend):
    if backend is None or not hasattr(backend, 'num_qubits'):
        raise ValueError('IBM backend must be a valid Qiskit backend with num_qubits')
    num_qubits = backend.num_qubits
    if isinstance(num_qubits, bool) or not isinstance(num_qubits, numbers.Integral) or num_qubits < 1:
        raise ValueError('IBM backend num_qubits must be a positive integer')


def is_local_backend(backend):
    local_types = []
    try:
        from qiskit_ibm_runtime.fake_provider.fake_backend import FakeBackendV2
        local_types.append(FakeBackendV2)
    except ImportError:
        pass
    try:
        from qiskit.providers.fake_provider import GenericBackendV2
        local_types.append(GenericBackendV2)
    except ImportError:
        pass
    try:
        from qiskit_aer import AerSimulator
        local_types.append(AerSimulator)
    except ImportError:
        pass
    return bool(local_types) and isinstance(backend, tuple(local_types))


def validate_options(*, theta, reps=1, shots=2500, seed_transpiler=0,
                     max_qubits=127, max_depth=10000, result_timeout_sec=300,
                     max_execution_time_sec=300, poll_interval_sec=None,
                     allow_hardware=False, receipt_path=None):
    for name, value, low, high in (
        ('reps', reps, 1, 100), ('shots', shots, 1, 1000000),
        ('seed_transpiler', seed_transpiler, 0, 2**32-1),
        ('max_qubits', max_qubits, 1, 1000), ('max_depth', max_depth, 1, 1000000),
        ('max_execution_time_sec', max_execution_time_sec, 1, 10800),
    ):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or not low <= value <= high:
            raise ValueError(f'IBM {name} must be an integer in {low}..{high}')
    if not isinstance(allow_hardware, bool):
        raise ValueError('IBM allow_hardware must be a bool')
    try:
        angles = np.asarray(theta, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError('IBM theta must contain 2*reps finite angles: beta layers, then gamma layers') from error
    if angles.shape != (2*reps,) or not np.all(np.isfinite(angles)):
        raise ValueError('IBM theta must contain 2*reps finite angles: beta layers, then gamma layers')
    if result_timeout_sec is not None:
        if (isinstance(result_timeout_sec, bool)
                or not isinstance(result_timeout_sec, numbers.Real)
                or not math.isfinite(result_timeout_sec) or result_timeout_sec <= 0):
            raise ValueError('IBM result_timeout_sec must be None or finite and positive')
    if poll_interval_sec is not None:
        if (isinstance(poll_interval_sec, bool)
                or not isinstance(poll_interval_sec, numbers.Real)
                or not math.isfinite(poll_interval_sec) or poll_interval_sec <= 0):
            raise ValueError('IBM poll_interval_sec must be None or finite and positive')
    if receipt_path is not None and not isinstance(receipt_path, (str, os.PathLike)):
        raise ValueError('IBM receipt_path must be a filesystem path')


def prepare_circuit(bqm, backend, *, theta, reps=1, seed_transpiler=0,
                    max_qubits=127, max_depth=10000):
    """Return a measured ISA circuit, canonical labels, and resource metadata.

    Variables and Ising couplings are sorted canonically so equivalent BQMs
    route identically regardless of dict insertion order or Python hash seed.
    Measurements are inserted BEFORE routing. Classical bit i therefore remains
    the ith canonical BQM variable, regardless of initial placement, swaps or
    idle ancillas. Parameters are bound explicitly by parameter object after
    transpilation. The depth guard covers the parameterized circuit before
    binding angles. Transpilation allocates circuits, never a statevector, and
    contacts no service.
    """
    validate_options(theta=theta, reps=reps, seed_transpiler=seed_transpiler,
                     max_qubits=max_qubits, max_depth=max_depth)
    _validate_backend(backend)
    validate_bqm(bqm, min(max_qubits, backend.num_qubits))
    start = time.perf_counter()
    import qaoa_common as qc
    from qaoa_qiskit import cost_operator
    from qiskit.circuit.library import qaoa_ansatz
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    variables = _canonical_variables(bqm)
    h, J, offset = qc.ising_from_bqm(bqm, variables)
    J = dict(sorted(J.items()))
    scale = float(max(np.max(np.abs(h)), max(map(abs, J.values()), default=0)))
    if scale == 0 or not all(math.isfinite(v) for v in [*h, *J.values(), offset]):
        raise ValueError('IBM QAOA needs a nonconstant finite Hamiltonian')
    problem = SimpleNamespace(h=h, J=J, offset=offset, scale=scale, num_qubits=len(variables))
    circuit = qaoa_ansatz(cost_operator(problem), reps=int(reps))
    names = [p.name for p in circuit.parameters]
    expected_names = [f'β[{i}]' for i in range(reps)] + [f'γ[{i}]' for i in range(reps)]
    if names != expected_names:
        raise RuntimeError('unexpected QAOA parameter ordering')
    circuit.measure_all()
    manager = generate_preset_pass_manager(backend=backend, optimization_level=1,
                                          seed_transpiler=int(seed_transpiler))
    isa = manager.run(circuit)
    isa_names = [p.name for p in isa.parameters]
    if isa_names != expected_names:
        raise RuntimeError('transpiler altered QAOA parameter ordering')
    depth = isa.depth()
    if depth > max_depth:
        raise ValueError(f'IBM routed depth {depth} exceeds max_depth={max_depth}')
    active = {isa.find_bit(q).index for item in isa.data
              if item.operation.name != 'barrier' for q in item.qubits}
    metadata = {
        'backend': backend.name, 'method': 'runtime-fixed-angle',
        'num_qubits': len(variables), 'variables': variables,
        'reps': int(reps), 'theta': [float(x) for x in theta],
        'angle_order': 'beta layers, then gamma layers', 'hamiltonian_scale': scale,
        'seed_transpiler': int(seed_transpiler), 'optimization_level': 1,
        'max_qubits': int(max_qubits), 'max_depth': int(max_depth),
        'target_qubits': backend.num_qubits, 'circuit_register_qubits': isa.num_qubits,
        'active_physical_qubits': len(active), 'circuit_depth': depth,
        'two_qubit_gates': sum(len(item.qubits) == 2 and item.operation.name != 'barrier'
                               for item in isa.data),
        'operation_counts': dict(isa.count_ops()),
        'final_layout': isa.layout.final_index_layout() if isa.layout else list(range(len(variables))),
        'classical_bit_order': 'canonical BQM variables; routing is already accounted for by measurements',
        'transpile_time_sec': time.perf_counter() - start,
        'qiskit': importlib.metadata.version('qiskit'),
        'qiskit_ibm_runtime': importlib.metadata.version('qiskit-ibm-runtime'),
    }
    binding = {param: float(val) for param, val in zip(isa.parameters, theta)}
    return isa.assign_parameters(binding), variables, metadata


def _decode_counts_to_sampleset(bqm, variables, counts, shots):
    if not isinstance(counts, dict) or not counts or sum(counts.values()) != shots:
        raise ValueError('unexpected total shot count')
    decoded = []
    for key, count in counts.items():
        if (not isinstance(key, str) or len(key) != len(variables) or set(key) - {'0', '1'}
                or isinstance(count, bool) or not isinstance(count, numbers.Integral) or count <= 0):
            raise ValueError('invalid bitstring or occurrence count')
        decoded.append((tuple(int(bit) for bit in reversed(key)), int(count)))
    # Canonical (-count, bits) ordering matches Aer QAOA for deterministic tie-breaking.
    decoded.sort(key=lambda item: (-item[1], item[0]))
    return dimod.SampleSet.from_samples_bqm(
        ([bits for bits, _ in decoded], variables),
        bqm, num_occurrences=[count for _, count in decoded])


def collect_ibm_job(bqm, job, variables, metadata, *, shots, local=False,
                    result_timeout_sec=300, max_execution_time_sec=300,
                    poll_interval_sec=None, receipt_path=None):
    """Wait for a submitted IBM Runtime job, validate counts, and return SampleSet.

    Polls locally at 0.1 s or remotely with backoff starting at 5.0 s (capped at
    30.0 s), tolerating transient status-polling errors until ``result_timeout_sec``
    (or indefinitely when ``result_timeout_sec is None``). Never cancels or
    resubmits a remote job on timeout/error/interrupt; preserves the job ID and
    any ``receipt_path`` so paid results can be recovered via ``retrieve_bqm_ibm``.
    """
    job_id = job.job_id()
    base_interval = (float(poll_interval_sec) if poll_interval_sec is not None
                     else (0.1 if local else 5.0))
    max_interval = base_interval if local else max(30.0, base_interval)
    start = time.perf_counter()
    deadline = None if result_timeout_sec is None else start + float(result_timeout_sec)
    receipt_note = f' (receipt saved at {receipt_path})' if receipt_path else ''
    try:
        interval = base_interval
        while True:
            try:
                done = bool(job.in_final_state())
                interval = base_interval
            except Exception:
                if deadline is not None and time.perf_counter() >= deadline:
                    raise TimeoutError('result deadline exceeded during status polling') from None
                done = False
            if done:
                break
            if deadline is not None:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    raise TimeoutError('result deadline exceeded')
                sleep_sec = min(interval, remaining)
            else:
                sleep_sec = interval
            time.sleep(max(0.0, sleep_sec))
            if not local:
                interval = min(max_interval, interval * 1.5)
        counts = job.result()[0].data.meas.get_counts()
        samples = _decode_counts_to_sampleset(bqm, variables, counts, int(shots))
    except KeyboardInterrupt:
        print(f'Interrupted while waiting for IBM job {job_id}{receipt_note}; '
              'remote job was NOT cancelled. Retrieve later via retrieve_bqm_ibm / --ibm-resume.',
              file=sys.stderr)
        raise
    except Exception as error:
        raise RuntimeError(
            f'IBM job {job_id}: result unavailable or invalid ({type(error).__name__}){receipt_note}; '
            'remote job was NOT cancelled or resubmitted — retrieve via retrieve_bqm_ibm / --ibm-resume '
            'before submitting another') from None

    out_meta = dict(metadata)
    out_meta.update(job_id=job_id, execution='local' if local else 'hardware',
                    shots=int(shots), sample_time_sec=time.perf_counter() - start,
                    result_timeout_sec=result_timeout_sec,
                    max_execution_time_sec=int(max_execution_time_sec),
                    runtime_usage=None, usage_status='not_applicable' if local else 'unavailable')
    if receipt_path is not None:
        out_meta['receipt_path'] = str(receipt_path)
    if not local:
        try:
            metrics = job.metrics()
            usage = metrics.get('usage') if isinstance(metrics, dict) else None
            if isinstance(usage, dict):
                out_meta['runtime_usage'] = {key: usage[key] for key in
                    ('status', 'seconds', 'quantum_seconds', 'qpu_charge_time_seconds')
                    if key in usage}
                out_meta['usage_status'] = usage.get('status', 'unspecified')
        except Exception:
            # Metrics retrieval must not discard already validated samples.
            pass
    if receipt_path is not None:
        _atomic_write_json(receipt_path, {
            'schema': 1, 'status': 'completed', 'job_id': job_id,
            'backend': out_meta.get('backend'), 'execution': out_meta['execution'],
            'shots': int(shots), 'variables': list(variables),
            'metadata': out_meta,
        })
    samples.info['qaoa_metadata'] = out_meta
    return samples


def retrieve_bqm_ibm(bqm, *, receipt_path=None, job=None, service=None,
                     job_id=None, variables=None, metadata=None, shots=None,
                     local=False, result_timeout_sec=None, poll_interval_sec=None):
    """Retrieve and score an already-submitted IBM Runtime job without resubmitting.

    Accepts either a persisted ``receipt_path`` written by ``solve_bqm_ibm`` or
    explicit ``job`` / ``(service, job_id)`` + ``variables`` + ``shots``.
    """
    receipt = None
    if receipt_path is not None:
        receipt = json.loads(Path(receipt_path).read_text())
        job_id = job_id or receipt['job_id']
        variables = variables if variables is not None else receipt['variables']
        metadata = metadata if metadata is not None else dict(receipt.get('metadata', {}))
        shots = shots if shots is not None else int(receipt['shots'])
        local = receipt.get('execution') == 'local' if not local else local
    if job is None:
        if service is None or not job_id:
            raise ValueError('retrieve_bqm_ibm requires job or (service and job_id / receipt_path)')
        job = service.job(job_id)
    if variables is None or shots is None:
        raise ValueError('retrieve_bqm_ibm requires variables and shots (or receipt_path)')
    if list(variables) != _canonical_variables(bqm) and set(variables) != set(bqm.variables):
        raise ValueError('receipt variables do not match the supplied BQM')
    base_meta = dict(metadata or {})
    max_exec = int(base_meta.get('max_execution_time_sec', 300))
    return collect_ibm_job(
        bqm, job, list(variables), base_meta, shots=int(shots), local=local,
        result_timeout_sec=result_timeout_sec, max_execution_time_sec=max_exec,
        poll_interval_sec=poll_interval_sec, receipt_path=receipt_path)


def solve_bqm_ibm(bqm, *, backend, theta, reps=1, shots=2500, seed_transpiler=0,
                  max_qubits=127, max_depth=10000, result_timeout_sec=300,
                  max_execution_time_sec=300, poll_interval_sec=None,
                  allow_hardware=False, receipt_path=None):
    """Sample supplied angles once; return original BQM energies and a receipt.

    Non-local backends require ``allow_hardware=True`` to prevent accidental QPU
    spend. When ``receipt_path`` is set, a durable receipt JSON is written
    atomically right after submission so any timeout, transient poll error, or
    interrupt can be recovered later via ``retrieve_bqm_ibm`` without
    resubmitting. Setting ``result_timeout_sec=None`` waits until the job
    reaches a terminal state without timing out queued paid jobs. The service
    execution-time cap excludes queue time. Runtime usage is service accounting,
    not circuit duration; local runs leave that usage unmeasured.
    """
    validate_options(theta=theta, reps=reps, shots=shots, seed_transpiler=seed_transpiler,
                     max_qubits=max_qubits, max_depth=max_depth,
                     result_timeout_sec=result_timeout_sec,
                     max_execution_time_sec=max_execution_time_sec,
                     poll_interval_sec=poll_interval_sec,
                     allow_hardware=allow_hardware, receipt_path=receipt_path)
    _validate_backend(backend)
    local = is_local_backend(backend)
    if not local and not allow_hardware:
        raise ValueError(
            'Refusing to submit a paid IBM Runtime hardware job without '
            'allow_hardware=True (--allow-ibm-hardware)')
    from qiskit_ibm_runtime.executor_sampler import Sampler
    # The fake backend can expand the register; Aer discards idle ancillas.
    # Bound active logical input before any local sampling dispatch.
    validate_bqm(bqm, min(max_qubits, backend.num_qubits, 24 if local else max_qubits))
    isa, variables, metadata = prepare_circuit(
        bqm, backend, theta=theta, reps=reps, seed_transpiler=seed_transpiler,
        max_qubits=max_qubits, max_depth=max_depth)
    if local and metadata['active_physical_qubits'] > 24:
        raise ValueError('local Runtime sampling requires at most 24 active routed qubits')
    options = {'max_execution_time': int(max_execution_time_sec),
               'twirling': {'enable_gates': False, 'enable_measure': False},
               'dynamical_decoupling': {'enable': False}}
    if local:
        options['simulator'] = {'seed_simulator': int(seed_transpiler)}
    sampler = Sampler(mode=backend, options=options)
    job = sampler.run([isa], shots=int(shots))
    job_id = job.job_id()
    metadata['max_execution_time_sec'] = int(max_execution_time_sec)
    if receipt_path is not None:
        _atomic_write_json(receipt_path, {
            'schema': 1, 'status': 'submitted', 'job_id': job_id,
            'backend': metadata['backend'], 'execution': 'local' if local else 'hardware',
            'shots': int(shots), 'variables': list(variables),
            'metadata': metadata,
        })
    return collect_ibm_job(
        bqm, job, variables, metadata, shots=int(shots), local=local,
        result_timeout_sec=result_timeout_sec,
        max_execution_time_sec=int(max_execution_time_sec),
        poll_interval_sec=poll_interval_sec, receipt_path=receipt_path)
