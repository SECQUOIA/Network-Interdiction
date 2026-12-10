"""Bounded offline minor-embedding overhead on ideal P16/Z12 topology models.

No DWaveSampler, credentials, live working graph or quantum job is involved.
Each retained mapping is independently checked as a graph minor certificate.
Deterministic work controls (tries, max_no_improvement, chainlength_patience)
govern the heuristic search; timeout is a safety ceiling only, and wall-clock
preemption is recorded explicitly. An unsuccessful heuristic attempt is not an
infeasibility proof.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import numbers
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

import dwave_networkx as dnx
import minorminer
import networkx as nx

import network_interdiction as ni
from run_benchmark import parse_case

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_TRIES = 1
DEFAULT_MAX_NO_IMPROVEMENT = 10
DEFAULT_CHAINLENGTH_PATIENCE = 10
DEFAULT_TIMEOUT = 600.0


def topology(name):
    # dwave-graphs currently requires NumPy >=2, incompatible with this repo's
    # pyqubo NumPy<2 contract. Retain the already-declared compatible generator.
    if name == 'P16':
        return dnx.pegasus_graph(16, fabric_only=True)
    if name == 'Z12':
        return dnx.zephyr_graph(12, t=4)
    raise ValueError('topology must be P16 or Z12')


def interaction_graph(bqm):
    """Include every variable, including isolates, but only nonzero couplings."""
    if not all(math.isfinite(v) for v in [bqm.offset, *bqm.linear.values(), *bqm.quadratic.values()]):
        raise ValueError('BQM coefficients must be finite')
    graph = nx.Graph()
    graph.add_nodes_from(bqm.variables)
    graph.add_edges_from((u, v) for (u, v), value in bqm.quadratic.items() if value != 0)
    return graph


def graph_digest(graph):
    """Hash labeled nodes and edges, including isolates (CLI labels: str/int)."""
    nodes = sorted(graph, key=lambda x: (type(x).__name__, repr(x)))
    index = {node: i for i, node in enumerate(nodes)}
    edges = sorted(tuple(sorted((index[u], index[v]))) for u, v in graph.edges)
    return hashlib.sha256(json.dumps([nodes, edges], separators=(',', ':')).encode()).hexdigest()


def audit_embedding(source, target, embedding):
    """Check coverage, chain membership/connectivity/disjointness, and couplers."""
    if set(embedding) != set(source):
        raise ValueError('embedding must cover every logical variable exactly')
    occupied = set()
    target_nodes = set(target)
    chains = {}
    for variable, chain in embedding.items():
        nodes = set(chain)
        if not nodes or len(nodes) != len(chain) or not nodes <= target_nodes:
            raise ValueError('chain is empty, duplicated, or outside the target')
        if occupied & nodes:
            raise ValueError('chains overlap')
        if not nx.is_connected(target.subgraph(nodes)):
            raise ValueError('chain is disconnected')
        occupied.update(nodes)
        chains[variable] = nodes
    for u, v in source.edges:
        if not any(neighbor in chains[v] for qubit in chains[u] for neighbor in target[qubit]):
            raise ValueError('logical interaction has no inter-chain coupler')
    lengths = [len(chain) for chain in chains.values()]
    return {'physical_qubits': len(occupied), 'overhead_ratio': len(occupied)/len(source),
            'max_chain_length': max(lengths), 'mean_chain_length': sum(lengths)/len(lengths),
            'chain_length_histogram': {str(k): lengths.count(k) for k in sorted(set(lengths))}}


def _validate_nonnegative_int(value, name, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def embedding_attempt(source, target, *, seed=0, tries=DEFAULT_TRIES,
                      max_no_improvement=DEFAULT_MAX_NO_IMPROVEMENT,
                      chainlength_patience=DEFAULT_CHAINLENGTH_PATIENCE,
                      timeout=DEFAULT_TIMEOUT):
    """One seeded, single-thread minorminer call with pinned algorithmic limits."""
    if (isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or
            not 0 <= seed < 2**32):
        raise ValueError('seed must be an integer in 0..2**32-1')
    tries = _validate_nonnegative_int(tries, 'tries', minimum=1)
    max_no_improvement = _validate_nonnegative_int(
        max_no_improvement, 'max_no_improvement', minimum=0)
    chainlength_patience = _validate_nonnegative_int(
        chainlength_patience, 'chainlength_patience', minimum=0)
    if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('timeout must be finite and positive')
    if not source or source.is_directed() or target.is_directed() or nx.number_of_selfloops(source):
        raise ValueError('source must be nonempty and graphs must be undirected without source loops')
    result = dict(seed=int(seed), tries=tries,
                  max_no_improvement=max_no_improvement,
                  chainlength_patience=chainlength_patience,
                  timeout_sec=float(timeout), threads=1,
                  wall_clock_truncated=None,
                  logical_variables=len(source), logical_interactions=source.number_of_edges(),
                  source_graph_sha256=graph_digest(source), target_graph_sha256=graph_digest(target),
                  target_qubits=len(target), target_couplers=target.number_of_edges(),
                  physical_qubits=None, overhead_ratio=None, max_chain_length=None,
                  mean_chain_length=None, chain_length_histogram=None, embedding=None,
                  embedding_time_sec=None, qpu_time_sec=None)
    if len(source) > len(target):
        result['status'] = 'too_many_logical_variables'
        return result
    start = time.perf_counter()
    mapping = minorminer.find_embedding(
        source, target, random_seed=int(seed), timeout=float(timeout),
        tries=tries, max_no_improvement=max_no_improvement,
        chainlength_patience=chainlength_patience, threads=1)
    elapsed = time.perf_counter() - start
    truncated = elapsed >= float(timeout)
    result['embedding_time_sec'] = elapsed
    result['wall_clock_truncated'] = truncated
    if not mapping:
        result['status'] = 'timed_out' if truncated else 'not_found_within_budget'
        return result
    result.update(audit_embedding(source, target, mapping))
    result.update(status='embedded', embedding=[{'variable': v, 'chain': sorted(mapping[v])}
                                               for v in source])
    return result


def _git_head(repo_root):
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=repo_root,
            stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _resolve_case_path(path, repo_root):
    candidate = Path(path)
    if candidate.exists() or candidate.is_absolute():
        return candidate
    repo_candidate = repo_root / candidate
    return repo_candidate if repo_candidate.exists() else candidate


def _atomic_write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, separators=(',', ':')) + '\n'
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
                mode='w', encoding='utf-8', dir=path.parent,
                prefix=f'.{path.name}.', suffix='.tmp', delete=False) as handle:
            tmp_path = Path(handle.name)
            handle.write(serialized)
            handle.flush()
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', action='append', type=parse_case, required=True)
    parser.add_argument('--topology', action='append', choices=['P16', 'Z12'])
    parser.add_argument('--seed', action='append', type=int)
    parser.add_argument('--tries', type=int, default=DEFAULT_TRIES,
                        help='deterministic minorminer restart budget (default: 1)')
    parser.add_argument('--max-no-improvement', type=int, default=DEFAULT_MAX_NO_IMPROVEMENT,
                        help='deterministic plateau iteration limit per try (default: 10)')
    parser.add_argument('--chainlength-patience', type=int, default=DEFAULT_CHAINLENGTH_PATIENCE,
                        help='deterministic chain-length refinement patience (default: 10)')
    parser.add_argument('--timeout', type=float, default=DEFAULT_TIMEOUT,
                        help='generous wall-clock safety ceiling in seconds (default: 600); '
                             'runs hitting this ceiling are flagged wall_clock_truncated')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    if any(lam == 'auto' or not math.isfinite(lam) or lam <= 0 or budget < 0
           for _, budget, lam in args.case):
        parser.error('provide a nonnegative budget and explicit finite positive lambda')
    seeds = args.seed or [0]
    if (not math.isfinite(args.timeout) or args.timeout <= 0
            or any(not 0 <= s < 2**32 for s in seeds)
            or args.tries < 1 or args.max_no_improvement < 0
            or args.chainlength_patience < 0):
        parser.error('invalid search controls: timeout must be positive/finite, '
                     'seeds in 0..2**32-1, tries >= 1, and patience limits >= 0')
    repo_root = REPO_ROOT
    report = {
        'source_commit': _git_head(repo_root),
        'source_sha256': {name: hashlib.sha256((repo_root / name).read_bytes()).hexdigest()
                          for name in ('profile_embedding.py', 'network_interdiction.py',
                                       'run_benchmark.py')},
        'argv': list(argv) if argv is not None else sys.argv[1:],
        'python': platform.python_version(), 'platform': platform.platform(),
        'packages': {name: importlib.metadata.version(name) for name in
                     ('minorminer', 'dwave-networkx', 'networkx', 'dimod', 'pyqubo', 'numpy')},
        'threads': {name: os.environ.get(name) for name in
                    ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
        'scope': 'Ideal topology models only, no defective/live working graph, '
                 'sampler, account or QPU. Portable reproducibility requires completion '
                 'within the deterministic algorithmic controls without hitting --timeout. '
                 'A failed heuristic attempt does not prove infeasibility.',
        'topologies': {}, 'rows': [],
    }
    for name in args.topology or ['P16', 'Z12']:
        target = topology(name)
        report['topologies'][name] = dict(qubits=len(target), couplers=target.number_of_edges(),
                                         graph_sha256=graph_digest(target))
        for path, budget, lam in args.case:
            resolved = _resolve_case_path(path, repo_root)
            graph, source, sink = ni.read_flow_file(str(resolved))
            if budget > len(graph.edges):
                raise ValueError('budget exceeds number of edges')
            start = time.perf_counter()
            bqm = ni.nip_to_qubo(budget, graph, source, sink, lam, lam+1)
            logical = interaction_graph(bqm)
            construction = time.perf_counter()-start
            input_digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
            for seed in seeds:
                row = embedding_attempt(
                    logical, target, seed=seed, tries=args.tries,
                    max_no_improvement=args.max_no_improvement,
                    chainlength_patience=args.chainlength_patience,
                    timeout=args.timeout)
                row.update(instance=str(path), budget=budget, cardinality_penalty=lam,
                           dual_penalty=lam+1, topology=name,
                           input_sha256=input_digest,
                           bqm_graph_build_time_sec=construction)
                report['rows'].append(row)
                _atomic_write_json(args.out, report)
                print(f"{name} {path} seed={seed}: {row['status']}, "
                      f"{row['logical_variables']} logical / {row['physical_qubits']} physical", flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
