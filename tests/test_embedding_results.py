"""Live end-to-end CLI tests verifying emitted reports with Ocean's verifier."""
import hashlib
import json
from collections import Counter
from pathlib import Path

from dwave.embedding import verify_embedding
import networkx as nx

import network_interdiction as ni
import profile_embedding as pe

ROOT = Path(__file__).resolve().parents[1]


def test_cli_end_to_end_from_external_cwd_and_ocean_verification(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / 'nested' / 'embedding_report.json'
    rc = pe.main([
        '--case', 'testcases/tiny_a.flow:1:6',
        '--case', 'testcases/tiny_b.flow:2:6',
        '--topology', 'P16',
        '--topology', 'Z12',
        '--seed', '0',
        '--tries', '1',
        '--max-no-improvement', '10',
        '--chainlength-patience', '10',
        '--timeout', '60',
        '--out', str(out),
    ])
    assert rc == 0
    assert out.exists()
    # Atomic swap must leave no stray temporary files behind.
    assert list(out.parent.iterdir()) == [out]

    report = json.loads(out.read_text())
    assert report['source_commit'] is not None and len(report['source_commit']) == 40
    for name in ('profile_embedding.py', 'network_interdiction.py', 'run_benchmark.py'):
        assert report['source_sha256'][name] == hashlib.sha256((ROOT / name).read_bytes()).hexdigest()

    graphs = {}
    for name in ('P16', 'Z12'):
        target = graphs[name] = pe.topology(name)
        assert report['topologies'][name]['graph_sha256'] == pe.graph_digest(target)

    rows = report['rows']
    assert len(rows) == 4
    assert {(r['instance'], r['topology'], r['seed']) for r in rows} == {
        (inst, topo, 0)
        for inst in ('testcases/tiny_a.flow', 'testcases/tiny_b.flow')
        for topo in ('P16', 'Z12')
    }

    for row in rows:
        case_path = ROOT / row['instance']
        assert row['input_sha256'] == hashlib.sha256(case_path.read_bytes()).hexdigest()
        assert row['tries'] == 1
        assert row['max_no_improvement'] == 10
        assert row['chainlength_patience'] == 10
        assert row['threads'] == 1
        assert row['timeout_sec'] == 60.0
        assert row['wall_clock_truncated'] is False
        assert row['qpu_time_sec'] is None
        assert row['status'] == 'embedded'

        network, src, sink = ni.read_flow_file(str(case_path))
        bqm = ni.nip_to_qubo(row['budget'], network, src, sink,
                             row['cardinality_penalty'], row['dual_penalty'])
        source = nx.Graph()
        source.add_nodes_from(bqm.variables)
        source.add_edges_from((u, v) for (u, v), coeff in bqm.quadratic.items() if coeff != 0)
        target = graphs[row['topology']]

        assert pe.graph_digest(source) == row['source_graph_sha256']
        assert pe.graph_digest(target) == row['target_graph_sha256']
        assert len(source) == row['logical_variables']
        assert source.number_of_edges() == row['logical_interactions']

        mapping = {entry['variable']: entry['chain'] for entry in row['embedding']}
        assert len(mapping) == len(row['embedding']) == len(source)
        assert set(mapping) == set(source)
        assert verify_embedding(mapping, source, target)

        lengths = [len(chain) for chain in mapping.values()]
        occupied = {q for chain in mapping.values() for q in chain}
        assert len(occupied) == sum(lengths) == row['physical_qubits']
        assert row['overhead_ratio'] == len(occupied) / len(source)
        assert row['mean_chain_length'] == sum(lengths) / len(lengths)
        assert row['max_chain_length'] == max(lengths)
        assert row['chain_length_histogram'] == {str(k): v for k, v in Counter(lengths).items()}
        assert row['embedding_time_sec'] >= 0
