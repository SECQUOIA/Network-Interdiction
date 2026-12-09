"""Independent minor-certificate checks and actual bounded minorminer calls."""
import json

import dimod
import networkx as nx
import pytest

import profile_embedding as pe


def test_source_retains_isolates_but_omits_zero_couplers():
    bqm = dimod.BQM({'a': 1, 'b': 0, 'isolated': 0}, {('a', 'b'): 2, ('b', 'isolated'): 0}, 0, 'BINARY')
    graph = pe.interaction_graph(bqm)
    assert set(graph) == {'a', 'b', 'isolated'}
    assert set(graph.edges) == {('a', 'b')}
    result = pe.embedding_attempt(graph, nx.path_graph(5), seed=0, timeout=5)
    assert result['status'] == 'embedded' and result['physical_qubits'] == 3
    assert result['wall_clock_truncated'] is False
    assert len(result['embedding']) == 3


@pytest.mark.parametrize('mapping,reason', [
    ({'a': [0]}, 'cover'),
    ({'a': [], 'b': [1]}, 'empty'),
    ({'a': [0, 0], 'b': [1]}, 'duplicated'),
    ({'a': [9], 'b': [1]}, 'outside'),
    ({'a': [0, 1], 'b': [1]}, 'overlap'),
    ({'a': [0, 2], 'b': [1]}, 'disconnected'),
    ({'a': [0], 'b': [3]}, 'coupler'),
])
def test_invalid_certificates_are_rejected(mapping, reason):
    with pytest.raises(ValueError, match=reason):
        pe.audit_embedding(nx.Graph([('a', 'b')]), nx.path_graph(4), mapping)


def test_complete_triangle_certificate_and_statistics():
    source, target = nx.complete_graph(3), nx.cycle_graph(4)
    result = pe.embedding_attempt(source, target, seed=0, timeout=5)
    assert result['status'] == 'embedded'
    assert result['physical_qubits'] == 4
    assert result['max_chain_length'] == 2
    assert result['overhead_ratio'] == pytest.approx(4/3)
    assert result['chain_length_histogram'] == {'1': 2, '2': 1}
    mapping = {row['variable']: row['chain'] for row in result['embedding']}
    # Contracting all chains must yield the source triangle.
    contracted = nx.Graph()
    contracted.add_nodes_from(source)
    reverse = {q: v for v, chain in mapping.items() for q in chain}
    contracted.add_edges_from((reverse[u], reverse[v]) for u, v in target.edges
                             if reverse[u] != reverse[v])
    assert nx.is_isomorphic(contracted, source)


def test_size_refusal_failure_and_timeout_are_distinct(monkeypatch):
    monkeypatch.setattr(pe.minorminer, 'find_embedding', lambda *a, **k: pytest.fail('solver dispatched'))
    result = pe.embedding_attempt(nx.path_graph(4), nx.path_graph(3))
    assert result['status'] == 'too_many_logical_variables'
    assert result['embedding_time_sec'] is None
    assert result['wall_clock_truncated'] is None

    times = iter([10.0, 10.2, 20.0, 21.5, 30.0, 31.5])
    monkeypatch.setattr(pe.time, 'perf_counter', lambda: next(times))
    monkeypatch.setattr(pe.minorminer, 'find_embedding', lambda *a, **k: {})
    not_found = pe.embedding_attempt(nx.complete_graph(4), nx.path_graph(4), timeout=1.0)
    assert not_found['status'] == 'not_found_within_budget'
    assert not_found['wall_clock_truncated'] is False
    assert not_found['physical_qubits'] is None and not_found['embedding'] is None

    timed_out = pe.embedding_attempt(nx.complete_graph(4), nx.path_graph(4), timeout=1.0)
    assert timed_out['status'] == 'timed_out'
    assert timed_out['wall_clock_truncated'] is True

    monkeypatch.setattr(pe.minorminer, 'find_embedding', lambda *a, **k: {0: [0], 1: [1]})
    truncated_embed = pe.embedding_attempt(nx.path_graph(2), nx.path_graph(3), timeout=1.0)
    assert truncated_embed['status'] == 'embedded'
    assert truncated_embed['wall_clock_truncated'] is True


def test_seed_and_work_controls_reach_native_boundary(monkeypatch):
    calls = []
    def finder(source, target, **options):
        calls.append(options)
        return {0: [0], 1: [1]}
    monkeypatch.setattr(pe.minorminer, 'find_embedding', finder)
    result = pe.embedding_attempt(
        nx.path_graph(2), nx.path_graph(3), seed=71, tries=3,
        max_no_improvement=5, chainlength_patience=4, timeout=12.5)
    assert calls == [dict(random_seed=71, timeout=12.5, tries=3,
                          max_no_improvement=5, chainlength_patience=4, threads=1)]
    assert result['tries'] == 3
    assert result['max_no_improvement'] == 5
    assert result['chainlength_patience'] == 4
    assert result['timeout_sec'] == 12.5


def test_invalid_controls_and_invalid_return_fail_closed(monkeypatch):
    monkeypatch.setattr(pe.minorminer, 'find_embedding', lambda *a, **k: pytest.fail('solver dispatched'))
    for options in [
        dict(seed=-1), dict(seed=True), dict(timeout=0), dict(timeout=float('nan')),
        dict(tries=0), dict(tries=True), dict(max_no_improvement=-1),
        dict(chainlength_patience=-1), dict(chainlength_patience=False),
    ]:
        with pytest.raises(ValueError):
            pe.embedding_attempt(nx.path_graph(2), nx.path_graph(3), **options)
    monkeypatch.setattr(pe.minorminer, 'find_embedding', lambda *a, **k: {0: [0]})
    with pytest.raises(ValueError, match='cover'):
        pe.embedding_attempt(nx.path_graph(2), nx.path_graph(3))


def test_target_identities_and_seeded_repeatability():
    for name, sizes in [('P16', (5640, 40484)), ('Z12', (4800, 45864))]:
        target = pe.topology(name)
        assert (len(target), target.number_of_edges()) == sizes
        source = nx.complete_graph(5)
        a = pe.embedding_attempt(source, target, seed=3, tries=1,
                                 max_no_improvement=10, chainlength_patience=10, timeout=60)
        b = pe.embedding_attempt(source, target, seed=3, tries=1,
                                 max_no_improvement=10, chainlength_patience=10, timeout=60)
        assert a['status'] == b['status'] == 'embedded'
        assert a['wall_clock_truncated'] is False and b['wall_clock_truncated'] is False
        assert a['embedding'] == b['embedding']
        assert a['qpu_time_sec'] is None


@pytest.mark.parametrize('bad_args', [
    ['--case', 'testcases/tiny_a.flow:1:auto', '--out', 'unused.json'],
    ['--case', 'testcases/tiny_a.flow:-1:6', '--out', 'unused.json'],
    ['--case', 'testcases/tiny_a.flow:1:0', '--out', 'unused.json'],
    ['--case', 'testcases/tiny_a.flow:1:6', '--seed', '-1', '--out', 'unused.json'],
    ['--case', 'testcases/tiny_a.flow:1:6', '--timeout', '0', '--out', 'unused.json'],
    ['--case', 'testcases/tiny_a.flow:1:6', '--tries', '0', '--out', 'unused.json'],
    ['--case', 'testcases/tiny_a.flow:1:6', '--max-no-improvement', '-1', '--out', 'unused.json'],
    ['--case', 'testcases/tiny_a.flow:1:6', '--chainlength-patience', '-1', '--out', 'unused.json'],
])
def test_cli_rejects_invalid_arguments(bad_args, tmp_path):
    args = [str(tmp_path / 'out.json') if item == 'unused.json' else item for item in bad_args]
    with pytest.raises(SystemExit) as err:
        pe.main(args)
    assert err.value.code == 2


def test_cli_rejects_budget_exceeding_edges(tmp_path):
    with pytest.raises(ValueError, match='budget exceeds'):
        pe.main(['--case', 'testcases/tiny_a.flow:99:6', '--topology', 'P16',
                 '--out', str(tmp_path / 'out.json')])


def test_atomic_write_preserves_prior_report_on_serialization_failure(tmp_path):
    out = tmp_path / 'report.json'
    pe._atomic_write_json(out, {'rows': [1]})
    with pytest.raises(TypeError):
        pe._atomic_write_json(out, {'bad': object()})
    assert json.loads(out.read_text()) == {'rows': [1]}
    assert list(tmp_path.iterdir()) == [out]
