"""The LP bound equals the lower convex envelope of f (budget_curves.py)."""
import csv
import itertools
import json
from fractions import Fraction
from pathlib import Path

import networkx as nx
import numpy as np
import pandas
import pytest

import budget_curves as bc
import classical_baselines as cb
import network_interdiction as ni
import run_benchmark as rb
from test_gurobi_trajectory import require_gurobi

ROOT = Path(__file__).resolve().parents[1]
CURVES = ROOT / 'results' / 'budget_curves.csv'
BOUNDS = ROOT / 'results' / 'classical_bounds.csv'


def read(path):
    return pandas.read_csv(path, comment='#')


@pytest.mark.parametrize('curve, expected', [
    ([12, 7, 3, 0], [12, 7, 3, 0]),                  # convex: unchanged
    ([10, 8, 0], [10, 5, 0]),                        # 8 lies above the chord
    ([10, 5, 0], [10, 5, 0]),                        # collinear points stay on it
    ([192, 156, 125, 83], [192, Fraction(467, 3), Fraction(358, 3), 83]),
    ([7], [7]),
])
def test_lower_envelope_by_hand(curve, expected):
    assert bc.lower_envelope(curve) == expected


def test_wall_curve_removes_the_largest_capacities_first():
    assert bc.wall_curve([3, 7, 5], 4) == [15, 8, 3, 0]


def _random_network(seed):
    rng = np.random.default_rng(seed)
    graph = nx.DiGraph()
    graph.add_nodes_from(range(5))
    for u in range(5):
        for v in range(5):
            if u != v and rng.random() < 0.35:
                graph.add_edge(u, v, weight=int(rng.integers(1, 20)))
    return graph


def _layered_gap_network():
    # Two capacity-10 entrance arcs feed three capacity-4 exit arcs: f is
    # 12, 8, 0, so f(1) = 8 lies above the envelope's 6 (see
    # test_classical_bounds' integrality-gap example).
    graph = nx.DiGraph()
    graph.add_weighted_edges_from(
        [(0, u, 10) for u in (1, 2)]
        + [(u, v, 100) for u in (1, 2) for v in (3, 4, 5)]
        + [(v, 6, 4) for v in (3, 4, 5)])
    return graph, 0, 6


def _two_wall_network(seed):
    """
    Random entrance and exit walls joined by high-capacity arcs, so the
    best wall can switch as the budget grows and f need not be convex.
    """
    rng = np.random.default_rng(seed)
    entrances = list(range(1, int(rng.integers(2, 4)) + 1))
    exits = list(range(len(entrances) + 1,
                       len(entrances) + int(rng.integers(3, 5)) + 1))
    sink = len(entrances) + len(exits) + 1
    graph = nx.DiGraph()
    graph.add_weighted_edges_from(
        [(0, u, int(rng.integers(5, 16))) for u in entrances]
        + [(u, v, 100) for u in entrances for v in exits]
        + [(v, sink, int(rng.integers(2, 7))) for v in exits])
    return graph, 0, sink


def test_lp_bound_equals_the_envelope_against_brute_force():
    """
    An independent oracle: f by enumeration, the LP by HiGHS. The two-wall
    networks make f non-convex at several budgets, so the LP is checked
    both where it is exact and where it falls short.
    """
    networks = [(_random_network(seed), 0, 4) for seed in range(40)]
    networks += [_two_wall_network(seed) for seed in range(20)]
    networks.append(_layered_gap_network())
    checked = off_envelope = 0
    for graph, source, sink in networks:
        if not nx.has_path(graph, source, sink):
            continue
        curve = [flow for flow, _ in bc.budget_curve(graph, source, sink, 'brute')]
        envelope = bc.lower_envelope(curve)
        for budget in range(len(curve)):
            bound = cb.lp_round_repair(graph, source, sink, budget)['lower_bound']
            assert bound == pytest.approx(float(envelope[budget]), abs=1e-9)
            checked += 1
            off_envelope += envelope[budget] < curve[budget]
    assert checked > 100 and off_envelope >= 5


def test_each_wall_gives_its_budgets_flow():
    graph, source, sink = _layered_gap_network()
    curve = bc.budget_curve(graph, source, sink, 'brute')
    assert [flow for flow, _ in curve] == [12, 8, 0]
    # k = 1 cuts an exit arc (the 3 exits are the wall); k = 2 the entrances.
    assert [(u, v) for u, v, _ in curve[1][1]] == [(3, 6), (4, 6), (5, 6)]
    assert [(u, v) for u, v, _ in curve[2][1]] == [(0, 1), (0, 2)]


def test_cli_writes_curves_with_a_provenance_header(tmp_path):
    cases = tmp_path / 'cases.csv'
    cases.write_text('# comment\ninstance,B\n'
                     f'{ROOT / "testcases/tiny_a.flow"},1\n'
                     f'{ROOT / "testcases/tiny_a.flow"},2\n')
    out = tmp_path / 'curves.csv'
    assert bc.main(['--cases', str(cases), '--exact', 'brute',
                    '--out', str(out)]) == 0
    text = out.read_text()
    assert '# exact backend: brute force' in text
    assert '# networks: the 1 named in' in text
    frame = read(out)
    graph, source, sink = ni.read_flow_file(ROOT / 'testcases/tiny_a.flow')
    assert list(frame['k']) == list(range(len(frame)))
    assert list(frame['flow']) == [rb.brute_force_nip_optimum(graph, source, sink, k)[0]
                                   for k in frame['k']]
    assert frame['flow'].iloc[-1] == 0 and (frame['flow'].iloc[:-1] > 0).all()


# ── the committed curves ────────────────────────────────────────────────────
@pytest.fixture(scope='module')
def curves():
    frame = read(CURVES)
    frame['wall'] = frame['wall'].map(json.loads)
    return frame


def test_curves_cover_every_network_from_zero_to_the_first_zero(curves):
    assert list(dict.fromkeys(curves['instance'])) == list(
        dict.fromkeys(read(BOUNDS)['instance']))
    for _, curve in curves.groupby('instance', sort=False):
        assert list(curve['k']) == list(range(len(curve)))
        assert curve['flow'].iloc[-1] == 0 and (curve['flow'].iloc[:-1] > 0).all()
        assert (np.diff(curve['flow']) <= 0).all()


def test_envelope_and_walls_are_consistent_with_the_flows(curves):
    for _, curve in curves.groupby('instance', sort=False):
        envelope = bc.lower_envelope(list(curve['flow']))
        np.testing.assert_allclose(curve['envelope'], [float(e) for e in envelope])
        assert list(curve['on_envelope']) == [e == f for e, f in zip(envelope, curve['flow'])]
        for row in curve.itertuples():
            # A wall's best k-cut is never below f(k), and at its own k it is f(k).
            g = bc.wall_curve([c for _, _, c in row.wall], len(curve))
            assert g[row.k] == row.flow
            assert all(a >= b for a, b in zip(g, curve['flow']))


def test_lp_bound_of_every_case_is_the_committed_envelope(curves):
    bounds = read(BOUNDS)
    for row in bounds.itertuples():
        curve = curves[curves['instance'] == row.instance].set_index('k')
        flow = curve['flow'].get(row.B, 0)
        envelope = curve['envelope'].get(row.B, 0.0)
        assert flow == row.Opt_NIP
        assert row.LP_lower_bound == pytest.approx(envelope, rel=1e-9, abs=1e-9)


def test_mid_size_curves_match_a_fresh_gurobi_solve(curves):
    require_gurobi()
    mid = curves[curves['instance'].str.startswith('testcases/mid/')]
    assert mid['instance'].nunique() == 9
    for instance, curve in mid.groupby('instance', sort=False):
        graph, source, sink = ni.read_flow_file(ROOT / instance)
        fresh = bc.budget_curve(graph, source, sink, 'gurobi')
        assert [flow for flow, _ in fresh] == list(curve['flow'])


def single_wall(curve):
    """Whether one of the recorded walls is optimal at every budget."""
    flows = list(curve['flow'])
    return any(bc.wall_curve([c for _, _, c in wall], len(flows)) == flows
               for wall in curve['wall'])


def test_networks_without_a_recorded_single_wall_have_none(curves):
    """
    single_wall() only looks at the walls the solver returned. Where it
    finds none, either f is not convex (no single wall can then be optimal
    everywhere, since every g_C is convex) or every s-t cut is checked.
    """
    for instance, curve in curves.groupby('instance', sort=False):
        if single_wall(curve) or not curve['on_envelope'].all():
            continue
        graph, source, sink = ni.read_flow_file(ROOT / instance)
        inner = [v for v in graph if v not in (source, sink)]
        assert len(inner) <= 16, instance
        flows = list(curve['flow'])
        for size in range(len(inner) + 1):
            for extra in itertools.combinations(inner, size):
                side = {source, *extra}
                capacities = [c for u, v, c in graph.edges(data='weight')
                              if u in side and v not in side]
                assert bc.wall_curve(capacities, len(flows)) != flows, instance
