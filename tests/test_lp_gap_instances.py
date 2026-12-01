"""Two-wall networks where the LP relaxation falls short (lp_gap_instances.py)."""
import contextlib
import io
from pathlib import Path

import networkx as nx
import pandas
import pytest

import budget_curves as bc
import classical_baselines as cb
import lp_gap_instances as lg
import network_interdiction as ni
import run_benchmark as rb
from test_gurobi_trajectory import require_gurobi
from test_lambda_window import require_unrestricted_gurobi

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results' / 'lp_gap_cases.csv'
# Two-wall MILPs up to K = 6 (at most 200 variables) fit the size-limited
# license pip installs, as in CI; larger ones need a full license.
LARGEST_K_FOR_PIP_LICENSE = 6


def require_gurobi_for(K):
    if K <= LARGEST_K_FOR_PIP_LICENSE:
        require_gurobi()
    else:
        require_unrestricted_gurobi()


def read(path):
    return pandas.read_csv(path, comment='#')


@pytest.fixture(autouse=True)
def _repo_root(monkeypatch):
    # The catalog and --print-cases use paths relative to the repository.
    monkeypatch.chdir(ROOT)


# ── the generator ───────────────────────────────────────────────────────────
@pytest.mark.parametrize('K, N, middle, seed', [
    (1, 3, 'dense', 0), (3, 3, 'dense', 0), (4, 2, 'dense', 0),
    (2, 3, 'sparse', None)])
def test_two_wall_rejects_shapes_without_two_walls(K, N, middle, seed):
    with pytest.raises(ValueError):
        lg.two_wall(K, N, middle, seed)


@pytest.mark.parametrize('K, N', [(2, 3), (2, 4), (3, 4), (3, 5), (3, 6)])
def test_uniform_two_wall_has_the_closed_form_curve(K, N):
    """f(k) = 10(N - k) for k < K and f(K) = 0, by enumeration."""
    graph, source, sink = lg.two_wall(K, N)
    curve = [flow for flow, _ in bc.budget_curve(graph, source, sink, 'brute')]
    assert curve == [10 * (N - k) for k in range(K)] + [0]


@pytest.mark.parametrize('K', range(2, 9))
def test_uniform_two_wall_lp_bound_is_the_chord_to_zero(K):
    """The LP bound is 10N(1 - B/K), so at B = K - 1 it is 20 for N = 2K."""
    N = 2 * K
    graph, source, sink = lg.two_wall(K, N)
    for budget in range(K + 1):
        bound = cb.lp_round_repair(graph, source, sink, budget)['lower_bound']
        assert bound == pytest.approx(10 * N * (1 - budget / K), abs=1e-9)


@pytest.mark.parametrize('K', range(4, 9))
def test_uniform_two_wall_optimum_is_k_plus_one_over_two_times_the_lp(K):
    """Gurobi confirms the closed form beyond what enumeration can reach."""
    require_gurobi_for(K)
    N = 2 * K
    graph, source, sink = lg.two_wall(K, N)
    with contextlib.redirect_stdout(io.StringIO()):
        _, plan = ni.solve_nip_gurobi(graph, source, sink, K - 1)
    optimum = rb.max_flow(graph, source, sink, plan)
    bound = cb.lp_round_repair(graph, source, sink, K - 1)['lower_bound']
    assert optimum == 10 * (K + 1)
    assert optimum / bound == pytest.approx((K + 1) / 2, rel=1e-9)


def test_committed_networks_match_the_generator(tmp_path):
    paths = lg.write_catalog(tmp_path)
    assert len(paths) == len(lg.CATALOG) == 30
    for entry, path in zip(lg.CATALOG, paths):
        assert Path(path).read_bytes() == (ROOT / lg.instance_path(*entry)).read_bytes()
    assert sorted(p.name for p in (ROOT / lg.LP_GAP_DIR).iterdir()) == sorted(
        lg.instance_name(*entry) for entry in lg.CATALOG)


@pytest.mark.parametrize('entry', lg.CATALOG, ids=lambda entry: lg.instance_name(*entry))
def test_catalog_network_has_its_two_walls(entry):
    """
    K heavy arcs out of the source and N light arcs into the sink, middle
    arcs of 2M; K arc-disjoint paths, and cutting the heavy arcs stops all
    flow, so f first reaches 0 at k = K.
    """
    K, N, middle, _ = entry
    M = lg.heavy_capacity(K, N)
    graph, source, sink = ni.read_flow_file(ROOT / lg.instance_path(*entry))
    heavy = [graph[source][a]['weight'] for a in graph.successors(source)]
    light = [graph[b][sink]['weight'] for b in graph.predecessors(sink)]
    middle_arcs = [(u, v) for u, v in graph.edges() if source not in (u, v)
                   and sink not in (u, v)]
    assert len(heavy) == K and all(0.8 * M <= c <= 1.2 * M for c in heavy)
    assert len(light) == N and all(5 <= c <= 15 for c in light)
    assert all(graph[u][v]['weight'] == 2 * M for u, v in middle_arcs)
    assert all(graph.has_edge(i, K + i) for i in range(1, K + 1))
    assert all(graph.in_degree(b) >= 1 for b in graph.predecessors(sink))
    if middle == 'dense':
        assert len(middle_arcs) == K * N
    assert len(list(nx.edge_disjoint_paths(graph, source, sink))) == K
    assert rb.max_flow(graph, source, sink,
                       [(source, a) for a in graph.successors(source)]) == 0


def test_print_cases_lists_every_budget_to_k_and_the_existing_gaps(capsys):
    assert lg.main(['--print-cases']) == 0
    specs = capsys.readouterr().out.split()
    assert specs[::2] == ['--case'] * (len(specs) // 2)
    printed = [spec.rsplit(':', 2) for spec in specs[1::2]]
    assert all(lam == 'auto' for _, _, lam in printed)
    assert [(path, int(B)) for path, B, _ in printed] == lg.cases()
    curves = read(ROOT / 'results' / 'budget_curves.csv')
    off = curves[~curves['on_envelope']]
    assert lg.cases()[-len(off):] == list(zip(off['instance'], off['k']))
    assert len(off) == 6
    assert len(lg.cases()) == sum(K for K, _, _, _ in lg.CATALOG) + 6 == 156


def test_cli_writes_the_catalog(tmp_path, capsys):
    assert lg.main(['--out', str(tmp_path)]) == 0
    assert 'Wrote 30 networks' in capsys.readouterr().out
    assert len(list(tmp_path.glob('twowall_*.flow'))) == 30


# ── the committed results ───────────────────────────────────────────────────
@pytest.fixture(scope='module')
def results():
    return read(RESULTS)


def two_wall_curves(results):
    """f(0..K) for each two-wall network, from maxflow and the optima."""
    walls = results[results['instance'].str.startswith(lg.LP_GAP_DIR)]
    return {instance: [int(rows['maxflow'].iloc[0])] + list(rows['Opt_NIP'].astype(int))
            for instance, rows in walls.groupby('instance', sort=False)}


def test_results_cover_exactly_the_printed_cases(results):
    assert list(zip(results['instance'], results['B'])) == lg.cases()
    text = RESULTS.read_text()
    assert '# exact backend: gurobi' in text
    assert '# baselines: greedy, lp, lagrangian' in text
    assert results['Bound_conflicts'].isna().all()


def test_two_wall_curves_reach_zero_exactly_at_k(results):
    for instance, curve in two_wall_curves(results).items():
        K = int(instance.split('_K')[1].split('_')[0])
        assert len(curve) == K + 1 and curve[-1] == 0 and min(curve[:-1]) > 0


def test_lp_bound_is_the_envelope_of_the_committed_optima(results):
    """The C1 rule on the new networks: the LP bound is the envelope of f."""
    curves = two_wall_curves(results)
    existing = read(ROOT / 'results' / 'budget_curves.csv').set_index(['instance', 'k'])
    for row in results.itertuples():
        if row.instance in curves:
            envelope = float(bc.lower_envelope(curves[row.instance])[row.B])
        else:
            envelope = existing.loc[(row.instance, row.B), 'envelope']
            assert existing.loc[(row.instance, row.B), 'flow'] == row.Opt_NIP
        assert row.LP_lower_bound == pytest.approx(envelope, rel=1e-9, abs=1e-9)


def test_small_optima_match_enumeration(results):
    for row in results.itertuples():
        if not row.instance.startswith(lg.LP_GAP_DIR) or row.E > 23:
            continue
        graph, source, sink = ni.read_flow_file(ROOT / row.instance)
        assert rb.brute_force_nip_optimum(graph, source, sink, row.B)[0] == row.Opt_NIP


@pytest.mark.parametrize('smallest, largest, cases', [(2, 6, 90), (10, 10, 60)],
                         ids=['K <= 6', 'K = 10'])
def test_two_wall_optima_match_a_fresh_gurobi_solve(results, smallest, largest, cases):
    require_gurobi_for(largest)
    K = pandas.to_numeric(results['instance'].str.extract(r'twowall_K(\d+)_')[0])
    rows = results[K.between(smallest, largest)]
    assert len(rows) == cases
    for row in rows.itertuples():
        graph, source, sink = ni.read_flow_file(ROOT / row.instance)
        with contextlib.redirect_stdout(io.StringIO()):
            _, plan = ni.solve_nip_gurobi(graph, source, sink, row.B)
        assert rb.max_flow(graph, source, sink, plan) == row.Opt_NIP


def test_no_budget_where_the_lp_falls_short_has_a_valid_lambda(results):
    """Off the envelope, the linear-penalty QUBO has no valid lambda."""
    short = results[results['LP_lower_bound'] < results['Opt_NIP'] * (1 - 1e-9)]
    assert len(short) > 100
    assert short['lambda'].isna().all()
    assert (short['lambda_lo'] > short['lambda_hi']).all()
