"""Independent cut enumeration and real HiGHS/Gurobi baseline checks."""
import argparse
import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import gurobipy
import networkx as nx
import numpy as np
import pandas
import pytest

import classical_baselines as cb
import network_interdiction as ni
import network_interdiction_plot as plot
import run_benchmark as rb
from test_gurobi_trajectory import require_gurobi

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('name', ['tiny_a', 'tiny_b', 'tiny_c', 'tiny_d'])
@pytest.mark.parametrize('budget', [0, 1, 2])
def test_lp_bound_and_repaired_cut_bracket_enumerated_optimum(name, budget):
    graph, source, sink = ni.read_flow_file(ROOT / 'testcases' / f'{name}.flow')
    result = cb.lp_round_repair(graph, source, sink, budget)
    optimum, _ = rb.brute_force_nip_optimum(graph, source, sink, budget)
    assert result['lower_bound'] <= optimum
    assert result['lower_bound'] == pytest.approx(result['lp_objective'])
    assert result['flow'] >= optimum
    assert len(set(result['interdicted_edges'])) == budget
    assert result['flow'] == rb.max_flow(graph, source, sink, result['interdicted_edges'])
    assert sum(result['fractional_x']) <= budget + 1e-7


@pytest.mark.parametrize('seed', range(8))
def test_bound_is_valid_on_cyclic_fractional_capacity_networks(seed):
    rng = np.random.default_rng(seed)
    graph = nx.DiGraph()
    graph.add_nodes_from(range(5))
    for u in range(5):
        for v in range(5):
            if u != v and rng.random() < 0.3:
                graph.add_edge(u, v, weight=float(rng.integers(1, 20)) * 0.13)
    budget = min(2, len(graph.edges))
    result = cb.lp_round_repair(graph, 0, 4, budget)
    optimum, _ = rb.brute_force_nip_optimum(graph, 0, 4, budget)
    assert result['lower_bound'] <= optimum + 1e-14
    assert result['flow'] >= optimum - 1e-14


def test_rounding_passes_fractional_solution_to_the_same_repair(monkeypatch):
    graph = nx.DiGraph()
    # Deliberately insert edges in reverse sorted order.
    graph.add_weighted_edges_from([(1, 2, 5), (0, 2, 3), (0, 1, 5)], weight='weight')
    actual = cb.linprog
    seen = []
    def altered(*args, **kwargs):
        result = actual(*args, **kwargs)
        result.x[:3] = [0.51, 0.49, 0.50]
        return result
    def repair(g, bits, s, t, b):
        seen.append(bits)
        return [(0, 1)], rb.max_flow(g, s, t, [(0, 1)])
    monkeypatch.setattr(cb, 'linprog', altered)
    monkeypatch.setattr(ni, 'improve_dwave_solution', repair)
    result = cb.lp_round_repair(graph, 0, 2, 1)
    assert seen == [[1, 0, 1]]
    assert result['rounded_edges'] == [(0, 1), (1, 2)]
    assert result['interdicted_edges'] == [(0, 1)]


def test_fractional_relaxation_has_a_real_integrality_and_rounding_gap():
    # Two capacity-10 entrance arcs feed three capacity-4 exit arcs through
    # a complete high-capacity layer. With B=1 the best cut removes one exit
    # (flow 8). Mixing B=0 (flow 12) and B=2 (flow 0) gives LP value 6.
    graph = nx.DiGraph()
    graph.add_weighted_edges_from(
        [(0, u, 10) for u in (1, 2)]
        + [(u, v, 100) for u in (1, 2) for v in (3, 4, 5)]
        + [(v, 6, 4) for v in (3, 4, 5)])
    result = cb.lp_round_repair(graph, 0, 6, 1)
    optimum, _ = rb.brute_force_nip_optimum(graph, 0, 6, 1)
    assert optimum == 8
    assert result['lower_bound'] == pytest.approx(6)
    assert result['fractional_x'][:2] == pytest.approx([0.5, 0.5])
    assert result['rounded_edges'] == [(0, 1), (0, 2)]
    assert len(result['interdicted_edges']) == 1
    assert result['flow'] == 10
    assert result['flow'] > optimum > result['lower_bound']
    assert cb.relative_gap(result['flow'], result['lower_bound']) == 0.4


def test_dual_certificate_does_not_trust_inexact_stationarity():
    graph, source, sink = ni.read_flow_file(ROOT / 'testcases/tiny_a.flow')
    _, cost, matrix, rhs, bounds = cb._lp_model(graph, source, sink, 1)
    result = cb.linprog(cost, A_ub=matrix, b_ub=rhs, bounds=bounds, method='highs')
    perturbed = result.ineqlin.marginals + np.linspace(-0.2, 0.1, len(rhs))
    bound = cb.box_dual_bound(cost, matrix, rhs, bounds, perturbed)
    assert 0 <= bound <= 5
    assert bound < 5


def test_solver_failure_cannot_be_reported_as_a_bound(monkeypatch):
    graph, source, sink = ni.read_flow_file(ROOT / 'testcases/tiny_a.flow')
    monkeypatch.setattr(cb, 'linprog', lambda *a, **k: SimpleNamespace(
        success=False, message='time limit'))
    with pytest.raises(RuntimeError, match='time limit'):
        cb.lp_round_repair(graph, source, sink, 1)


@pytest.mark.parametrize('budget', [-1, 0.5, True, 5])
def test_invalid_budget_refused_before_solver(budget, monkeypatch):
    graph, source, sink = ni.read_flow_file(ROOT / 'testcases/tiny_a.flow')
    monkeypatch.setattr(cb, 'linprog', lambda *a, **k: pytest.fail('solver called'))
    with pytest.raises(ValueError, match='budget'):
        cb.lp_round_repair(graph, source, sink, budget)


def test_lp_cli_records_bounds_gaps_and_plot_series(tmp_path):
    out = tmp_path / 'lp.csv'
    assert rb.main(['--exact', 'brute', '--solvers', 'sa', '--baselines', 'lp',
                    '--case', str(ROOT / 'testcases/tiny_a.flow') + ':1:6',
                    '--out', str(out)]) == 0
    frame = pandas.read_csv(out, comment='#')
    row = frame.iloc[0]
    assert row.LP_lower_bound == pytest.approx(5)
    assert row.LP_Round_Repair >= 5
    assert row.Lower_bound == row.LP_lower_bound
    for name in ('SA_NIP', 'SA_NIP_Greedy', 'LP_Round_Repair'):
        if not pandas.isna(row[name]):
            assert row[name + '_gap'] == pytest.approx((row[name] - 5) / row[name])
    assert pandas.isna(row['QA_NIP(advantage1)_gap'])
    assert pandas.isna(row['Lagrangian_lower_bound'])
    assert pandas.isna(row['Lagrangian_time_limited'])
    assert 'exact-rational dual bound' in out.read_text()
    assert plot.available_baselines(frame) == ['LP-Round-Repair']
    assert plot.main(['--csv', str(out), '--outdir', str(tmp_path)]) == 0
    assert (tmp_path / 'lp_flow_reduction.pdf').stat().st_size > 0


def test_all_solver_and_baseline_bars_do_not_overlap_adjacent_instances(tmp_path, monkeypatch):
    bars = []
    save = plot.plt.savefig
    def capture(path):
        bars.extend(plot.plt.gca().patches)
        save(path)
    monkeypatch.setattr(plot.plt, 'savefig', capture)
    series = {name: [0.4, 0.7] for name in plot.SERIES_COLORS}
    output = tmp_path / 'all_series.pdf'
    plot.draw(series, ['first instance', 'second instance'], 'Flow reduction',
              (0, 1.1), output)
    assert len(bars) == 2 * len(plot.SERIES_COLORS)
    # Matplotlib emits one rectangle per instance for each series. Compare
    # the actual rendered extents, independently of the position helper.
    first_group, second_group = bars[::2], bars[1::2]
    assert max(bar.get_x() + bar.get_width() for bar in first_group) < min(
        bar.get_x() for bar in second_group)
    assert output.stat().st_size > 0


def test_lp_is_available_when_linear_qubo_penalty_has_no_strict_window():
    row = rb.run_case(str(ROOT / 'testcases/tiny_a.flow'), 3, 'auto',
                      'brute', ['sa'], baselines=['lp'])
    assert row['lambda'] == ''
    assert row['LP_Round_Repair'] == 0
    assert row['Lower_bound'] == 0
    assert row['LP_Round_Repair_gap'] == 0
    assert row['SA_NIP_gap'] == ''


def test_zero_flow_gap_and_inconsistent_bound():
    assert cb.relative_gap(0, 0) == 0
    assert cb.relative_gap(10, 7) == 0.3
    with pytest.raises(ValueError, match='exceeds'):
        cb.relative_gap(1, 2)


def test_lagrangian_preserves_each_valid_bound_and_feasible_incumbent():
    require_gurobi()
    graph, source, sink = ni.read_flow_file(ROOT / 'testcases/tiny_a.flow')
    result = ni.solve_nip_gurobi_relaxation(graph, source, sink, 1, 0, 15)
    assert result['lower_bound'] == pytest.approx(5)
    assert result['feasible_flow'] == 5
    assert rb.max_flow(graph, source, sink, result['interdicted_edges']) == 5
    assert result['iterations']
    for item in result['iterations']:
        exact_lagrangian = min(rb.brute_force_nip_optimum(graph, source, sink, k)[0]
                               + item['lambda'] * (k - 1) for k in range(5))
        assert item['lower_bound'] <= 5 + 1e-8
        assert item['lower_bound'] == pytest.approx(exact_lagrangian)


def test_over_budget_lagrangian_solution_is_not_a_feasible_result():
    require_gurobi()
    graph, source, sink = ni.read_flow_file(ROOT / 'testcases/tiny_a.flow')
    result = ni.solve_nip_gurobi_relaxation(graph, source, sink, 0, 0, 0,
                                           max_iterations=1)
    assert result['iterations'][0]['num_interdicted'] > 0
    assert result['feasible_flow'] is None
    assert result['interdicted_edges'] == []
    assert result['lower_bound'] == 0


def test_lagrangian_csv_serializes_iteration_bounds():
    require_gurobi()
    row = rb.run_case(str(ROOT / 'testcases/tiny_a.flow'), 1, 6, 'brute', [],
                      baselines=['lp', 'lagrangian'])
    assert row['Lagrangian_Feasible'] == 5
    assert row['Lagrangian_lower_bound'] == pytest.approx(5)
    assert row['Lower_bound'] == pytest.approx(5)
    assert row['Lagrangian_Feasible_gap'] == pytest.approx(0)
    assert json.loads(row['Lagrangian_iterations'])
    assert row['Lagrangian_time_limited'] is False
    assert row['Bound_conflicts'] == ''


def test_negative_lagrangian_multiplier_is_rejected():
    with pytest.raises(ValueError, match='nonnegative'):
        ni.solve_nip_gurobi_relaxation(nx.DiGraph(), 0, 1, 0, -1, 2)


def _record_lagrangian_solves(monkeypatch, zero_limit=None):
    """Real Gurobi models that log Threads and TimeLimit as optimize() sees
    them. zero_limit names a limit (TimeLimit, WorkLimit) then set to 0, so
    every solve stops at once with that limit's status."""
    observed = []

    class Recording(gurobipy.Model):
        def optimize(self, *args, **kwargs):
            observed.append((self.Params.Threads, self.Params.TimeLimit))
            if zero_limit:
                self.setParam(zero_limit, 0)
            return super().optimize(*args, **kwargs)

    monkeypatch.setattr(ni, 'Model', Recording)
    return observed


def test_lagrangian_solve_cut_off_by_the_time_limit_ends_the_search_cleanly(
        monkeypatch):
    require_gurobi()
    observed = _record_lagrangian_solves(monkeypatch, zero_limit='TimeLimit')
    graph, source, sink = ni.read_flow_file(ROOT / 'testcases/tiny_a.flow')
    result = ni.solve_nip_gurobi_relaxation(graph, source, sink, 1, 0, 15,
                                           time_limit=30)
    # Gurobi stops before its root bound (ObjBound = -inf) and with no
    # incumbent. That is recorded and the search stops; nothing raises.
    assert len(observed) == 1 and 0 < observed[0][1] <= 30
    assert result['time_limited']
    assert result['iterations'] == [{
        'lambda': 7.5, 'status': 'TIME_LIMIT', 'lower_bound': None,
        'objective': None, 'num_interdicted': None, 'surviving_flow': None}]
    assert result['lower_bound'] == 0
    assert result['feasible_flow'] is None
    assert result['interdicted_edges'] == []
    json.dumps(result['iterations'], allow_nan=False)


def test_lagrangian_stop_for_any_other_reason_is_not_reported_as_a_bound(
        monkeypatch):
    require_gurobi()
    _record_lagrangian_solves(monkeypatch, zero_limit='WorkLimit')
    graph, source, sink = ni.read_flow_file(ROOT / 'testcases/tiny_a.flow')
    with pytest.raises(RuntimeError, match='optimality'):
        ni.solve_nip_gurobi_relaxation(graph, source, sink, 1, 0, 15,
                                       time_limit=30)


def test_lagrangian_solves_share_one_time_budget(monkeypatch):
    require_gurobi()
    observed = _record_lagrangian_solves(monkeypatch)
    ticks = iter(range(100))  # each clock read advances one second
    clock = SimpleNamespace(perf_counter=lambda: float(next(ticks)))
    monkeypatch.setattr(ni, 'time', clock)
    graph, source, sink = ni.read_flow_file(ROOT / 'testcases/tiny_a.flow')
    result = ni.solve_nip_gurobi_relaxation(graph, source, sink, 1, 0, 15,
                                           time_limit=4.5)
    # Deadline 0 + 4.5. Each iteration reads the clock before building its
    # model (1 s, then 3 s) and again just before solving (2 s, then 4 s),
    # so the solves get 2.5 s and 0.5 s. At 5 s nothing is left.
    assert [limit for _, limit in observed] == [2.5, 0.5]
    assert result['time_limited']
    assert [item['status'] for item in result['iterations']] == ['OPTIMAL'] * 2
    assert 0 <= result['lower_bound'] <= 5 + 1e-8


def _slow_model_construction(monkeypatch, seconds):
    """A clock that stands still except while a model is built, which takes
    `seconds`. Returns the clock's one-element list."""
    now = [0.0]
    monkeypatch.setattr(ni, 'time', SimpleNamespace(perf_counter=lambda: now[0]))
    build = ni._gurobi_model

    def slow_build():
        now[0] += seconds
        return build()

    monkeypatch.setattr(ni, '_gurobi_model', slow_build)
    return now


def test_model_construction_is_charged_to_the_case_deadline(monkeypatch):
    require_gurobi()
    observed = _record_lagrangian_solves(monkeypatch)
    _slow_model_construction(monkeypatch, 0.75)
    graph, source, sink = ni.read_flow_file(ROOT / 'testcases/tiny_a.flow')
    result = ni.solve_nip_gurobi_relaxation(graph, source, sink, 1, 0, 15,
                                           time_limit=1.0)
    # The first build uses 0.75 s of the 1 s budget, so its solve gets the
    # 0.25 s left. The second build ends past the deadline: no solve.
    assert [limit for _, limit in observed] == [pytest.approx(0.25)]
    assert result['time_limited']
    assert [item['status'] for item in result['iterations']] == ['OPTIMAL']
    assert result['lower_bound'] == result['iterations'][0]['lower_bound']


def test_no_solve_starts_once_model_construction_spends_the_budget(
        monkeypatch):
    require_gurobi()
    observed = _record_lagrangian_solves(monkeypatch)
    _slow_model_construction(monkeypatch, 1.25)
    graph, source, sink = ni.read_flow_file(ROOT / 'testcases/tiny_a.flow')
    result = ni.solve_nip_gurobi_relaxation(graph, source, sink, 1, 0, 15,
                                           time_limit=1.0)
    assert observed == []
    assert result == {'lower_bound': 0.0, 'feasible_flow': None,
                      'interdicted_edges': [], 'iterations': [],
                      'time_limited': True}


def test_lagrangian_uses_the_requested_threads_and_no_default_limit(
        monkeypatch):
    require_gurobi()
    observed = _record_lagrangian_solves(monkeypatch)
    graph, source, sink = ni.read_flow_file(ROOT / 'testcases/tiny_a.flow')
    result = ni.solve_nip_gurobi_relaxation(graph, source, sink, 1, 0, 15,
                                           max_iterations=2, threads=2)
    assert observed == [(2, float('inf'))] * 2
    assert not result['time_limited']


@pytest.mark.parametrize('limit', [0, -1, float('nan'), float('inf')])
def test_lagrangian_time_limit_must_be_positive_and_finite(limit):
    with pytest.raises(ValueError, match='time_limit'):
        ni.solve_nip_gurobi_relaxation(nx.DiGraph(), 0, 1, 0, 0, 2,
                                       time_limit=limit)


@pytest.mark.parametrize('spec', ['0', '-2', 'inf', 'nan', 'soon'])
def test_cli_refuses_a_time_limit_that_is_not_a_positive_number(spec):
    with pytest.raises(argparse.ArgumentTypeError, match='positive'):
        rb.parse_time_limit(spec)


def test_benchmark_passes_its_threads_and_time_limit_to_the_lagrangian(
        monkeypatch, tmp_path):
    calls = []

    def search(*args, **kwargs):
        calls.append(kwargs)
        return {'lower_bound': 5.0, 'feasible_flow': 5.0,
                'interdicted_edges': [(0, 1)], 'iterations': [],
                'time_limited': True}

    monkeypatch.setattr(ni, 'solve_nip_gurobi_relaxation', search)
    out = tmp_path / 'lagrangian.csv'
    assert rb.main(['--exact', 'brute', '--solvers', 'none',
                    '--baselines', 'lagrangian', '--gurobi-threads', '3',
                    '--lagrangian-time-limit', '7.5',
                    '--case', str(ROOT / 'testcases/tiny_a.flow') + ':1:6',
                    '--out', str(out)]) == 0
    assert calls == [{'time_limit': 7.5, 'threads': 3}]
    assert ('3 threads, lambda interval [0,maxflow], 7.5 s limit per case'
            in out.read_text())
    assert '# Lagrangian_time_limited:' in out.read_text()
    assert pandas.read_csv(out, comment='#').Lagrangian_time_limited.tolist() \
        == [True]


def _lagrangian_with(lower_bound, flow, time_limited=False):
    """Stand-in Lagrangian search with a chosen bound, incumbent and stop."""
    return lambda *args, **kwargs: {
        'lower_bound': lower_bound, 'feasible_flow': flow,
        'interdicted_edges': [], 'iterations': [{'status': 'OPTIMAL'}],
        'time_limited': time_limited}


@pytest.mark.parametrize('time_limited', [True, False])
def test_case_level_lagrangian_timeout_is_recorded_in_the_row(
        monkeypatch, time_limited):
    # Every recorded solve is OPTIMAL; only the case flag tells the two apart.
    monkeypatch.setattr(ni, 'solve_nip_gurobi_relaxation',
                        _lagrangian_with(5.0, 5.0, time_limited))
    row = rb.run_case(str(ROOT / 'testcases/tiny_a.flow'), 1, 'auto',
                      'brute', [], baselines=['lagrangian'])
    assert row['Lagrangian_time_limited'] is time_limited


def test_case_level_timeout_is_blank_without_the_lagrangian_pass():
    row = rb.run_case(str(ROOT / 'testcases/tiny_a.flow'), 1, 'auto',
                      'brute', [], baselines=['greedy', 'lp'])
    assert row['Lagrangian_time_limited'] == ''


def _lp_with_bound(lower_bound, flow):
    """Stand-in LP baseline reporting a chosen bound and feasible flow."""
    return lambda *args: {'lower_bound': lower_bound,
                          'lp_objective': lower_bound, 'flow': flow,
                          'lp_time_sec': 0.0, 'repair_time_sec': 0.0}


def test_bound_exceeds_ignores_rounding_but_not_real_conflicts():
    assert not cb.bound_exceeds(5, 4)
    assert not cb.bound_exceeds(5, 5 * (1 + 1e-12))
    assert cb.bound_exceeds(5, 5.001)


def test_bound_above_the_exact_optimum_supports_no_gap(monkeypatch):
    # tiny_a with B=1 has exact optimum 5. A candidate bound of 6 is wrong
    # even though the only feasible flow (the stand-in LP's 10) is above it:
    # its gap of (10-6)/10 = 0.4 would understate the true 0.5.
    monkeypatch.setattr(cb, 'lp_round_repair', _lp_with_bound(6.0, 10.0))
    with pytest.warns(RuntimeWarning, match='Bound_conflicts'):
        row = rb.run_case(str(ROOT / 'testcases/tiny_a.flow'), 1, 'auto',
                          'brute', [], baselines=['lp'])
    assert row['Opt_NIP'] == 5
    assert row['LP_lower_bound'] == 6.0
    assert row['Bound_conflicts'] == 'LP_lower_bound>Opt_NIP'
    assert row['Lower_bound'] == ''
    assert row['LP_Round_Repair_gap'] == ''


def test_result_below_the_bound_is_flagged_instead_of_raising(monkeypatch):
    # Greedy's flow of 5 also contradicts the bound of 6. Every gap that
    # would rest on that bound stays empty, the stand-in LP's included.
    monkeypatch.setattr(cb, 'lp_round_repair', _lp_with_bound(6.0, 7.0))
    with pytest.warns(RuntimeWarning, match='Bound_conflicts'):
        row = rb.run_case(str(ROOT / 'testcases/tiny_a.flow'), 1, 'auto',
                          'brute', [], baselines=['greedy', 'lp'])
    assert row['Greedy'] == 5
    assert row['Bound_conflicts'] == ('LP_lower_bound>Opt_NIP;'
                                      'LP_lower_bound>Greedy')
    assert row['Lower_bound'] == ''
    assert row['Greedy_gap'] == ''
    assert row['LP_Round_Repair_gap'] == ''


def test_bound_above_the_uncut_flow_is_a_conflict(monkeypatch):
    monkeypatch.setattr(cb, 'lp_round_repair', _lp_with_bound(1000.0, 2000.0))
    with pytest.warns(RuntimeWarning, match='Bound_conflicts'):
        row = rb.run_case(str(ROOT / 'testcases/tiny_a.flow'), 1, 'auto',
                          'brute', [], baselines=['lp'])
    assert row['Bound_conflicts'] == ('LP_lower_bound>Opt_NIP;'
                                      'LP_lower_bound>maxflow')


@pytest.mark.parametrize('lp_bound, lagrangian_bound, expected_conflicts', [
    (6.0, 4.0, 'LP_lower_bound>Opt_NIP;LP_lower_bound>Greedy;'
               'LP_lower_bound>Lagrangian_Feasible'),
    (4.0, 6.0, 'Lagrangian_lower_bound>Opt_NIP;Lagrangian_lower_bound>Greedy;'
               'Lagrangian_lower_bound>Lagrangian_Feasible'),
])
def test_a_weaker_bound_that_passes_the_checks_still_supports_the_gaps(
        monkeypatch, lp_bound, lagrangian_bound, expected_conflicts):
    monkeypatch.setattr(cb, 'lp_round_repair', _lp_with_bound(lp_bound, 10.0))
    monkeypatch.setattr(ni, 'solve_nip_gurobi_relaxation',
                        _lagrangian_with(lagrangian_bound, 5.0))
    with pytest.warns(RuntimeWarning, match='Bound_conflicts'):
        row = rb.run_case(str(ROOT / 'testcases/tiny_a.flow'), 1, 'auto',
                          'brute', [], baselines=['greedy', 'lp', 'lagrangian'])
    # Raw candidates are kept; only the one that passes sets the gaps.
    assert (row['LP_lower_bound'], row['Lagrangian_lower_bound']) == (
        lp_bound, lagrangian_bound)
    assert row['Bound_conflicts'] == expected_conflicts
    assert row['Lower_bound'] == 4.0
    assert row['Greedy_gap'] == pytest.approx(0.2)
    assert row['LP_Round_Repair_gap'] == pytest.approx(0.6)
    assert row['Lagrangian_Feasible_gap'] == pytest.approx(0.2)


def test_consistent_bounds_raise_no_conflict(monkeypatch):
    monkeypatch.setattr(cb, 'lp_round_repair', _lp_with_bound(4.0, 10.0))
    monkeypatch.setattr(ni, 'solve_nip_gurobi_relaxation',
                        _lagrangian_with(5.0, 5.0))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        row = rb.run_case(str(ROOT / 'testcases/tiny_a.flow'), 1, 'auto',
                          'brute', [], baselines=['greedy', 'lp', 'lagrangian'])
    assert row['Bound_conflicts'] == ''
    assert row['Lower_bound'] == 5.0
    assert row['Greedy_gap'] == 0
    assert row['LP_Round_Repair_gap'] == pytest.approx(0.5)


def test_bound_conflict_in_one_case_does_not_end_a_multi_case_run(
        monkeypatch, tmp_path):
    monkeypatch.setattr(cb, 'lp_round_repair', _lp_with_bound(1000.0, 2000.0))
    out = tmp_path / 'conflicts.csv'
    cases = [str(ROOT / f'testcases/{name}.flow') + ':1:auto'
             for name in ('tiny_a', 'tiny_b')]
    with pytest.warns(RuntimeWarning, match='Bound_conflicts'):
        assert rb.main(['--exact', 'brute', '--solvers', 'none',
                        '--baselines', 'greedy,lp', '--case', cases[0],
                        '--case', cases[1], '--out', str(out)]) == 0
    frame = pandas.read_csv(out, comment='#')
    assert len(frame) == 2
    assert frame.Bound_conflicts.str.startswith('LP_lower_bound>Opt_NIP;').all()
    assert frame.Lower_bound.isna().all()
    assert frame.Greedy_gap.isna().all()
    assert frame.LP_Round_Repair_gap.isna().all()
    assert (frame.LP_lower_bound == 1000.0).all()
    assert '# Bound_conflicts:' in out.read_text()


def test_unconverged_benders_plotted_distinctly_from_converged(tmp_path, monkeypatch):
    mixed_csv = tmp_path / 'benders_mixed.csv'
    pandas.DataFrame([
        {'V': 4, 'E': 4, 'B': 1, 'Opt_NIP': 5, 'Opt_QUBO': -1, 'maxflow': 10,
         'Benders': 5, 'Benders_status': 'optimal'},
        {'V': 5, 'E': 6, 'B': 1, 'Opt_NIP': 4, 'Opt_QUBO': -1, 'maxflow': 10,
         'Benders': 7, 'Benders_status': 'time_limit'},
        {'V': 6, 'E': 8, 'B': 2, 'Opt_NIP': 2, 'Opt_QUBO': -1, 'maxflow': 10,
         'Benders': 6, 'Benders_status': 'iteration_limit'},
    ]).to_csv(mixed_csv, index=False)

    frame = plot.load_results(mixed_csv)
    baselines = plot.available_baselines(frame)
    assert baselines == ['Benders', 'Benders (unconverged)']
    _, flow_reduction, _ = plot.compute_series(frame, [], baselines)
    assert flow_reduction['Benders'][0] == pytest.approx(1.0)
    assert pandas.isna(flow_reduction['Benders'][1])
    assert pandas.isna(flow_reduction['Benders'][2])
    assert pandas.isna(flow_reduction['Benders (unconverged)'][0])
    assert flow_reduction['Benders (unconverged)'][1] == pytest.approx(0.5)
    assert flow_reduction['Benders (unconverged)'][2] == pytest.approx(0.5)

    captured = {}
    save = plot.plt.savefig
    def capture(path):
        ax = plot.plt.gca()
        captured['labels'] = [t.get_text() for t in ax.get_legend().get_texts()]
        captured['hatches'] = [p.get_hatch() for p in ax.patches]
        save(path)
    monkeypatch.setattr(plot.plt, 'savefig', capture)
    assert plot.main(['--csv', str(mixed_csv), '--outdir', str(tmp_path)]) == 0
    assert captured['labels'] == ['Benders', 'Benders (unconverged)']
    assert captured['hatches'] == [None, '///', '///']

    # All-converged CSV omits the unconverged series; legacy CSV without
    # Benders_status still plots under 'Benders'.
    converged_only = frame.iloc[[0]].copy()
    assert plot.available_baselines(converged_only) == ['Benders']
    legacy = frame.drop(columns=['Benders_status'])
    assert plot.available_baselines(legacy) == ['Benders']
