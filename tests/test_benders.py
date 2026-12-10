"""Independent max-flow and interdiction oracles for the Benders baseline."""
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import gurobipy as gp
import networkx as nx
import pytest
import pandas as pd

import benders
import classical_baselines as cb
import network_interdiction as ni
import run_benchmark as rb
from test_gurobi_trajectory import require_gurobi

ROOT = Path(__file__).resolve().parents[1]


def tiny(name='tiny_a'):
    return ni.read_flow_file(ROOT / 'testcases' / f'{name}.flow')


def gap_graph():
    graph = nx.DiGraph()
    graph.add_weighted_edges_from(
        [(0, u, 10) for u in (1, 2)]
        + [(u, v, 100) for u in (1, 2) for v in (3, 4, 5)]
        + [(v, 6, 4) for v in (3, 4, 5)])
    return graph, 0, 6


@pytest.mark.parametrize('name', ['tiny_a', 'tiny_b', 'tiny_c', 'tiny_d'])
@pytest.mark.parametrize('budget', [0, 1, 2])
def test_benders_matches_independent_interdiction_enumeration(name, budget):
    require_gurobi()
    graph, source, sink = tiny(name)
    result = benders.solve(graph, source, sink, budget)
    optimum, _ = rb.brute_force_nip_optimum(graph, source, sink, budget)
    assert result['status'] == 'optimal'
    assert result['flow'] == optimum
    assert result['lower_bound'] == pytest.approx(optimum)
    assert len(set(result['interdicted_edges'])) <= budget
    assert result['flow'] == rb.max_flow(graph, source, sink, result['interdicted_edges'])
    bounds = [item['lower_bound'] for item in result['history']]
    incumbents = [item['best_flow'] for item in result['history']]
    assert bounds == sorted(bounds)
    assert incumbents == sorted(incumbents, reverse=True)


def test_every_generated_cut_is_a_global_bound_and_the_oracle_cut_is_tight():
    require_gurobi()
    graph, source, sink = tiny()
    result = benders.solve(graph, source, sink, 1, record_cuts=True)
    assert result['cuts']
    # Four interdiction variables: all 16 assignments, including budgets
    # outside this solve, independently check global validity of every cut.
    assert len(graph.edges) == 4
    for count in range(5):
        for removed in itertools.combinations(graph.edges, count):
            actual = rb.max_flow(graph, source, sink, removed)
            for cut in result['cuts']:
                assert cut['value'] - sum(cut['coefficients'][e] for e in removed) <= actual
            value, coefficients = benders.flow_cut(graph, source, sink, removed)
            assert value == actual
            assert all(coefficients[e] == 0 for e in removed)
            assert value - sum(coefficients[e] for e in removed) == actual


def test_benders_closes_the_gap_left_by_the_continuous_lp():
    require_gurobi()
    graph, source, sink = gap_graph()
    result = benders.solve(graph, source, sink, 1)
    optimum, _ = rb.brute_force_nip_optimum(graph, source, sink, 1)
    assert optimum == result['flow'] == 8
    assert result['status'] == 'optimal'
    assert result['lower_bound'] == pytest.approx(8)
    assert result['iterations'] > 1


def test_cyclic_antiparallel_network_preserves_flow_cut_bounds():
    require_gurobi()
    graph = nx.DiGraph()
    graph.add_weighted_edges_from([(0, 1, 6), (1, 2, 9), (2, 3, 8), (3, 4, 7),
                                   (1, 0, 3), (2, 1, 4), (3, 2, 6), (4, 3, 2),
                                   (0, 2, 5), (1, 3, 6), (2, 4, 3)])
    result = benders.solve(graph, 0, 4, 1, record_cuts=True)
    assert result['flow'] == rb.brute_force_nip_optimum(graph, 0, 4, 1)[0]
    assert result['status'] == 'optimal'
    # Independently examine 67 cuts, including larger budgets than this solve.
    for count in range(3):
        for removed in itertools.combinations(graph.edges, count):
            actual = rb.max_flow(graph, 0, 4, removed)
            for cut in result['cuts']:
                assert cut['value'] - sum(cut['coefficients'][e] for e in removed) <= actual


def test_iteration_limit_preserves_feasible_result_and_a_valid_unclosed_bound():
    require_gurobi()
    graph, source, sink = gap_graph()
    result = benders.solve(graph, source, sink, 1, max_iterations=1)
    assert result['status'] == 'iteration_limit'
    assert result['iterations'] == 1
    assert result['lower_bound'] <= 8 <= result['flow']
    assert result['lower_bound'] < result['flow']
    assert rb.max_flow(graph, source, sink, result['interdicted_edges']) == result['flow']


def test_deadline_exhausted_by_initial_flow_dispatches_no_master(monkeypatch):
    graph, source, sink = tiny()
    ticks = iter([0, 2, 2, 2])
    monkeypatch.setattr(benders.time, 'perf_counter', lambda: next(ticks))
    monkeypatch.setattr(ni, '_gurobi_model', lambda: pytest.fail('master dispatched'))
    result = benders.solve(graph, source, sink, 1, time_limit=1)
    assert result['status'] == 'time_limit'
    assert result['flow'] == rb.max_flow(graph, source, sink)
    assert result['interdicted_edges'] == []
    assert result['lower_bound'] == 0
    assert result['iterations'] == 0


@pytest.mark.parametrize('kwargs', [dict(time_limit=0), dict(time_limit=float('inf')),
                                     dict(max_iterations=0), dict(max_iterations=True),
                                     dict(threads=0), dict(threads=-1),
                                     dict(threads=True), dict(threads=1.5)])
def test_invalid_resource_limits_fail_before_dispatch(kwargs, monkeypatch):
    monkeypatch.setattr(benders, 'flow_cut', lambda *a: pytest.fail('flow dispatched'))
    with pytest.raises(ValueError):
        benders.solve(*tiny(), 1, **kwargs)


def test_fractional_capacities_are_explicitly_unsupported():
    graph, source, sink = tiny()
    graph[0][1]['weight'] = 0.5
    with pytest.raises(ValueError, match='integer capacities'):
        benders.solve(graph, source, sink, 1)


def test_csv_cli_preserves_limits_bounds_and_backend_independent_reference(tmp_path):
    require_gurobi()
    graph, source, sink = gap_graph()
    path = tmp_path / 'gap.flow'
    path.write_text(f'{len(graph)}\n{source} {sink}\n' + ''.join(
        f'{u} {v} {data["weight"]}\n' for u, v, data in graph.edges(data=True)))
    out = tmp_path / 'limited.csv'
    assert rb.main(['--exact', 'brute', '--solvers', 'none',
                    '--baselines', 'lp,benders', '--benders-max-iterations', '1',
                    '--benders-time-limit', '12', '--case', f'{path}:1:auto',
                    '--out', str(out)]) == 0
    row = pd.read_csv(out, comment='#').iloc[0]
    assert row.Opt_NIP == 8
    assert row.Benders_status == 'iteration_limit'
    assert row.Benders_iterations == 1
    assert row.Benders_lower_bound <= 8 <= row.Benders
    assert row.LP_lower_bound == 6
    assert row.Lower_bound == max(row.LP_lower_bound, row.Benders_lower_bound)
    assert row.Benders_gap == pytest.approx((row.Benders - row.Lower_bound) / row.Benders)
    assert row.Benders_time_sec >= 0
    assert rb.max_flow(graph, source, sink, json.loads(row.Benders_interdicted_edges)) == row.Benders
    assert '12s cooperative wall limit, 1 master iterations' in out.read_text()


def test_unrun_benders_cells_remain_empty():
    row = rb.run_case(str(ROOT / 'testcases/tiny_a.flow'), 1, 6, 'brute', [])
    for column in ['Benders', 'Benders_lower_bound', 'Benders_status',
                   'Benders_iterations', 'Benders_history', 'Benders_time_sec',
                   'Benders_gap', 'Benders_interdicted_edges']:
        assert row[column] == ''


@pytest.mark.parametrize('option,value', [('--benders-time-limit', '0'),
                                         ('--benders-time-limit', 'inf'),
                                         ('--benders-max-iterations', '0')])
def test_invalid_cli_limit_fails_before_any_case_work(option, value, monkeypatch):
    monkeypatch.setattr(rb, 'run_case', lambda *a, **k: pytest.fail('case dispatched'))
    with pytest.raises(SystemExit) as error:
        rb.main(['--baselines', 'benders', option, value,
                 '--case', 'testcases/tiny_a.flow:1:auto', '--out', 'unused.csv'])
    assert error.value.code == 2


class _FakeMasterModel:
    """Minimal Gurobi-like master stub for deterministic stopping-path tests."""

    def __init__(self, steps):
        self._steps = iter(steps)
        self.Params = SimpleNamespace(Threads=8, MIPGap=None, MIPGapAbs=None,
                                      TimeLimit=None)
        self._x = {}
        self.Status = gp.GRB.OPTIMAL
        self.SolCount = 0
        self._obj_bound = 0.0
        self.optimize_calls = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def addVars(self, edges, vtype=None, name=''):
        self._x = {edge: SimpleNamespace(X=0.0) for edge in edges}
        return self._x

    def addVar(self, lb=0, name=''):
        return 0.0

    def addConstr(self, expr):
        return expr

    def setObjective(self, expr, sense):
        pass

    @property
    def ObjBound(self):
        if isinstance(self._obj_bound, Exception):
            raise self._obj_bound
        return self._obj_bound

    def optimize(self):
        self.optimize_calls += 1
        step = next(self._steps)
        self.Status = step['status']
        self.SolCount = step.get('sol_count', 1)
        self._obj_bound = step.get('obj_bound', 0.0)
        selected = set(step.get('cut', ()))
        for edge, var in self._x.items():
            var.X = 1.0 if edge in selected else 0.0
        if 'hook' in step:
            step['hook']()


def _install_fake_master(monkeypatch, steps):
    model = _FakeMasterModel(steps)
    monkeypatch.setattr(ni, '_gurobi_model', lambda: model)
    monkeypatch.setattr(benders.gp, 'quicksum', lambda terms: 0)
    return model


def test_threads_parameter_reaches_master_and_csv_provenance(monkeypatch, tmp_path):
    require_gurobi()
    seen_threads = []
    real_model_factory = ni._gurobi_model

    class _RecordingModel:
        def __init__(self):
            self._inner = real_model_factory()
        def __enter__(self):
            self._m = self._inner.__enter__()
            return self._m
        def __exit__(self, *args):
            seen_threads.append(self._m.Params.Threads)
            return self._inner.__exit__(*args)

    monkeypatch.setattr(ni, '_gurobi_model', lambda: _RecordingModel())
    graph, source, sink = tiny()
    res = benders.solve(graph, source, sink, 1, threads=3)
    assert res['status'] == 'optimal'
    assert seen_threads == [3]

    out = tmp_path / 'threads.csv'
    assert rb.main(['--exact', 'brute', '--solvers', 'none',
                    '--baselines', 'benders', '--gurobi-threads', '2',
                    '--case', str(ROOT / 'testcases/tiny_a.flow') + ':1:auto',
                    '--out', str(out)]) == 0
    assert seen_threads == [3, 2]
    assert 'Benders: binary Gurobi master, 2 threads,' in out.read_text()


def test_pre_solve_deadline_expiry_dispatches_no_master_optimize(monkeypatch):
    graph, source, sink = tiny()
    # start=0, subproblem_time=0.5, initial deadline check=0.5 (<1),
    # loop remaining check=1.5 (>=1 -> remaining <= 0), result()=1.5
    ticks = iter([0.0, 0.5, 0.5, 1.5, 1.5])
    monkeypatch.setattr(benders.time, 'perf_counter', lambda: next(ticks))
    model = _install_fake_master(monkeypatch, [])
    result = benders.solve(graph, source, sink, 1, time_limit=1.0, threads=2)
    assert model.Params.Threads == 2
    assert model.optimize_calls == 0
    assert result['status'] == 'time_limit'
    assert result['iterations'] == 0
    assert result['flow'] == rb.max_flow(graph, source, sink)


@pytest.mark.parametrize('sol_count', [0, 1])
def test_master_time_limit_exits_as_time_limit_even_with_incumbent(monkeypatch, sol_count):
    graph, source, sink = tiny()
    edge = sorted(graph.edges())[0]
    model = _install_fake_master(monkeypatch, [
        {'status': gp.GRB.TIME_LIMIT, 'sol_count': sol_count,
         'obj_bound': 2.0, 'cut': [edge]},
    ])
    orig_flow_cut = benders.flow_cut
    flow_calls = []
    def tracked_flow_cut(*args, **kwargs):
        flow_calls.append(args)
        return orig_flow_cut(*args, **kwargs)
    monkeypatch.setattr(benders, 'flow_cut', tracked_flow_cut)

    # max_iterations=1 ensures TIME_LIMIT does not fall through to iteration_limit
    # even though wall clock has not reached deadline.
    result = benders.solve(graph, source, sink, 1, time_limit=60.0, max_iterations=1)
    assert model.optimize_calls == 1
    assert len(flow_calls) == 1  # only the initial empty-cut flow
    assert result['status'] == 'time_limit'
    assert result['lower_bound'] == 2.0
    assert result['interdicted_edges'] == []


@pytest.mark.parametrize('bad_bound', [
    AttributeError('no ObjBound'),
    gp.GurobiError(10005, 'Unable to retrieve attribute ObjBound'),
    gp.GRB.INFINITY,
    -gp.GRB.INFINITY,
    float('nan'),
])
def test_master_interrupted_handles_missing_and_infinite_objbound(monkeypatch, bad_bound):
    graph, source, sink = tiny()
    _install_fake_master(monkeypatch, [
        {'status': gp.GRB.INTERRUPTED, 'sol_count': 0, 'obj_bound': bad_bound},
    ])
    result = benders.solve(graph, source, sink, 1, time_limit=60.0)
    assert result['status'] == 'interrupted'
    assert result['lower_bound'] == 0.0
    assert result['iterations'] == 1


@pytest.mark.parametrize('master_status', [gp.GRB.TIME_LIMIT, gp.GRB.INTERRUPTED])
def test_gap_closure_on_time_limit_or_interrupt_reports_optimal(monkeypatch, master_status):
    graph, source, sink = tiny()
    initial_flow = rb.max_flow(graph, source, sink)
    _install_fake_master(monkeypatch, [
        {'status': master_status, 'sol_count': 0, 'obj_bound': float(initial_flow)},
    ])
    result = benders.solve(graph, source, sink, 1, time_limit=60.0)
    assert result['status'] == 'optimal'
    assert result['lower_bound'] == float(initial_flow)
    assert result['flow'] == initial_flow
    assert len(result['history']) == 1
    assert result['history'][0]['master_status'] == master_status


@pytest.mark.parametrize('master_status', [gp.GRB.TIME_LIMIT, gp.GRB.INTERRUPTED, gp.GRB.OPTIMAL])
def test_bound_contradiction_raises_before_early_exit(monkeypatch, master_status):
    graph, source, sink = tiny()
    initial_flow = rb.max_flow(graph, source, sink)
    _install_fake_master(monkeypatch, [
        {'status': master_status, 'sol_count': 0, 'obj_bound': float(initial_flow) + 0.5},
    ])
    with pytest.raises(RuntimeError, match='lower bound exceeds feasible flow'):
        benders.solve(graph, source, sink, 1, time_limit=60.0)


def test_post_master_and_post_subproblem_deadline_checks(monkeypatch):
    graph, source, sink = tiny()
    edge = sorted(graph.edges())[0]

    # Case 1: deadline expires during master optimize (after status OPTIMAL) -> skip flow_cut.
    now = [0.0]
    monkeypatch.setattr(benders.time, 'perf_counter', lambda: now[0])
    def advance_past_deadline():
        now[0] = 2.0
    _install_fake_master(monkeypatch, [
        {'status': gp.GRB.OPTIMAL, 'sol_count': 1, 'obj_bound': 1.0,
         'cut': [edge], 'hook': advance_past_deadline},
    ])
    orig_flow_cut = benders.flow_cut
    flow_calls = []
    def tracked_flow_cut(*args, **kwargs):
        flow_calls.append(args)
        return orig_flow_cut(*args, **kwargs)
    monkeypatch.setattr(benders, 'flow_cut', tracked_flow_cut)
    res1 = benders.solve(graph, source, sink, 1, time_limit=1.0)
    assert res1['status'] == 'time_limit'
    assert len(flow_calls) == 1

    # Case 2: deadline expires during subproblem flow_cut -> record history, stop before cut/next master.
    now[0] = 0.0
    flow_calls.clear()
    model2 = _install_fake_master(monkeypatch, [
        {'status': gp.GRB.OPTIMAL, 'sol_count': 1, 'obj_bound': 1.0, 'cut': [edge]},
    ])
    def expiring_flow_cut(*args, **kwargs):
        flow_calls.append(args)
        if len(flow_calls) == 2:
            now[0] = 2.0
        return orig_flow_cut(*args, **kwargs)
    monkeypatch.setattr(benders, 'flow_cut', expiring_flow_cut)
    res2 = benders.solve(graph, source, sink, 1, time_limit=1.0, max_iterations=5)
    assert res2['status'] == 'time_limit'
    assert model2.optimize_calls == 1
    assert len(res2['history']) == 1
    assert res2['cut_count'] == 1  # initial cut only; post-subproblem cut skipped


def test_over_budget_master_and_unexpected_status_raise(monkeypatch):
    graph, source, sink = tiny()
    two_edges = sorted(graph.edges())[:2]
    _install_fake_master(monkeypatch, [
        {'status': gp.GRB.OPTIMAL, 'sol_count': 1, 'obj_bound': 0.0, 'cut': two_edges},
    ])
    with pytest.raises(RuntimeError, match='over-budget cut'):
        benders.solve(graph, source, sink, 1)

    _install_fake_master(monkeypatch, [
        {'status': gp.GRB.INFEASIBLE, 'sol_count': 0, 'obj_bound': 0.0},
    ])
    with pytest.raises(RuntimeError, match='Benders master failed'):
        benders.solve(graph, source, sink, 1)


def test_tolerance_contract_matches_gurobi_defaults_and_protects_large_integer_gaps(monkeypatch):
    graph, source, sink = tiny()
    initial_flow = rb.max_flow(graph, source, sink)
    # 5e-7 gap is within Gurobi's 1e-6 default tolerance (old 1e-7 would stall).
    _install_fake_master(monkeypatch, [
        {'status': gp.GRB.OPTIMAL, 'sol_count': 1, 'obj_bound': float(initial_flow) - 5e-7},
    ])
    res_close = benders.solve(graph, source, sink, 1, max_iterations=1)
    assert res_close['status'] == 'optimal'

    # On huge integer capacities (10**11), an actual integer gap of 1 must NOT
    # be falsely closed as optimal even though 1e-9 * 10**11 == 100 > 1.
    big = nx.DiGraph()
    big.add_weighted_edges_from([(0, 1, 10**11), (1, 2, 10**11)])
    _install_fake_master(monkeypatch, [
        {'status': gp.GRB.OPTIMAL, 'sol_count': 1,
         'obj_bound': float(10**11 - 1), 'cut': []},
    ])
    res_big = benders.solve(big, 0, 2, 1, max_iterations=1)
    assert res_big['status'] == 'iteration_limit'
    assert res_big['flow'] - res_big['lower_bound'] == pytest.approx(1.0)


def test_benders_contradicted_bound_flags_bound_conflicts(monkeypatch):
    monkeypatch.setattr(cb, 'lp_round_repair', lambda *a, **k: {
        'lower_bound': 4.0, 'lp_objective': 4.0, 'fractional_x': [],
        'rounded_edges': [], 'interdicted_edges': [], 'flow': 10.0,
        'lp_time_sec': 0.0, 'repair_time_sec': 0.0})
    monkeypatch.setattr(benders, 'solve', lambda *a, **k: {
        'flow': 5, 'interdicted_edges': [], 'lower_bound': 100.0,
        'status': 'optimal', 'iterations': 1, 'cut_count': 1,
        'runtime_sec': 0.0, 'master_time_sec': 0.0, 'subproblem_time_sec': 0.0,
        'history': [], 'cuts': []})
    with pytest.warns(RuntimeWarning, match='Bound_conflicts'):
        row = rb.run_case(str(ROOT / 'testcases/tiny_a.flow'), 1, 'auto',
                          'brute', [], baselines=['lp', 'benders'])
    assert 'Benders_lower_bound>Opt_NIP' in row['Bound_conflicts']
    assert 'Benders_lower_bound>Benders' in row['Bound_conflicts']
    assert row['Lower_bound'] == 4.0
    assert row['Benders_gap'] == pytest.approx(0.2)
