"""Max-flow interdiction by a binary master and max-flow cuts (issue #15).

For any feasible flow f of value v in the original network, the surviving
flow F(x) satisfies F(x) >= v - sum_e f_e*x_e. Indeed, every s-t cut's
surviving capacity is at least its surviving forward flow, which is at
least v minus the flow removed over all arcs. Taking the minimum cut
proves the inequality. An optimal residual flow has f_e=0 on the current
interdictions, so its inequality is tight there. Complete master solves
and these cuts therefore converge on the finite binary interdiction set.

This is a max-flow cutting-plane/Benders implementation, not a reproduction
of Israeli and Wood's (2002) shortest-path algorithm or its supervalid cuts.
Capacities are nonnegative integers, as in the repository's .flow format,
so NetworkX flow/cut coefficients use integer arithmetic. Master bounds and
optimality are subject to Gurobi's numerical tolerances.
"""
import math
import numbers
import time

import gurobipy as gp
import networkx as nx

import classical_baselines as cb
import network_interdiction as ni


def flow_cut(graph, source, sink, interdicted_edges=()):
    """Return an integer flow value and arc coefficients, zero on removed arcs.

    The caller validates the integer-capacity network. This helper solves
    the actual max-flow subproblem; it does not invoke an interdiction MILP.
    """
    residual = graph.copy()
    residual.remove_edges_from(interdicted_edges)
    value, flow = nx.maximum_flow(residual, source, sink, capacity='weight')
    coefficients = {edge: flow.get(edge[0], {}).get(edge[1], 0)
                    for edge in sorted(graph.edges())}
    return value, coefficients


def _bound_tolerances(upper):
    """Return (contradiction_tol, stop_tol) matched to Gurobi's 1e-6 defaults.

    Capacities are nonnegative integers, so any suboptimal incumbent exceeds
    the integer optimum by at least 1. Matching Gurobi's default 1e-6
    FeasibilityTol/OptimalityTol with mild magnitude scaling avoids false
    stalling or contradiction on larger capacities, while capping stop_tol
    at 0.1 ensures an integer gap of >= 1 is never falsely closed as optimal.
    """
    contradiction_tol = max(1e-6, 1e-9 * max(1.0, float(upper)))
    stop_tol = min(0.1, contradiction_tol)
    return contradiction_tol, stop_tol


def _safe_obj_bound(model):
    """Return a finite, non-sentinel Gurobi ObjBound, or None if unavailable."""
    try:
        bound = float(model.ObjBound)
    except (AttributeError, gp.GurobiError):
        return None
    if not math.isfinite(bound) or abs(bound) >= gp.GRB.INFINITY:
        return None
    return bound


def solve(graph, source, sink, budget, *, time_limit=60.0,
          max_iterations=1000, threads=ni.DEFAULT_GUROBI_THREADS,
          record_cuts=False):
    """Return a feasible cut, lower bound, history and honest stopping status.

    One wall-clock allowance covers construction, every master solve and
    max-flow subproblem. NetworkX calls are cooperative: a call in progress
    can overrun the deadline, after which no further master is dispatched.
    An empty interdiction supplies a feasible incumbent even if the master
    stops without a solution. `optimal` requires closing the bound gap within
    `min(0.1, max(1e-6, 1e-9 * max(1, upper)))`; otherwise status is
    `time_limit`, `iteration_limit` or `interrupted`. `threads` sets Gurobi's
    `Threads` parameter on the master model. `record_cuts` retains full
    generated coefficients for small audits only.
    """
    cb._validate(graph, source, sink, budget)
    if (not math.isfinite(time_limit) or time_limit <= 0
            or isinstance(time_limit, bool)):
        raise ValueError('time_limit must be positive and finite')
    if (not isinstance(max_iterations, numbers.Integral)
            or isinstance(max_iterations, bool) or max_iterations < 1):
        raise ValueError('max_iterations must be a positive integer')
    if (not isinstance(threads, numbers.Integral)
            or isinstance(threads, bool) or threads < 1):
        raise ValueError('threads must be a positive integer')
    capacities = [data['weight'] for _, _, data in graph.edges(data=True)]
    if any(not isinstance(c, numbers.Integral) or isinstance(c, bool)
           for c in capacities):
        raise ValueError('Benders requires integer capacities (.flow format)')
    if sum(map(int, capacities)) > 2**53:
        raise ValueError('total capacity exceeds the exact integer export range')

    start = time.perf_counter()
    deadline = start + time_limit
    upper, initial = flow_cut(graph, source, sink)
    best_cut = []
    lower = 0.0
    history, cut_records = [], []
    cut_count = 0
    master_calls = 0
    master_time = 0.0
    subproblem_time = time.perf_counter() - start
    status = 'iteration_limit'

    def result():
        return {'flow': upper, 'interdicted_edges': best_cut,
                'lower_bound': lower, 'status': status,
                'iterations': master_calls, 'cut_count': cut_count,
                'runtime_sec': time.perf_counter() - start,
                'master_time_sec': master_time,
                'subproblem_time_sec': subproblem_time,
                'history': history, 'cuts': cut_records}

    if budget == 0 or upper == 0:
        lower, status = float(upper), 'optimal'
        return result()
    if time.perf_counter() >= deadline:
        status = 'time_limit'
        return result()

    edges = sorted(graph.edges())
    with ni._gurobi_model() as model:
        # Each master honors the caller's thread count and zero requested MIP gap.
        model.Params.Threads = int(threads)
        model.Params.MIPGap = 0
        model.Params.MIPGapAbs = 0
        x = model.addVars(edges, vtype=gp.GRB.BINARY, name='x')
        eta = model.addVar(lb=0, name='surviving_flow')
        model.addConstr(gp.quicksum(x[e] for e in edges) <= budget)
        model.setObjective(eta, gp.GRB.MINIMIZE)

        def add_cut(value, coefficients):
            nonlocal cut_count
            model.addConstr(eta >= value - gp.quicksum(
                int(coefficients[e]) * x[e] for e in edges if coefficients[e]))
            cut_count += 1
            if record_cuts:
                cut_records.append({'value': value,
                                    'coefficients': dict(coefficients)})

        add_cut(upper, initial)
        for iteration in range(1, max_iterations + 1):
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                status = 'time_limit'
                break
            model.Params.TimeLimit = remaining
            before = time.perf_counter()
            master_calls += 1
            model.optimize()
            master_time += time.perf_counter() - before
            if model.Status not in (gp.GRB.OPTIMAL, gp.GRB.TIME_LIMIT,
                                    gp.GRB.INTERRUPTED):
                raise RuntimeError(f'Benders master failed: status {model.Status}')
            bound = _safe_obj_bound(model)
            if bound is not None:
                lower = max(lower, bound)
            contradiction_tol, stop_tol = _bound_tolerances(upper)
            # Check bound contradiction and gap closure before any early exit so
            # neither an inconsistent bound nor an already-closed gap is masked.
            if lower > upper + contradiction_tol:
                raise RuntimeError('Benders lower bound exceeds feasible flow')
            if upper - lower <= stop_tol:
                history.append({'iteration': iteration, 'lower_bound': lower,
                                'flow': upper, 'best_flow': upper,
                                'time_sec': time.perf_counter() - start,
                                'master_status': model.Status})
                status = 'optimal'
                break
            if model.Status == gp.GRB.INTERRUPTED:
                status = 'interrupted'
                break
            if model.Status == gp.GRB.TIME_LIMIT or not model.SolCount:
                status = 'time_limit'
                break
            if time.perf_counter() >= deadline:
                status = 'time_limit'
                break
            current = [e for e in edges if x[e].X > 0.5]
            if len(current) > budget:
                raise RuntimeError('Benders master returned an over-budget cut')
            before = time.perf_counter()
            value, coefficients = flow_cut(graph, source, sink, current)
            subproblem_time += time.perf_counter() - before
            if value < upper:
                upper, best_cut = value, current
            contradiction_tol, stop_tol = _bound_tolerances(upper)
            # Do not conceal a material contradiction between bound and flow.
            if lower > upper + contradiction_tol:
                raise RuntimeError('Benders lower bound exceeds feasible flow')
            history.append({'iteration': iteration, 'lower_bound': lower,
                            'flow': value, 'best_flow': upper,
                            'time_sec': time.perf_counter() - start,
                            'master_status': model.Status})
            if upper - lower <= stop_tol:
                status = 'optimal'
                break
            if time.perf_counter() >= deadline:
                status = 'time_limit'
                break
            add_cut(value, coefficients)
    return result()
