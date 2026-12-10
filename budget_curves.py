"""
Flow-versus-budget curves and why the LP relaxation is exact (issue #13).

For a network, f(k) is the smallest max flow that can survive when k arcs
are cut. This script computes f(0), f(1), ... up to its first zero, the
lower convex envelope of f, and the wall that each optimal plan cuts into,
and writes them to results/budget_curves.csv.

The LP bound is the envelope
----------------------------
Price each cut arc at lambda >= 0 instead of limiting their number. A plan
then picks an s-t cut C and pays min(c_e, lambda) for each of its arcs (cut
the arc, or let its flow through), so the priced problem is a minimum cut
with capacities min(c_e, lambda), and its value is

    L(lambda) = min_k f(k) + lambda * (k - B).

A minimum cut's LP relaxation has an integral optimum, so pricing the budget
constraint of classical_baselines' LP relaxation gives the same L(lambda),
and by LP duality the LP bound is the maximum of L(lambda) over lambda >= 0.
That maximum is the lower convex envelope of f at B. The LP bound therefore
equals the envelope, and the LP is exact at B if and only if f(B) lies on
it. The QUBO's penalty window (run_benchmark.lambda_window) is non-empty
only when B is a vertex of the same envelope.

Walls
-----
After an optimal plan is removed, a minimum s-t cut (S, T) of what is left
gives the plan's wall: the arcs of the network from S to T. Cutting k arcs
of a wall C leaves at best c(C) minus its k largest capacities, g_C(k).
Each extra cut saves less than the one before, so g_C is convex. f is the
minimum of g_C over all walls, so when one wall is optimal at every k,
f = g_C is convex and the LP is exact at every budget. The LP can only fall
short where the optimal wall changes with k.

Usage
-----
    python budget_curves.py --out results/budget_curves.csv

reads the networks named in results/classical_bounds.csv and solves each
f(k) with Gurobi; --exact brute enumerates plans instead (tiny networks
only, no license needed).
"""
import argparse
import contextlib
import csv
import datetime
import io
import json
import sys
from fractions import Fraction
from pathlib import Path

import networkx as nx

import network_interdiction as ni
import run_benchmark as rb

REPO = Path(__file__).resolve().parent
COLUMNS = ['instance', 'V', 'E', 'k', 'flow', 'envelope', 'on_envelope', 'wall']


def lower_envelope(curve):
    """
    The lower convex envelope of the points (k, curve[k]), evaluated at each
    k, as exact fractions (the inputs are integers).
    """
    points = [(k, Fraction(value)) for k, value in enumerate(curve)]
    hull = []
    for point in points:
        # Drop the last hull point while it lies on or above the segment
        # from the one before it to the new point.
        while len(hull) >= 2 and (
                (hull[-1][0] - hull[-2][0]) * (point[1] - hull[-2][1])
                - (hull[-1][1] - hull[-2][1]) * (point[0] - hull[-2][0])) <= 0:
            hull.pop()
        hull.append(point)
    values = []
    for (k0, f0), (k1, f1) in zip(hull, hull[1:]):
        values.extend(f0 + (f1 - f0) * Fraction(k - k0, k1 - k0)
                      for k in range(k0, k1))
    values.append(hull[-1][1])
    return values


def wall_curve(capacities, length):
    """g_C(k) for k < length: the wall's capacity minus its k largest arcs."""
    largest = sorted(capacities, reverse=True)
    return [sum(largest) - sum(largest[:k]) for k in range(length)]


def wall(graph, source, sink, plan):
    """
    The plan's wall: the arcs (u, v, capacity) of the network that cross a
    minimum s-t cut of what is left once the plan's arcs are removed.
    """
    rest = graph.copy()
    rest.remove_edges_from(plan)
    _, (source_side, _) = nx.minimum_cut(rest, source, sink, capacity='weight')
    return sorted((u, v, graph[u][v]['weight']) for u, v in graph.edges()
                  if u in source_side and v not in source_side)


def optimal_plan(backend, graph, source, sink, k):
    """(f(k), an optimal plan of at most k arcs)."""
    if backend == 'brute':
        flow, plan = rb.brute_force_nip_optimum(graph, source, sink, k)
    elif backend == 'gurobi':
        with contextlib.redirect_stdout(io.StringIO()):
            _, plan = ni.solve_nip_gurobi(graph, source, sink, k)
        flow = rb.max_flow(graph, source, sink, plan)
    else:
        raise ValueError(f'unknown exact backend: {backend}')
    return flow, list(plan)


def budget_curve(graph, source, sink, backend='gurobi'):
    """[(f(k), wall at k)] for k = 0 up to the first k with f(k) = 0."""
    curve = []
    for k in range(graph.number_of_edges() + 1):
        flow, plan = optimal_plan(backend, graph, source, sink, k)
        found = wall(graph, source, sink, plan)
        # The wall is what the plan leaves: its capacity after the plan's
        # arcs are cut is the surviving flow.
        cut = {(u, v) for u, v in plan}
        assert abs(sum(c for u, v, c in found if (u, v) not in cut) - flow) < 1e-9
        curve.append((flow, found))
        if flow == 0:
            break
    return curve


def curve_rows(instance, backend='gurobi'):
    graph, source, sink = ni.read_flow_file(instance)
    curve = budget_curve(graph, source, sink, backend)
    envelope = lower_envelope([flow for flow, _ in curve])
    return [{'instance': instance, 'V': graph.number_of_nodes(),
             'E': graph.number_of_edges(), 'k': k, 'flow': flow,
             'envelope': float(envelope[k]),
             'on_envelope': envelope[k] == flow,
             'wall': json.dumps([list(arc) for arc in arcs])}
            for k, (flow, arcs) in enumerate(curve)]


def case_instances(path):
    """The networks named in a results CSV, in order of first appearance."""
    with open(path, newline='') as handle:
        rows = csv.DictReader(line for line in handle if not line.startswith('#'))
        return list(dict.fromkeys(row['instance'] for row in rows))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split('\n\n')[1],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        '--cases', default='results/classical_bounds.csv', metavar='CSV',
        help='results CSV whose instance column names the networks '
             '(default: results/classical_bounds.csv)')
    parser.add_argument('--exact', choices=['gurobi', 'brute'], default='gurobi',
                        help='how each f(k) is solved (default: gurobi)')
    parser.add_argument('--out', required=True, metavar='PATH',
                        help='CSV to write')
    args = parser.parse_args(argv)
    instances = case_instances(args.cases)
    rows = []
    for instance in instances:
        print(f'=== {instance}')
        rows.extend(curve_rows(instance, args.exact))
    if args.exact == 'gurobi':
        import gurobipy
        backend = ('gurobi (gurobipy '
                   + '.'.join(map(str, gurobipy.gurobi.version()))
                   + f', {ni.DEFAULT_GUROBI_THREADS} threads)')
    else:
        backend = 'brute force'
    header = [
        'Generated by budget_curves.py -- see its docstring.',
        'command: ' + ' '.join([Path(sys.argv[0]).name, *(argv or sys.argv[1:])]),
        f'repo commit: {rb.repo_commit()}',
        'generated (UTC): '
        + datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        f'exact backend: {backend}',
        f'networks: the {len(instances)} named in {args.cases}',
        'flow = f(k), the best surviving flow after cutting at most k arcs, '
        'for k = 0 up to its first zero; envelope = the lower convex envelope '
        'of f at k; wall = [[u, v, capacity], ...] of a minimum cut left by '
        'the optimal plan (ties broken by the solver).',
    ]
    with open(args.out, 'w', newline='') as handle:
        for line in header:
            handle.write(f'# {line}\n')
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} rows for {len(instances)} networks to {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
