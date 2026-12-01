"""
Two-wall networks: instances on which the LP relaxation falls short (#13).

budget_curves.py shows that the LP bound at budget B is the lower convex
envelope of f, where f(k) is the best surviving flow after k cuts. So the LP
can only fall short at a budget where f lies above its envelope, and that
needs the best wall to change with the budget. Random networks rarely do
this; a two-wall network does it by design:

    s --(K heavy arcs)--> entrances --(middle arcs)--> exits --(N light arcs)--> t

with N > K. The light arcs carry less in total, so while k < K the best plan
cuts the largest light arcs and f falls by about one light arc per cut. But
cutting the K heavy arcs stops all flow, so f drops to 0 at k = K. For
0 < k < K, f(k) then lies above the straight line from f(0) to f(K) = 0, and
the LP falls short at every one of those budgets.

Uniform capacities make this exact (two_wall(K, N) with seed None): heavy
arcs M = 10(N - K + 2), light arcs 10, middle arcs 2M joining every entrance
to every exit. Then f(k) = 10(N - k) for k < K, f(K) = 0, and the envelope,
so the LP bound, is 10N(1 - B/K). At B = K - 1 with N = 2K the optimum is
(K + 1)/2 times the LP bound, so no constant bounds that ratio. Altner,
Ergun and Uhan (2010) showed the same for Wood's formulation, which this LP
relaxes.

The catalog
-----------
CATALOG lists the committed networks in testcases/lp_gap/: five sizes, from
K = 2 heavy and N = 3 light arcs up to K = 10 and N = 20, each with three
seeds and two middles. Capacities are random around the uniform values
(heavy within 20% of M, light from 5 to 15), so the shape usually holds but
is not guaranteed; the results record where it does. A `dense` middle joins
every entrance to every exit; a `sparse` one keeps each such arc with
probability 0.6, which adds walls that mix heavy, middle and light arcs.
Either way entrance i always feeds exit i, so the network has K arc-disjoint
paths and f first reaches 0 at k = K.

Usage
-----
    python lp_gap_instances.py --out testcases/lp_gap
    python run_benchmark.py --exact gurobi --solvers none \\
        --baselines greedy,lp,lagrangian \\
        $(python lp_gap_instances.py --print-cases) \\
        --out results/lp_gap_cases.csv

--print-cases lists every budget from 1 to K of each catalog network, and
the budgets of the existing testcases/ networks where f lies above its
envelope (from results/budget_curves.csv), each with lambda `auto`.
"""
import argparse
import os
import sys

import networkx as nx
import numpy as np
import pandas as pd

import instances

LP_GAP_DIR = os.path.join('testcases', 'lp_gap')
SIZES = [(2, 3), (3, 5), (4, 8), (6, 12), (10, 20)]
MIDDLES = {'dense': 1.0, 'sparse': 0.6}
SEEDS = range(3)
CATALOG = [(K, N, middle, seed) for K, N in SIZES for middle in MIDDLES
           for seed in SEEDS]
LIGHT = 10
CURVES = os.path.join('results', 'budget_curves.csv')


def heavy_capacity(K, N):
    """M: heavy enough that the light wall is cheaper at every k < K."""
    return LIGHT * (N - K + 2)


def two_wall(K, N, middle='dense', seed=None):
    """
    (graph, source, sink) of a two-wall network: source 0, entrances
    1..K, exits K+1..K+N, sink K+N+1. With seed None the capacities are
    the uniform ones of the module docstring (and the middle must be dense).
    """
    if not 2 <= K < N:
        raise ValueError('a two-wall network needs 2 <= K < N')
    density = MIDDLES[middle]
    M = heavy_capacity(K, N)
    source, sink = 0, K + N + 1
    entrances = range(1, K + 1)
    exits = range(K + 1, K + N + 1)
    graph = nx.DiGraph()
    graph.add_nodes_from(range(K + N + 2))
    if seed is None:
        if middle != 'dense':
            raise ValueError('uniform capacities need a dense middle')
        graph.add_weighted_edges_from((source, a, M) for a in entrances)
        graph.add_weighted_edges_from((b, sink, LIGHT) for b in exits)
        graph.add_weighted_edges_from((a, b, 2 * M) for a in entrances
                                      for b in exits)
        return graph, source, sink
    rng = np.random.default_rng([K, N, round(100 * density), seed])
    low, high = round(0.8 * M), round(1.2 * M)
    graph.add_weighted_edges_from(
        (source, a, int(rng.integers(low, high + 1))) for a in entrances)
    graph.add_weighted_edges_from(
        (b, sink, int(rng.integers(LIGHT // 2, 3 * LIGHT // 2 + 1))) for b in exits)
    keep = rng.random((K, N)) < density
    for i, a in enumerate(entrances):
        for j, b in enumerate(exits):
            # Entrance i always feeds exit i: K arc-disjoint paths.
            if keep[i, j] or i == j:
                graph.add_edge(a, b, weight=2 * M)
    for j, b in enumerate(exits):
        if graph.in_degree(b) == 0:
            graph.add_edge(int(entrances[rng.integers(K)]), b, weight=2 * M)
    return graph, source, sink


def instance_name(K, N, middle, seed):
    return f'twowall_K{K}_N{N}_{middle}_s{seed}.flow'


def instance_path(K, N, middle, seed):
    return os.path.join(LP_GAP_DIR, instance_name(K, N, middle, seed))


def write_catalog(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for K, N, middle, seed in CATALOG:
        graph, source, sink = two_wall(K, N, middle, seed)
        path = os.path.join(out_dir, instance_name(K, N, middle, seed))
        instances.write_flow_file(path, graph, source, sink)
        paths.append(path)
    return paths


def existing_gap_cases(curves=CURVES):
    """(instance, B) where an existing network's f lies above its envelope."""
    frame = pd.read_csv(curves, comment='#')
    off = frame[~frame['on_envelope']]
    return list(zip(off['instance'], off['k']))


def cases(curves=CURVES):
    """Every (instance, B) the results CSV covers, in order."""
    rows = [(instance_path(K, N, middle, seed), B)
            for K, N, middle, seed in CATALOG for B in range(1, K + 1)]
    return rows + existing_gap_cases(curves)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split('\n\n')[0].strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--out', metavar='DIR',
                       help='write the catalog networks to DIR')
    group.add_argument('--print-cases', action='store_true',
                       help="print run_benchmark.py's --case arguments")
    args = parser.parse_args(argv)
    if args.out:
        paths = write_catalog(args.out)
        print(f'Wrote {len(paths)} networks to {args.out}')
    else:
        print(' '.join(f'--case {instance}:{B}:auto' for instance, B in cases()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
