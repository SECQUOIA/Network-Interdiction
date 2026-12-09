import networkx as nx
# import dwave_networkx as dnx
import numpy as np
from gurobipy import *
import os.path
import neal, dimod
import subprocess
import matplotlib.pyplot as plt
import solve_qubo_via_dwave
import random
import time
from pyqubo import Binary
from numbers import Real

DEFAULT_GUROBI_THREADS = 8


def _gurobi_model():
    """Create every NIP model with the same explicit solver thread budget."""
    model = Model("NIP")
    model.setParam('OutputFlag', 0)
    model.setParam('Threads', DEFAULT_GUROBI_THREADS)
    return model


def read_flow_file(filename):
    f = open(filename, 'r')
    g = nx.DiGraph()
    lines = f.readlines()
    f.close()

    num_nodes = int(lines[0])
    second_line = lines[1]
    second_line_words = second_line.split()
    network_src_node = int(second_line_words[0])
    network_tgt_node = int(second_line_words[1])

    g.add_nodes_from(range(num_nodes))
    for line in lines[2:]:
        words = line.split()
        src_node = int(words[0])
        tgt_node = int(words[1])
        weight = int(words[2])
        g.add_edge(src_node, tgt_node, weight=weight)
    
    return g, network_src_node, network_tgt_node

def leda_to_flow_file(num_nodes):
    inputfile = open(f'./testcases/{num_nodes}.u', 'r')
    for i in range(3):
        inputfile.readline()
    if num_nodes != int(inputfile.readline()):
        print("Input Graph does not match desired node count..")
        exit(1)
    for i in range(num_nodes):
        inputfile.readline()
    num_edges = int(inputfile.readline())
    g = nx.Graph()
    g.add_nodes_from(list(range(num_nodes)))

    for i in range(num_edges):
        line = inputfile.readline()
        strings = line.split()
        g.add_edge(int(strings[0])-1, int(strings[1])-1)

    if nx.is_planar(g) == False:
        print("The grpah is not planar?")
        exit(1)

    #keep adding directed edges until the graph is SCC, also since the planar graph is already maximal, we cannot add *new* edges but just add directions to exisiting edges
    di_g = nx.DiGraph()
    for e in g.edges():
        coin_flip = random.randint(0, 1)
        if coin_flip == 0:
            di_g.add_edge(e[0], e[1])
        else:
            di_g.add_edge(e[1], e[0])
    strong_connected = nx.is_strongly_connected(di_g)    

    while not strong_connected:
        for e in di_g.edges():
            if (e[1], e[0]) not in di_g.edges():
                di_g.add_edge(e[1], e[0])
        strong_connected = nx.is_strongly_connected(di_g)
    
    for e in di_g.edges():
        # add random edge weights (capacities) from 15-100
        di_g.edges[e]['weight'] = np.random.randint(15,100)

    sorted_nodes = sorted(di_g.degree, key=lambda x: x[1], reverse=True)
    src_node = sorted_nodes[0][0]
    tgt_node = sorted_nodes[1][0]

    file_to_write = open(f'./testcases/{num_nodes}.planarflow', 'w')
    file_to_write.write(f"{nx.number_of_nodes(di_g)}\n")
    file_to_write.write(f"{src_node} {tgt_node}\n")
    for e in di_g.edges():
        file_to_write.write(f"{e[0]} {e[1]} {di_g[e[0]][e[1]]['weight']}\n")
    file_to_write.close()

def create_random_nn_graphs(n, k, seed=42):
    g = nx.random_geometric_graph(n, 0, 2, seed=seed)

    for i in g.nodes():
        dist_array = []
        for j in g.nodes():
            curr_dist = np.linalg.norm(np.asarray(g.nodes[i]['pos']) - np.asarray(g.nodes[j]['pos']))
            dist_array.append(curr_dist)
        
        idx = np.argpartition(np.asarray(dist_array), k+1)
        for m in range(k):
            g.add_edge(i, idx[m+1])

        # g.add_edge(i,neighbor)
    
    di_g = nx.DiGraph()
    for e in g.edges():
        coin_flip = random.randint(0, 1)
        if coin_flip == 0:
            di_g.add_edge(e[0], e[1])
        else:
            di_g.add_edge(e[1], e[0])
    strong_connected = nx.is_strongly_connected(di_g)    

    while not strong_connected:
        for e in di_g.edges():
            if (e[1], e[0]) not in di_g.edges():
                di_g.add_edge(e[1], e[0])
        strong_connected = nx.is_strongly_connected(di_g)
    
    for e in di_g.edges():
        # add random edge weights (capacities) from 15-100
        di_g.edges[e]['weight'] = np.random.randint(15,100)

    sorted_nodes = sorted(di_g.degree, key=lambda x: x[1], reverse=True)
    src_node = sorted_nodes[0][0]
    tgt_node = sorted_nodes[1][0]

    file_to_write = open(f'./testcases/{n}_{k}.2dnnflow', 'w')
    file_to_write.write(f"{nx.number_of_nodes(di_g)}\n")
    file_to_write.write(f"{src_node} {tgt_node}\n")
    for e in di_g.edges():
        file_to_write.write(f"{e[0]} {e[1]} {di_g[e[0]][e[1]]['weight']}\n")
    file_to_write.close()


def create_random_erdos_renyi_graphs(n, p, seed=42):
    g = nx.gnp_random_graph(n, p, seed=seed, directed=False)

    while nx.is_connected(g) == False:
        seed += 1
        g = nx.gnp_random_graph(n, p, seed=seed, directed=False)
    # print(f'The seed is {seed}')

    di_g = nx.DiGraph()
    for e in g.edges():
        coin_flip = random.randint(0, 1)
        if coin_flip == 0:
            di_g.add_edge(e[0], e[1])
        else:
            di_g.add_edge(e[1], e[0])

    strong_connected = nx.is_strongly_connected(di_g)   
    while not strong_connected:
        for e in di_g.edges():
            if (e[1], e[0]) not in di_g.edges():
                di_g.add_edge(e[1], e[0])
        strong_connected = nx.is_strongly_connected(di_g)

    for e in di_g.edges():
        # add random edge weights (capacities) from 15-100
        di_g.edges[e]['weight'] = np.random.randint(15,100)
    
    sorted_nodes = sorted(di_g.degree, key=lambda x: x[1], reverse=True)
    src_node = sorted_nodes[0][0]
    tgt_node = sorted_nodes[1][0]

    file_to_write = open(f'./testcases/{n}_{p}.erdosflow', 'w')
    file_to_write.write(f"{nx.number_of_nodes(di_g)}\n")
    file_to_write.write(f"{src_node} {tgt_node}\n")
    for e in di_g.edges():
        file_to_write.write(f"{e[0]} {e[1]} {di_g[e[0]][e[1]]['weight']}\n")
    file_to_write.close()

# add the knapsack constraint to objective
def solve_nip_gurobi_relaxation(G, src_node, tgt_node, B, λ_min, λ_max,
                               max_iterations=100, time_limit=None,
                               threads=None):
    """Binary Lagrangian search, returning every iterate's solver lower bound.

    This is not a continuous LP relaxation. For each nonnegative lambda,
    L(lambda) = min_x flow(x) + lambda*(|x|-B) <= optimal budgeted flow.
    ObjBound is the global lower bound for that minimization (subject to
    Gurobi tolerances); an over-budget incumbent is never an upper bound.
    The existing midpoint search is a heuristic for choosing multipliers,
    not a proof that its best lower bound equals the budgeted optimum.

    ``time_limit`` is a soft wall-time budget in seconds for the whole
    search, model construction included: the deadline is checked again
    after each model is built, the solve gets only the time left then, and
    no solve starts once the budget is spent. The search can still end after
    the budget: building a model and the max-flow check after a solve are
    not interrupted, and Gurobi can run past its TimeLimit while it finishes
    a stopped solve and computes its result attributes. A solve stopped by
    the limit still
    contributes its ObjBound, which remains a valid bound on L(lambda), and
    its incumbent if it has one. Whenever the budget ends the search,
    ``time_limited`` is True and the bounds, incumbent and history gathered
    so far are returned. None means no limit. ``threads`` overrides
    Gurobi's Threads parameter; None keeps the default of 8.
    """
    if (not np.isfinite([λ_min, λ_max]).all()
            or not 0 <= λ_min <= λ_max):
        raise ValueError('lambda interval must be finite and nonnegative')
    if not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError('max_iterations must be positive')
    if time_limit is not None and not (np.isfinite(time_limit)
                                       and time_limit > 0):
        raise ValueError('time_limit must be positive and finite')
    deadline = None if time_limit is None else time.perf_counter() + time_limit
    def compute_objective(di_g, x):
        di_g_copy = di_g.copy()
        edge_counter = 0
        for (u,v) in di_g.edges():
            if x[edge_counter] == 1:
                di_g_copy.remove_edge(u,v)
            edge_counter += 1

        flow_value, flow_dict = nx.maximum_flow(di_g_copy, src_node, tgt_node, capacity='weight')
        return flow_value
    
    finished = False
    best_obj = np.inf
    best_sol = []
    list_of_λs = []
    num_of_iterations_without_improvement = 0
    curr_ite = 0
    history = []
    lower_bound = 0.0
    time_limited = False


    while (not finished and num_of_iterations_without_improvement < 5
           and curr_ite < max_iterations):
        if deadline is not None and deadline - time.perf_counter() <= 0:
            time_limited = True
            break
        curr_ite += 1
        curr_λ = (λ_min + λ_max) / 2
        list_of_λs.append(curr_λ)

        if len(list_of_λs) > 5:
            list_of_λs.pop(0)

        m = _gurobi_model()
        if threads is not None:
            m.setParam('Threads', int(threads))

        # Create binary variables x indexed over edges of G
        x = m.addVars(G.edges(), vtype=GRB.BINARY, name='x')

        # Create binary variables gamma indexed over edges of G
        gamma = m.addVars(G.edges(), vtype=GRB.BINARY, name='gamma')

        # Create binary variables pi indexed over nodes of G
        pi = m.addVars(G.nodes(), vtype=GRB.BINARY, name='pi')

        # Set objective
        m.setObjective(quicksum(G[u][v]['weight']*(1-x[u,v])*gamma[u,v] for u,v in G.edges()) + curr_λ*(quicksum(x[u,v] for u,v in G.edges()) - B), GRB.MINIMIZE)

        # Add constraints
        # For each edge (i,j) pi_i - pi_j - gamma_ij <= 0
        for u,v in G.edges():
            m.addConstr(pi[u] - pi[v] - gamma[u,v] <= 0)

        # pi_t - pi_s <= -1
        m.addConstr(pi[tgt_node] - pi[src_node] <= -1)

        # Building the model used part of the budget: the solve gets only
        # what is left now, and does not start if nothing is.
        if deadline is not None:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                time_limited = True
                break
            m.setParam('TimeLimit', remaining)

        # Solve the model
        m.optimize()
        if m.Status == GRB.TIME_LIMIT:
            time_limited = True
        elif m.Status != GRB.OPTIMAL:
            raise RuntimeError('Lagrangian solve did not reach optimality')
        status = 'OPTIMAL' if m.Status == GRB.OPTIMAL else 'TIME_LIMIT'
        # A solve stopped before its root bound reports ObjBound = -inf.
        bound = float(m.ObjBound)
        lower_bound = max(lower_bound, bound)
        recorded = bound if np.isfinite(bound) else None
        if m.SolCount == 0:
            history.append({'lambda': curr_λ, 'status': status,
                            'lower_bound': recorded,
                            'objective': None, 'num_interdicted': None,
                            'surviving_flow': None})
            print(f'Iteration {curr_ite}, Current lambda is {curr_λ}, '
                  'stopped by the time limit before an incumbent')
            break

        x_vals = []
        for e in G.edges():
            x_vals.append(int(x[e].X > 0.5))

        num_interdicted_edge = sum(x_vals)
        curr_obj = compute_objective(G, x_vals)
        history.append({'lambda': curr_λ, 'status': status,
                        'lower_bound': recorded,
                        'objective': float(m.ObjVal),
                        'num_interdicted': num_interdicted_edge,
                        'surviving_flow': float(curr_obj)})

        print(f'Iteration {curr_ite}, Current lambda is {curr_λ}, Number of interdicted edges is {num_interdicted_edge}, Current objective is {curr_obj}')

        if num_interdicted_edge <= B: # we can decrease the lambda and see if we get better obj
            λ_max = curr_λ #discard the right half of the lambda interval
            if curr_obj >= best_obj:
                num_of_iterations_without_improvement += 1
            else:
                num_of_iterations_without_improvement = 0 # reset counter
                best_obj = curr_obj
                best_sol = [edge for edge, bit in zip(G.edges(), x_vals) if bit]
        else:
            num_of_iterations_without_improvement = 0
            λ_min = curr_λ #discard the left half of the lambda interval
        
        if len(list_of_λs) == 5 and np.std(list_of_λs) < 0.1:
            finished = True
        if time_limited:
            break

    print('-------------------')
    print(f'Best obj is {best_obj}')
    return {'lower_bound': lower_bound,
            'feasible_flow': None if not np.isfinite(best_obj) else float(best_obj),
            'interdicted_edges': best_sol, 'iterations': history,
            'time_limited': time_limited}

# add dual constraint to the objective
def gurobi_verify_parameters(G, src_node, tgt_node, B, λ, β):
    """
    Solve the *penalised* (QUBO-shaped) model exactly with Gurobi at
    coefficients (λ, β), i.e. the same objective nip_to_qubo() encodes.

    Returns (qubo_objective, nip_objective, interdicted_edges), where
    qubo_objective is Gurobi's optimal value of the penalised objective
    (the exact QUBO ground-state energy, used as the Opt_QUBO column by
    run_benchmark.py -- issue #6) and nip_objective is the max flow that
    survives interdicting those edges. It used to only print these.
    """
    def compute_objective(di_g, x):
        di_g_copy = di_g.copy()
        edge_counter = 0
        for (u,v) in di_g.edges():
            if x[edge_counter] == 1:
                # print(edge_counter)
                di_g_copy.remove_edge(u,v)
            edge_counter += 1

        flow_value, flow_dict = nx.maximum_flow(di_g_copy, src_node, tgt_node, capacity='weight')
        return flow_value
    
    def check_knapsack_constraint(G, gamma, pi):
        total_sum = 0
        for (u,v) in G.edges():
            total_sum += pi[u].x * (1-pi[v].x) * (1-gamma[u,v].x)
        return total_sum

    m = _gurobi_model()

    x = m.addVars(G.edges(), vtype=GRB.BINARY, name='x')
    gamma = m.addVars(G.edges(), vtype=GRB.BINARY, name='gamma')
    pi = m.addVars(G.nodes(), vtype=GRB.BINARY, name='pi')
    w = m.addVars(G.edges(), vtype=GRB.BINARY, name='w')


    obj_func = 0
    for (u,v) in G.edges():
        temp_u = pi[u]
        temp_v = pi[v]

        if u == src_node:
            temp_u = 1
        elif u == tgt_node:
            temp_u = 0

        if v == src_node:
            temp_v = 1
        elif v == tgt_node:
            temp_v = 0
        
        obj_func += β * (temp_u - temp_u * temp_v - temp_u * gamma[u,v] + w[u,v]*(temp_u + temp_v + gamma[u,v]-1) + (temp_u * temp_v + temp_u * gamma[u,v] + temp_v * gamma[u,v]) - (temp_u + temp_v + gamma[u,v]))

    # Set objective
    m.setObjective(quicksum(G[u][v]['weight']*(1-x[u,v])*gamma[u,v] for u,v in G.edges()) + obj_func + λ * (quicksum(x[u,v] for u,v in G.edges()) - B), GRB.MINIMIZE)

    # Solve the model
    m.optimize()
    x_vals = []
    interdicted_edges = []
    for e in G.edges():
        x_vals.append(x[e].X)
        if x[e].x == 1.0:
            interdicted_edges.append(e)

    num_interdicted_edge = sum(x_vals)
    curr_obj = compute_objective(G, x_vals)
        
    print('----------------------------')
    print(f'NIP Obj is {curr_obj}, Gurobi Objective is {m.ObjVal}')
    print(f"Interdicted edges are: {interdicted_edges}")
    print('----------------------------')

    return m.ObjVal, curr_obj, interdicted_edges
    
def _build_nip_milp(G, src_node, tgt_node, B, interdictable=None):
    """
    The single-level NIP MILP (Wood 1993): min sum u(1-x)gamma subject to the
    min-cut constraints and sum(x) <= B. Returns (model, x) with the model
    not yet optimized; OutputFlag is 0 and Threads is 8.

    `interdictable` (issue #14), when given, is the set of arcs that may be
    cut; every other arc's x is fixed at 0, as nip_to_qubo() does for the
    QUBO. By default every arc may be cut.
    """
    m = _gurobi_model()
    # m.setParam('PoolSolutions', 5)

    # Create binary variables x indexed over edges of G
    x = m.addVars(G.edges(), vtype=GRB.BINARY, name='x')
    if interdictable is not None:
        allowed = set(interdictable)
        unknown = allowed - set(G.edges())
        if unknown:
            raise ValueError(f"interdictable arcs not in the graph: {sorted(unknown)}")
        for e in G.edges():
            if e not in allowed:
                x[e].UB = 0

    # Create binary variables gamma indexed over edges of G
    gamma = m.addVars(G.edges(), vtype=GRB.BINARY, name='gamma')

    # Create binary variables pi indexed over nodes of G
    pi = m.addVars(G.nodes(), vtype=GRB.BINARY, name='pi')

    # Set objective
    # Minimize sum over edges of weights times (1-x) times gamma
    m.setObjective(quicksum(G[u][v]['weight']*(1-x[u,v])*gamma[u,v] for u,v in G.edges()), GRB.MINIMIZE)

    # Add constraints
    # For each edge (i,j) pi_i - pi_j - gamma_ij <= 0
    for u,v in G.edges():
        m.addConstr(pi[u] - pi[v] - gamma[u,v] <= 0)

    # Equality knapsack sontraint over x in all edges being less than B
    m.addConstr(quicksum(x[u,v] for u,v in G.edges()) <= B)

    # pi_t - pi_s <= -1
    m.addConstr(pi[tgt_node] - pi[src_node] <= -1)

    return m, x


# solve the original NIP MIP
def solve_nip_gurobi(G, src_node, tgt_node, B, interdictable=None):
    m, x = _build_nip_milp(G, src_node, tgt_node, B, interdictable)

    # Solve the model
    m.optimize()

    x_vals = []
    interdicted_edges = []
    for e in G.edges():
        x_vals.append(x[e].X)
        if x[e].x == 1.0:
            interdicted_edges.append(e)

    print('----------------------------')
    print(f"Optimal Obj Val from Gurobi is {m.ObjVal}")
    print(f"Interdicted edges are: {interdicted_edges}")
    print('----------------------------')

    return m.ObjVal, interdicted_edges


def solve_nip_gurobi_trajectory(G, src_node, tgt_node, B, threads=None):
    """
    Solve the NIP MILP with a MIPSOL callback that records every incumbent,
    following the incumbent-trajectory callback in the quantum-preconditioning
    repository (qp_gurobi/solve.py).

    Each incumbent is scored the way every other method in the benchmark is:
    by the true max flow that survives cutting its interdicted arcs. (The
    MILP objective of an incumbent is the capacity of the cut Gurobi pairs
    with it, which can exceed that flow until the cut is optimal.) The
    callback only stores the incumbent's arcs; the max flows are computed
    after the solve so they do not slow Gurobi down or distort its clock.

    Returns a dict with
        objective         optimal surviving flow (Gurobi's ObjVal)
        interdicted_edges the optimal arc set
        runtime_sec       Gurobi's Runtime (excludes building the model)
        trajectory        [(seconds, surviving flow), ...] for every
                          incumbent, in the order Gurobi found them. If
                          Gurobi reports no MIPSOL event, one point at
                          runtime_sec with the final solution.

    ``threads`` overrides Gurobi's Threads parameter. None keeps the
    repository default of eight; zero explicitly selects Gurobi's auto mode.
    """
    m, x = _build_nip_milp(G, src_node, tgt_node, B)
    if threads is not None:
        m.setParam('Threads', int(threads))
    edges = list(G.edges())
    incumbents = []  # (seconds, interdicted arcs)

    def _cb(model, where):
        """Record each new incumbent's time and interdicted arcs."""
        if where == GRB.Callback.MIPSOL:
            t = float(model.cbGet(GRB.Callback.RUNTIME))
            values = model.cbGetSolution([x[e] for e in edges])
            incumbents.append((t, [e for e, v in zip(edges, values) if v > 0.5]))

    m.optimize(_cb)

    interdicted_edges = [e for e in edges if x[e].X > 0.5]
    if not incumbents:
        incumbents.append((float(m.Runtime), interdicted_edges))

    def surviving_flow(cut):
        g_copy = G.copy()
        g_copy.remove_edges_from(cut)
        return nx.maximum_flow(g_copy, src_node, tgt_node, capacity='weight')[0]

    return {
        'objective': m.ObjVal,
        'interdicted_edges': interdicted_edges,
        'runtime_sec': float(m.Runtime),
        'trajectory': [(t, surviving_flow(cut)) for t, cut in incumbents],
    }

def improve_dwave_solution(di_g, x, src_node, tgt_node, B, candidate_edges=None):
    """
    Greedily add/remove interdicted edges so exactly B edges are
    interdicted, then return the resulting edge set and its max-flow
    objective.

    `candidate_edges`, when given, limits which edges the repair may add
    (issue #14: a decomposition piece may only interdict the arcs it owns,
    so there must be at least B of them). By default every edge is a
    candidate, as before.

    `x` is a 0/1 array indexed like sorted(di_g.edges()) -- the caller's
    own decode of its sample, not a raw sample dict. This used to decompose
    a raw annealer `sample` internally, assuming integer variable keys (the
    nip_cubic.jl/Julia QUBO format used by the now-unsupported
    solve_nip_qubo path, see issue #5). That silently no-op'd (treated
    every sample as "0 edges interdicted", ignoring it entirely) when given
    the string-keyed samples PyQUBO's nip_to_qubo() produces -- which is
    what qubo_verify_parameters(), the only currently-supported caller,
    actually passes. Fixed by taking the already-decoded `x` directly;
    callers already decode their own sample for their own dual-constraint
    checks, so this removes the format-coupling instead of just
    re-fixing it to match one format again.
    """
    def compute_objective(di_g, src_node, tgt_node, interdicted_edges):
        di_g_copy = di_g.copy()
        for (u,v) in interdicted_edges:
            di_g_copy.remove_edge(u,v)

        flow_value, flow_dict = nx.maximum_flow(di_g_copy, src_node, tgt_node, capacity='weight')
        return flow_value

    edge_list = sorted(di_g.edges(), key=lambda element: (element[0], element[1]))
    if candidate_edges is not None:
        candidate_edges = set(candidate_edges)
    interdicted_edges = []
    for i in range(len(x)):
        if x[i] == 1:
            interdicted_edges.append(edge_list[i])

    # greedily interdict edge
    if sum(x) < B:
        for _ in range(B - sum(x)):
            best_obj = np.inf
            best_candidate_interdicted_edge = (0,0)

            for i in range(len(edge_list)):
                candidate_interdicted_edge = edge_list[i]
                if candidate_edges is not None and candidate_interdicted_edge not in candidate_edges:
                    continue
                if candidate_interdicted_edge not in interdicted_edges:
                    temp_interdicted_edges = interdicted_edges.copy()
                    temp_interdicted_edges.append(candidate_interdicted_edge)
                    temp_obj = compute_objective(di_g, src_node, tgt_node,  temp_interdicted_edges)
                    if temp_obj < best_obj:
                        best_obj = temp_obj
                        best_candidate_interdicted_edge = candidate_interdicted_edge
            interdicted_edges.append(best_candidate_interdicted_edge)
    
    # greddily un-interdict edge
    elif sum(x) > B:
        for _ in range(sum(x) - B):
            best_obj = np.inf
            best_candidate_interdicted_edge = (0,0)

            for e in interdicted_edges:
                temp_interdicted_edges = interdicted_edges.copy()
                temp_interdicted_edges.remove(e)
                temp_obj = compute_objective(di_g, src_node, tgt_node,  temp_interdicted_edges)
                if temp_obj < best_obj:
                    best_obj = temp_obj
                    best_candidate_interdicted_edge = e

            interdicted_edges.remove(best_candidate_interdicted_edge)

    return interdicted_edges, compute_objective(di_g, src_node, tgt_node,  interdicted_edges)

def solve_nip_qubo(name, di_g, λ_min, λ_max, src_node, tgt_node, B=2, solver='sa'):
    # UNSUPPORTED (see issue #5): this path shells out to `julia nip_cubic.jl`,
    # which is not included in this repository, so it will fail with a
    # confusing "no such file" error if run as-is. Left in place for
    # reference. Prefer nip_to_qubo() + qubo_verify_parameters() (used in
    # main()), which builds the QUBO directly via PyQUBO instead of Julia.
    # Also note: its call below to improve_dwave_solution() passes a raw
    # sample dict, which no longer matches that function's signature (it
    # now takes an already-decoded x array -- see improve_dwave_solution's
    # docstring); update that call too if this path is ever revived.
    raise NotImplementedError(
        "solve_nip_qubo() depends on the missing nip_cubic.jl script (see issue #5) "
        "and is currently unsupported. Use nip_to_qubo() + qubo_verify_parameters() instead."
    )
    # decompose qubo samples to variables in our integer program, note: the order of edges is VERY important
    def decompose_dwave_sample(sample):
        num_edges = len(di_g.edges())
        num_nodes = len(di_g.nodes())
        x = np.zeros(num_edges, dtype=int)
        γ = np.zeros(num_edges, dtype=int)
        π = np.zeros(num_nodes, dtype=int)

        for i in range(num_edges):
            if i not in sample:
                x[i] = 0
            else:
                x[i] = sample[i]

            if i+num_edges not in sample:
                print(i)
                γ[i] = 0
            else:
                γ[i] = sample[i+num_edges]

        for i in range(num_nodes):
            if i+2*num_edges not in sample:
                π[i] = 0
            else:
                π[i] = sample[i+2*num_edges]
            
            if i == src_node:
                π[i] = 1
            elif i == tgt_node:
                π[i] = 0
        
        return x, γ, π
    
    # compute the objective, \sum u_e * (1-x_e) * gamma_e, we want to minimize this
    def compute_objective(di_g, x, γ):
        edge_list = sorted(di_g.edges(), key=lambda element: (element[0], element[1]))
        di_g_copy = di_g.copy()
        edge_counter = 0
        for (u,v) in edge_list:
            if x[edge_counter] == 1:
                di_g_copy.remove_edge(u,v)
            edge_counter += 1

        flow_value, flow_dict = nx.maximum_flow(di_g_copy, src_node, tgt_node, capacity='weight')
        return flow_value
        # edge_counter = 0
        # obj = 0
        # for (u,v) in di_g.edges():
        #     obj += di_g[u][v]['weight'] * (1 - x[edge_counter]) * γ[edge_counter]
        #     edge_counter += 1
        # return obj

    # compute the dual constraint pi_u * (1 - pi_v) * (1 - gamma_e), this value should be 0
    def compute_dual_constraint(di_g, π, γ):
        edge_list = sorted(di_g.edges(), key=lambda element: (element[0], element[1]))
        constraint = 0
        edge_counter = 0
        for (u,v) in edge_list:
            constraint += π[u]*(1-π[v])*(1-γ[edge_counter])
            # if π[u]*(1-π[v])*(1-γ[edge_counter]) != 0:
            #     print(u,v, edge_counter)
            #     print(π[u], π[v], γ[edge_counter])
                
            edge_counter += 1
        return constraint

    # edge_list = sorted(di_g.edges(), key=lambda element: (element[0], element[1]))
    finished = False 
    best_obj = np.inf
    best_sol = []
    # previous_iteration_feasible = False
    list_of_λs = []
    num_of_iterations_without_improvement = 0
    
    while not finished:
        curr_λ = round((λ_min + λ_max) / 2, 2)
        # curr_λ = 28.0
        list_of_λs.append(curr_λ)

        if len(list_of_λs) > 5:
            list_of_λs.pop(0)

        print(f'current lambda is {curr_λ}')
        if os.path.isfile(f"./qubos/{name}_{curr_λ}.qubo") == False:
            subprocess.run(['julia','nip_cubic.jl',name, str(curr_λ), str(B)], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

        
        num_of_samples_satisfy_cardinality_constraint = 0

        if solver == 'sa':
            f = open(f"./qubos/{name}_{curr_λ}.qubo", 'r')
            lines = f.readlines()
            f.close()
            os.remove(f"./qubos/{name}_{curr_λ}.qubo")

            h = {}
            J = {}
            
            for line in lines:
                if line.startswith('c scale'):
                    words = line.split()
                    scale = float(words[-1])
                    continue
                elif line.startswith('c offset'):
                    words = line.split()
                    offset = float(words[-1])
                    continue
                elif line.startswith('c') or line.startswith('p'):
                    continue

                words = line.split()
                src = int(words[0])
                tgt = int(words[1])
                weight = float(words[2])

                if src == tgt:
                    h[src] = weight
                else:
                    J[(src, tgt)] = weight
            
            bqm = dimod.BinaryQuadraticModel(h, J, offset, dimod.BINARY)
            sampler = neal.SimulatedAnnealingSampler()
            sampleset = sampler.sample(bqm, num_reads=2500)
            # curr_best_sample = sampleset.first.sample

            records = sampleset.record
            records = sorted(records, key=lambda x:x[1])
            variable_labels = sampleset.variables
            best_samples = []
            for k in range(3):
                curr_sample = records[k][0]
                currs_sample_dict = {}
                for m in range(len(variable_labels)):
                    currs_sample_dict[variable_labels[m]] = curr_sample[m]
                
                best_samples.append(currs_sample_dict)
            
            for k in range(100):
                curr_sample = records[k][0]
                currs_sample_dict = {}
                for m in range(len(variable_labels)):
                    currs_sample_dict[variable_labels[m]] = curr_sample[m]
                x, γ, π = decompose_dwave_sample(currs_sample_dict)
                if sum(x) <= B:
                    num_of_samples_satisfy_cardinality_constraint += 1

            best_energies = [records[0][1], records[1][1], records[2][1]]

            # Count number of qubits used in D-Wave after minor embedding
            # pegasus = dnx.pegasus_graph(16)
            # label_pairs = J.keys()
            # embedding = minorminer.find_embedding(label_pairs, pegasus)
            # plt.figure(figsize=(32, 32))
            # dnx.draw_pegasus_embedding(pegasus, embedding,node_size=1)
            # plt.savefig('pegasus_embedding.png')
            # total_qubit_used = 0
            # for node in embedding:
            #     total_qubit_used += len(embedding[node])

        elif solver == 'qci':
            curr_best_sample = solve_qubo_via_qci.solve_qubo(f"./qubos/{name}_{curr_λ}.qubo", di_g)

        else:
            print(f"Unsupported solver: {solver}")
            exit(1)

        
        best_sol_interdicted_edge = []
        best_energy = np.inf
        for ite in range(len(best_samples)): 
            print(f'Sample {ite+1}:')
            curr_best_sample = best_samples[ite]
            curr_best_energy = best_energies[ite]

            x, γ, π = decompose_dwave_sample(curr_best_sample)
            print(f"Best energy found: {curr_best_energy}")

            num_interdicted_edge = sum(x)
            edge_list = sorted(di_g.edges(), key=lambda element: (element[0], element[1]))
            interdicted_edges = []
            for i in range(len(x)):
                if x[i] == 1:
                    interdicted_edges.append(edge_list[i])
        
        
            curr_obj = compute_objective(di_g, x, γ)
            print(f'Number of interdicted edge is {num_interdicted_edge}, penalty is {curr_λ * (num_interdicted_edge - B)}')
            print(f'Interdicted edges are: {interdicted_edges}')
            print(f'Objective is {curr_obj}')
            if compute_dual_constraint(di_g, π, γ) != 0:
                print("Dual constraint is non-zero, check your QUBO!")
                # exit(1)
            print()

            interdicted_edges_improved, objective_improved = improve_dwave_solution(di_g, curr_best_sample, src_node, tgt_node, B)
            print(f'Interdicted edges are greedy improvement: {interdicted_edges_improved}')
            print(f'Objective are greedy improvement is {objective_improved}')
            print('----------------------------')

            if objective_improved < best_energy:
                best_energy = objective_improved
                best_sol_interdicted_edge = interdicted_edges_improved

        # print(f'Dual Constraint is {compute_dual_constraint(di_g, π, γ)}')
        # if num_interdicted_edge <= B: # we can decrease the lambda and see if we get better obj
        #     λ_max = curr_λ #discard the right half of the lambda interval
        #     if previous_iteration_feasible == False:
        #         previous_iteration_feasible = True
        #         best_obj = curr_obj
        #         best_sol = (x, γ, π)
        #     else: # the previous iteration already has a feasible solution, we need to check if we can improve it further
        #         if curr_obj >= best_obj:
        #             finished = True # we return the previous feasible solution
        #             continue
        #         else:
        #             # keep iterating until we cannot improve the solution further
        #             best_obj = curr_obj
        #             best_sol = (x, γ, π)
        # else:
        #     λ_min = curr_λ #discard the left half of the lambda interval
        #     if previous_iteration_feasible == True:
        #         previous_iteration_feasible = False
        #         continue
        #     if best_obj < np.inf and previous_iteration_feasible == False:
        #         break

        if num_of_samples_satisfy_cardinality_constraint > 50: # we can decrease the lambda and see if we get better obj
            λ_max = curr_λ #discard the right half of the lambda interval
            # λ_max *= 0.8
            if curr_obj >= best_obj:
                num_of_iterations_without_improvement += 1
            else:
                num_of_iterations_without_improvement = 0 # reset counter
                best_obj = curr_obj
        else:
            num_of_iterations_without_improvement = 0
            λ_min = curr_λ #discard the left half of the lambda interval
            # λ_min *= 1.2
        
        if len(list_of_λs) == 5 and np.std(list_of_λs) < 0.1:
            finished = True
        
        if num_of_iterations_without_improvement >= 5:
            finished = True

        # num_interdicted_edge = len(best_sol_interdicted_edge)
        # if num_interdicted_edge <= B: # we can decrease the lambda and see if we get better obj
        #     # λ_max = curr_λ #discard the right half of the lambda interval
        #     λ_max *= 0.9
        #     if curr_obj >= best_obj:
        #         num_of_iterations_without_improvement += 1
        #     else:
        #         num_of_iterations_without_improvement = 0 # reset counter
        #         best_obj = curr_obj
        # else:
        #     num_of_iterations_without_improvement = 0
        #     # λ_min = curr_λ #discard the left half of the lambda interval
        #     λ_min *= 1.1
        
        # if len(list_of_λs) == 5 and np.std(list_of_λs) < 0.1:
        #     finished = True

    print('------------------------------------')
    print(f'Best OBJ is {best_obj}')
    print('------------------------------------')

def solve_nip_qubo_repair_once_end(name, di_g, λ_min, λ_max, src_node, tgt_node, B=2, solver='sa'):
    # UNSUPPORTED (see issue #5): this path shells out to `julia nip_cubic.jl`,
    # which is not included in this repository, so it will fail with a
    # confusing "no such file" error if run as-is. Left in place for
    # reference. Prefer nip_to_qubo() + qubo_verify_parameters() (used in
    # main()), which builds the QUBO directly via PyQUBO instead of Julia.
    # Also note: its call below to improve_dwave_solution() passes a raw
    # sample dict, which no longer matches that function's signature (it
    # now takes an already-decoded x array -- see improve_dwave_solution's
    # docstring); update that call too if this path is ever revived.
    raise NotImplementedError(
        "solve_nip_qubo_repair_once_end() depends on the missing nip_cubic.jl script (see issue #5) "
        "and is currently unsupported. Use nip_to_qubo() + qubo_verify_parameters() instead."
    )
    # decompose qubo samples to variables in our integer program, note: the order of edges is VERY important
    def decompose_dwave_sample(sample):
        num_edges = len(di_g.edges())
        num_nodes = len(di_g.nodes())
        x = np.zeros(num_edges, dtype=int)
        γ = np.zeros(num_edges, dtype=int)
        π = np.zeros(num_nodes, dtype=int)

        for i in range(num_edges):
            if i not in sample:
                x[i] = 0
            else:
                x[i] = sample[i]

            if i+num_edges not in sample:
                # print(i)
                γ[i] = 0
            else:
                γ[i] = sample[i+num_edges]

        for i in range(num_nodes):
            if i+2*num_edges not in sample:
                π[i] = 0
            else:
                π[i] = sample[i+2*num_edges]
            
            if i == src_node:
                π[i] = 1
            elif i == tgt_node:
                π[i] = 0
        
        return x, γ, π
    
    # compute the objective, \sum u_e * (1-x_e) * gamma_e, we want to minimize this
    def compute_objective(di_g, x, γ):
        edge_list = sorted(di_g.edges(), key=lambda element: (element[0], element[1]))
        di_g_copy = di_g.copy()
        edge_counter = 0
        for (u,v) in edge_list:
            if x[edge_counter] == 1:
                di_g_copy.remove_edge(u,v)
            edge_counter += 1

        flow_value, flow_dict = nx.maximum_flow(di_g_copy, src_node, tgt_node, capacity='weight')
        return flow_value
        # edge_counter = 0
        # obj = 0
        # for (u,v) in di_g.edges():
        #     obj += di_g[u][v]['weight'] * (1 - x[edge_counter]) * γ[edge_counter]
        #     edge_counter += 1
        # return obj

    # compute the dual constraint pi_u * (1 - pi_v) * (1 - gamma_e), this value should be 0
    def compute_dual_constraint(di_g, π, γ):
        edge_list = sorted(di_g.edges(), key=lambda element: (element[0], element[1]))
        constraint = 0
        edge_counter = 0
        for (u,v) in edge_list:
            constraint += π[u]*(1-π[v])*(1-γ[edge_counter])
            # if π[u]*(1-π[v])*(1-γ[edge_counter]) != 0:
            #     print(u,v, edge_counter)
            #     print(π[u], π[v], γ[edge_counter])
                
            edge_counter += 1
        return constraint

    # edge_list = sorted(di_g.edges(), key=lambda element: (element[0], element[1]))
    finished = False 
    best_obj = np.inf
    best_sol_records = []
    # previous_iteration_feasible = False
    list_of_λs = []
    num_of_iterations_without_improvement = 0
    
    while not finished:
        curr_λ = round((λ_min + λ_max) / 2, 2)
        # curr_λ = 28.0
        list_of_λs.append(curr_λ)

        if len(list_of_λs) > 5:
            list_of_λs.pop(0)

        print(f'current lambda is {curr_λ}')
        if os.path.isfile(f"./qubos/{name}_{curr_λ}.qubo") == False:
            subprocess.run(['julia','nip_cubic.jl',name, str(curr_λ), str(B)], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

        
        num_of_samples_satisfy_cardinality_constraint = 0

        if solver == 'sa':
            f = open(f"./qubos/{name}_{curr_λ}.qubo", 'r')
            lines = f.readlines()
            f.close()
            os.remove(f"./qubos/{name}_{curr_λ}.qubo")

            h = {}
            J = {}
            
            for line in lines:
                if line.startswith('c scale'):
                    words = line.split()
                    scale = float(words[-1])
                    continue
                elif line.startswith('c offset'):
                    words = line.split()
                    offset = float(words[-1])
                    continue
                elif line.startswith('c') or line.startswith('p'):
                    continue

                words = line.split()
                src = int(words[0])
                tgt = int(words[1])
                weight = float(words[2])

                if src == tgt:
                    h[src] = weight
                else:
                    J[(src, tgt)] = weight
            
            bqm = dimod.BinaryQuadraticModel(h, J, offset, dimod.BINARY)
            sampler = neal.SimulatedAnnealingSampler()
            sampleset = sampler.sample(bqm, num_reads=2500)
            curr_best_sample = sampleset.first.sample

            x, γ, π = decompose_dwave_sample(curr_best_sample)
            curr_obj = compute_objective(di_g, x, γ)

            records = sampleset.record
            records = sorted(records, key=lambda x:x[1])
            variable_labels = sampleset.variables
            # best_samples = []
            # for k in range(3):
            #     curr_sample = records[k][0]
            #     currs_sample_dict = {}
            #     for m in range(len(variable_labels)):
            #         currs_sample_dict[variable_labels[m]] = curr_sample[m]
                
            #     best_samples.append(currs_sample_dict)
            # best_energies = [records[0][1], records[1][1], records[2][1]]
            
            for k in range(100):
                curr_sample = records[k][0]
                currs_sample_dict = {}
                for m in range(len(variable_labels)):
                    currs_sample_dict[variable_labels[m]] = curr_sample[m]
                x, γ, π = decompose_dwave_sample(currs_sample_dict)
                if sum(x) <= B:
                    num_of_samples_satisfy_cardinality_constraint += 1

        elif solver == 'qci':
            curr_best_sample = solve_qubo_via_qci.solve_qubo(f"./qubos/{name}_{curr_λ}.qubo", di_g)

        else:
            print(f"Unsupported solver: {solver}")
            exit(1)

        if num_of_samples_satisfy_cardinality_constraint > 50: # we can decrease the lambda and see if we get better obj
            λ_max = curr_λ #discard the right half of the lambda interval
            # λ_max *= 0.8
            if curr_obj >= best_obj:
                num_of_iterations_without_improvement += 1
            else:
                num_of_iterations_without_improvement = 0 # reset counter
                best_obj = curr_obj
                best_sol_records = records
        else:
            num_of_iterations_without_improvement = 0
            λ_min = curr_λ #discard the left half of the lambda interval
            # λ_min *= 1.2
        
        if len(list_of_λs) == 5 and np.std(list_of_λs) < 0.1:
            finished = True
        
        if num_of_iterations_without_improvement >= 5:
            finished = True

    edge_list = sorted(di_g.edges(), key=lambda element: (element[0], element[1]))
    interdicted_edge_dict = {}

    for k in range(100):
        curr_sample = best_sol_records[k][0]
        currs_sample_dict = {}
        for m in range(len(variable_labels)):
            currs_sample_dict[variable_labels[m]] = curr_sample[m]
        x, γ, π = decompose_dwave_sample(currs_sample_dict)
        for i in range(len(x)):
            if x[i] == 1:
                if edge_list[i] not in interdicted_edge_dict:
                    interdicted_edge_dict[edge_list[i]] = 1
                else:
                    interdicted_edge_dict[edge_list[i]] += 1

    interdicted_edge_dict = dict(sorted(interdicted_edge_dict.items(), key=lambda item: item[1]))
    print(list(interdicted_edge_dict.items())[0:5])

    best_samples = []
    best_energies = []

    for k in range(10):
        curr_sample = best_sol_records[k][0]
        currs_sample_dict = {}
        for m in range(len(variable_labels)):
            currs_sample_dict[variable_labels[m]] = curr_sample[m]
        
        best_samples.append(currs_sample_dict)
        best_energies.append(best_sol_records[k][1])


    best_sol_interdicted_edge = []
    best_energy = np.inf
    for ite in range(len(best_samples)): 
        print(f'Sample {ite+1}:')
        curr_best_sample = best_samples[ite]
        curr_best_energy = best_energies[ite]
        x, γ, π = decompose_dwave_sample(curr_best_sample)
        print(f"Best energy found: {curr_best_energy}")

        num_interdicted_edge = sum(x)
        interdicted_edges = []
        for i in range(len(x)):
            if x[i] == 1:
                interdicted_edges.append(edge_list[i])
    
    
        curr_obj = compute_objective(di_g, x, γ)
        print(f'Number of interdicted edge is {num_interdicted_edge}, penalty is {curr_λ * (num_interdicted_edge - B)}')
        print(f'Interdicted edges are: {interdicted_edges}')
        print(f'Objective is {curr_obj}')
        if compute_dual_constraint(di_g, π, γ) != 0:
            print("Dual constraint is non-zero, check your QUBO!")
            # exit(1)
        print()

        interdicted_edges_improved, objective_improved = improve_dwave_solution(di_g, curr_best_sample, src_node, tgt_node, B)
        print(f'Interdicted edges are greedy improvement: {interdicted_edges_improved}')
        print(f'Objective are greedy improvement is {objective_improved}')
        print('----------------------------')

        if objective_improved < best_energy:
            best_energy = objective_improved
            best_sol_interdicted_edge = interdicted_edges_improved
    
    print(f'Best objective: {best_energy}')
    print(f'Best set of interdicted edges: {best_sol_interdicted_edge}')

    # print('------------------------------------')
    # print(f'Best OBJ is {best_obj}')
    # print('------------------------------------')

def nip_to_qubo(B, di_g, src_node, tgt_node, cardinality_penalty_coeff, dual_penalty_coeff,
                interdictable=None, *, budget_penalty='linear'):
    """
    Build the NIP as a BQM: x_i (interdict), gamma_i (arc in the cut) and
    w_i (the auxiliary that quadratises the cut constraint) for arc i of
    sorted(di_g.edges()), and pi_v (source side of the cut) for every node
    other than src_node/tgt_node.

    `interdictable` (issue #14) restricts which arcs may be interdicted; by
    default every arc may be, and the model is the one this function has
    always built. An arc left out gets no variables at all: with x_a fixed at
    0 its cut contribution u_a * pi_u * (1 - pi_v) is already quadratic, so
    it needs neither gamma_a nor the dual penalty that keeps gamma_a honest.
    That is what makes a decomposition piece's QUBO smaller than the whole
    graph's -- only the piece's own arcs carry the three variables per arc --
    while leaving its ground state the piece's restricted optimum. The
    x_i/gamma_i/w_i names of the arcs that remain keep their index in the
    full sorted edge list, so a sample decodes the same way either way.

    `budget_penalty='linear'` preserves the Lagrangian term λ(Σx-B).
    The opt-in 'squared' form uses λ(Σx-B)² and adds a clique among the
    interdiction variables. It enforces exactly B, not all assignments with
    at most B. See certified_penalties.certified_squared_qubo for validated
    closed-form coefficients; β > λ alone is not its safety condition.
    """
    if budget_penalty not in ('linear', 'squared'):
        raise ValueError("budget_penalty must be 'linear' or 'squared'")
    num_nodes = len(di_g.nodes())
    num_edges = len(di_g.edges())

    var_x = []
    var_gamma = []
    var_pi = []
    var_w = []

    for i in range(num_edges):
        var_x.append(Binary(f'x_{i}'))

    for i in range(num_edges):
        var_gamma.append(Binary(f'gamma_{i}'))
        
    for i in range(num_nodes):
        var_pi.append(Binary(f'pi_{i}'))

    for i in range(num_edges):
        var_w.append(Binary(f'w_{i}'))
    
    
    edge_list = sorted(di_g.edges(), key=lambda element: (element[0], element[1]))

    if interdictable is None:
        interdictable = set(edge_list)
    else:
        interdictable = set(interdictable)
        unknown = interdictable - set(edge_list)
        if unknown:
            raise ValueError(f"interdictable arcs not in the graph: {sorted(unknown)}")

    mismatch = sum(var_x[i] for i in range(num_edges)
                   if edge_list[i] in interdictable) - B
    obj = cardinality_penalty_coeff * (
        mismatch if budget_penalty == 'linear' else mismatch ** 2)

    for i in range(len(edge_list)):
        (u,v) = edge_list[i]

        temp_pi_u = var_pi[u]
        temp_pi_v = var_pi[v]

        if u == src_node:
            temp_pi_u = 1
        elif u == tgt_node:
            temp_pi_u = 0
        
        if v == src_node:
            temp_pi_v = 1
        elif v == tgt_node:
            temp_pi_v = 0
        
        if (u, v) not in interdictable:
            # the capacity counts exactly when the arc crosses the cut
            obj += di_g[u][v]['weight'] * temp_pi_u * (1 - temp_pi_v)
            continue

        obj += di_g[u][v]['weight'] * (1 - var_x[i]) * var_gamma[i]
        obj += dual_penalty_coeff * (temp_pi_u - temp_pi_u * temp_pi_v - temp_pi_u * var_gamma[i] + var_w[i] * (temp_pi_u + temp_pi_v + var_gamma[i] - 1) + (temp_pi_u * temp_pi_v + temp_pi_u * var_gamma[i] + temp_pi_v * var_gamma[i]) - (temp_pi_u + temp_pi_v + var_gamma[i]))

    if isinstance(obj, Real):
        return dimod.BinaryQuadraticModel({}, {}, float(obj), dimod.BINARY)
    model = obj.compile()
    bqm = model.to_bqm()
    return bqm

def qubo_verify_parameters(name, di_g, curr_λ, src_node, tgt_node, B=2, solver='sa', seed=None,
                           *, qci_options=None, qaoa_options=None):
    """
    Build the QUBO for `di_g` at penalty coefficients (curr_λ, curr_λ+1),
    sample it with `solver` ('sa' = dwave-neal, 'qa' = D-Wave QPU,
    'qci' = Dirac-3 binary integer mode, 'qaoa' = Aer or IBM Runtime), and
    report the best solutions found.

    Returns a dict for all supported solver paths:

        best_energy             lowest QUBO energy in the sampleset
        best_obj_before_greedy  lowest max-flow objective among the 20
                                best samples that already respect the
                                budget, or float('inf') if none of them do
        best_obj_after_greedy   lowest max-flow objective after
                                improve_dwave_solution() repairs each
                                sample to exactly B interdicted edges
        interdicted_edges       the edge set achieving best_obj_after_greedy
        sample_time_sec         wall time of the sampler call alone
        postprocess_time_sec    wall time to decode, evaluate and repair the
                                selected samples, including raw diagnostics
        raw_feasible_count      budget-feasible records among the <=20
                                lowest-energy raw sampler records
        raw_samples_examined    denominator for raw_feasible_count
        raw_samples             those records' energies, occurrences, cuts,
                                surviving flows and budget-feasibility flags
        pre_greedy_feasible_count, pre_greedy_samples_examined, pre_greedy_samples
                                same diagnostics for the pool passed to the
                                interdiction greedy repair (after classical
                                steepest descent for QA, preserving each
                                originating raw record's num_occurrences
                                without aggregating identical descended
                                minima; identical to raw for SA/QCI/QAOA)
        sampler_info            QCI job ID, device, SDK version and rounded
                                billable device usage; QAOA run metadata;
                                empty for SA/QA

    Counts refer to SampleSet records, not occurrence-weighted reads or unique
    bitstrings. Feasibility here means sum(x) <= B only, not QUBO dual feasibility.
    Short SampleSets use every available record; an empty set raises ValueError.

    ``seed`` seeds SA and QAOA (ignored for 'qa'/'qci'); ``seed=None`` leaves
    SA unseeded and defaults to 0 for QAOA.
    ``qci_options`` is passed to solve_bqm_qci; that path submits one hardware
    job through the separate SDK environment. Its sampler time includes worker
    startup, authentication, upload, queue and result retrieval.
    ``qaoa_options`` configures solve_bqm_qaoa (do not include ``'seed'``; use
    the ``seed`` argument instead). With engine='ibm', options configure
    qaoa_ibm.solve_bqm_ibm instead and ``seed`` seeds transpilation (and local
    simulation), not physical measurements. Sampler time includes framework
    import, circuit construction and shots; Aer also trains angles, while IBM
    uses supplied fixed angles and includes submission/queue/results.
    Neither time includes building the QUBO, matching Gurobi's Runtime,
    which excludes building the model.

    It used to only print these; run_benchmark.py needs them as values to
    fill the SA_*/QA_* columns of the results CSV (issue #6). The prints
    are kept so the existing main() output is unchanged.
    """
    # decompose qubo samples to variables in our integer program, note: the order of edges is VERY important
    def decompose_dwave_sample(sample):
        num_edges = len(di_g.edges())
        num_nodes = len(di_g.nodes())
        x = np.zeros(num_edges, dtype=int)
        γ = np.zeros(num_edges, dtype=int)
        π = np.zeros(num_nodes, dtype=int)

        for i in range(num_edges):
            x[i] = sample[f'x_{i}']
            γ[i] = sample[f'gamma_{i}']

        for i in range(num_nodes):
            if i == src_node:
                π[i] = 1
            elif i == tgt_node:
                π[i] = 0
            else:
                π[i] = sample[f'pi_{i}']

        return x, γ, π
    
    def compute_objective_maxflow(di_g, src_node, tgt_node, interdicted_edges):
        di_g_copy = di_g.copy()
        for (u,v) in interdicted_edges:
            di_g_copy.remove_edge(u,v)

        flow_value, flow_dict = nx.maximum_flow(di_g_copy, src_node, tgt_node, capacity='weight')
        return flow_value
    
    # compute the objective, \sum u_e * (1-x_e) * gamma_e, we want to minimize this
    def compute_objective(di_g, x, γ):
        edge_list = sorted(di_g.edges(), key=lambda element: (element[0], element[1]))
        di_g_copy = di_g.copy()
        edge_counter = 0
        for (u,v) in edge_list:
            if x[edge_counter] == 1:
                di_g_copy.remove_edge(u,v)
            edge_counter += 1

        flow_value, flow_dict = nx.maximum_flow(di_g_copy, src_node, tgt_node, capacity='weight')
        return flow_value
        # edge_counter = 0
        # obj = 0
        # for (u,v) in di_g.edges():
        #     obj += di_g[u][v]['weight'] * (1 - x[edge_counter]) * γ[edge_counter]
        #     edge_counter += 1
        # return obj

    # compute the dual constraint pi_u * (1 - pi_v) * (1 - gamma_e), this value should be 0
    def compute_dual_constraint(di_g, π, γ):
        edge_list = sorted(di_g.edges(), key=lambda element: (element[0], element[1]))
        constraint = 0
        edge_counter = 0
        for (u,v) in edge_list:
            constraint += π[u]*(1-π[v])*(1-γ[edge_counter])
            # if π[u]*(1-π[v])*(1-γ[edge_counter]) != 0:
            #     print(u,v, edge_counter)
            #     print(π[u], π[v], γ[edge_counter])
                
            edge_counter += 1
        return constraint

    print(f'current lambda is {curr_λ}\n')
    # if os.path.isfile(f"./qubos/{name}_{curr_λ}.qubo") == False:
    #     subprocess.run(['julia','nip_cubic.jl',name, str(curr_λ), str(B)], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

    
    if solver in ('sa', 'qa', 'qci', 'qaoa'):
        bqm = nip_to_qubo(B, di_g, src_node, tgt_node, curr_λ, curr_λ+1)
        sample_start = time.perf_counter()
        if solver == 'qci':
            from solve_qubo_via_qci import solve_bqm_qci
            sampleset = raw_sampleset = solve_bqm_qci(bqm, **(qci_options or {}))
        elif solver == 'qaoa':
            options = dict(qaoa_options or {})
            if 'seed' in options or 'seed_transpiler' in options:
                raise ValueError(
                    "pass QAOA seed via the 'seed' argument, not inside qaoa_options")
            engine = options.pop('engine', 'aer')
            if engine == 'ibm':
                if options.pop('resume', False):
                    from qaoa_ibm import retrieve_bqm_ibm
                    sampleset = raw_sampleset = retrieve_bqm_ibm(bqm, **options)
                else:
                    from qaoa_ibm import solve_bqm_ibm
                    sampleset = raw_sampleset = solve_bqm_ibm(
                        bqm, seed_transpiler=0 if seed is None else seed, **options)
            elif engine == 'aer':
                from solve_qubo_via_qaoa import solve_bqm_qaoa
                sampleset = raw_sampleset = solve_bqm_qaoa(
                    bqm, seed=0 if seed is None else seed, **options)
            else:
                raise ValueError(f'unknown QAOA engine {engine!r}')
        else:
            sampleset, raw_sampleset = solve_qubo_via_dwave.solve_bqm_dwave(
                bqm, solver, seed=seed, return_raw=True)
        sample_time_sec = time.perf_counter() - sample_start
        postprocess_start = time.perf_counter()
        def select_records(sample_set):
            if not len(sample_set):
                raise ValueError('sampler returned an empty SampleSet')
            # Stable energy order preserves the historical tie behavior.
            return [(dict(zip(sample_set.variables, record.sample)),
                     float(record.energy), int(record.num_occurrences))
                    for record in sorted(sample_set.record,
                                         key=lambda record: record.energy)[:20]]

        selected = select_records(sampleset)
        raw_selected = (selected if raw_sampleset is sampleset
                        else select_records(raw_sampleset))
        best_samples = [sample for sample, _, _ in selected]
        best_energies = [energy for _, energy, _ in selected]
        edge_list = sorted(di_g.edges(), key=lambda element: (element[0], element[1]))

        def diagnostic(rank, energy, occurrences, edges, flow):
            return {'rank': rank, 'energy': energy, 'num_occurrences': occurrences,
                    'interdicted_edges': edges, 'flow': flow,
                    'budget_feasible': len(edges) <= B}

        pre_greedy_records = []

        best_sol_interdicted_edge = []
        best_sol_after_greedy = np.inf
        best_sol_before_greedy = np.inf

        for ite in range(len(best_samples)):
            print(f'Sample {ite+1}:')
            curr_best_sample = best_samples[ite]
            curr_energy = best_energies[ite]
            x, γ, π = decompose_dwave_sample(curr_best_sample)
            print(f"Energy for current sample: {curr_energy}")

            num_interdicted_edge = sum(x)
            interdicted_edges = []
            for i in range(len(x)):
                if x[i] == 1:
                    interdicted_edges.append(edge_list[i])

            curr_obj = compute_objective(di_g, x, γ)

            pre_greedy_records.append(diagnostic(
                ite + 1, curr_energy, selected[ite][2], interdicted_edges, curr_obj))

            if curr_obj < best_sol_before_greedy and num_interdicted_edge <= B:
                best_sol_before_greedy = curr_obj

            print(f'Number of interdicted edge is {num_interdicted_edge}, penalty is {curr_λ * (num_interdicted_edge - B)}')
            print(f'Interdicted edges are: {interdicted_edges}')
            print(f'Objective is {curr_obj}')
            print()

            interdicted_edges_improved, objective_improved = improve_dwave_solution(di_g, x, src_node, tgt_node, B)
            print(f'Interdicted edges are greedy improvement: {interdicted_edges_improved}')
            print(f'Objective after greedy improvement is {objective_improved}')
            print('----------------------------')

            if objective_improved < best_sol_after_greedy:
                best_sol_after_greedy = objective_improved
                best_sol_interdicted_edge = interdicted_edges_improved

        if raw_sampleset is sampleset:
            raw_records = pre_greedy_records
        else:
            raw_records = []
            for rank, (sample, energy, occurrences) in enumerate(raw_selected, 1):
                edges = [edge for i, edge in enumerate(edge_list) if sample[f'x_{i}'] == 1]
                flow = compute_objective_maxflow(di_g, src_node, tgt_node, edges)
                raw_records.append(diagnostic(rank, energy, occurrences, edges, flow))

        postprocess_time_sec = time.perf_counter() - postprocess_start
        print(f'Best energy: {best_energies[0]}')
        print(f'Best objective before greedy improvement: {best_sol_before_greedy}')
        print(f'Best objective after greedy improvement: {best_sol_after_greedy}')
        print(f'Best set of interdicted edges: {best_sol_interdicted_edge}')

        return {
            'best_energy': best_energies[0],
            'best_obj_before_greedy': best_sol_before_greedy,
            'best_obj_after_greedy': best_sol_after_greedy,
            'interdicted_edges': best_sol_interdicted_edge,
            'sample_time_sec': sample_time_sec,
            'postprocess_time_sec': postprocess_time_sec,
            'raw_feasible_count': sum(record['budget_feasible'] for record in raw_records),
            'raw_samples_examined': len(raw_records),
            'raw_samples': raw_records,
            'pre_greedy_feasible_count': sum(record['budget_feasible'] for record in pre_greedy_records),
            'pre_greedy_samples_examined': len(pre_greedy_records),
            'pre_greedy_samples': pre_greedy_records,
            'sampler_info': dict(sampleset.info) if solver in ('qci', 'qaoa') else {},
        }

    else:
        print(f"Unsupported solver: {solver}")
        exit(1)

def main():
    graph_type = 'planar'
    

    if graph_type == 'erdos':
        # Create random Erdos-Renyi graph
        graph_name = 90
        p = 0.1
        if os.path.isfile(f'./testcases/{graph_name}_{p}.erdosflow') == False:
            create_random_erdos_renyi_graphs(graph_name, p)
            di_g,src_node,tgt_node = read_flow_file(f'./testcases/{graph_name}_{p}.erdosflow')
        else:
            di_g,src_node,tgt_node = read_flow_file(f'./testcases/{graph_name}_{p}.erdosflow')
    elif graph_type == 'planar':
        graph_name = 50
        if os.path.isfile(f'./testcases/{graph_name}.planarflow') == False:
            leda_to_flow_file(graph_name)
            di_g,src_node,tgt_node = read_flow_file(f'./testcases/{graph_name}.planarflow')
        else:
            di_g,src_node,tgt_node = read_flow_file(f'./testcases/{graph_name}.planarflow')

    elif graph_type == '3d_nn':
        graph_name = 100
        k = 6
        if os.path.isfile(f'./testcases/{graph_name}_{k}.2dnnflow') == False:
            create_random_nn_graphs(graph_name, k, 42)
            di_g,src_node,tgt_node = read_flow_file(f'./testcases/{graph_name}_{k}.2dnnflow')
        else:
            di_g,src_node,tgt_node = read_flow_file(f'./testcases/{graph_name}_{k}.2dnnflow')

    B = 12
    print(f'This graph has {len(di_g.nodes())} nodes and {len(di_g.edges())} edges')

    # solve NIP exactly via Gurobi
    solve_nip_gurobi(di_g, src_node, tgt_node, B)

    # solve NIP by first converting it to QUBO, then simulated annealing (dwave-neal)
    λ_max = max(dict(di_g.edges).items(), key=lambda x: x[1]['weight'])[1]['weight']
    λ_min = min(dict(di_g.edges).items(), key=lambda x: x[1]['weight'])[1]['weight']

    # solve NIP via iterative approach using Gurobi
    solve_nip_gurobi_relaxation(di_g, src_node, tgt_node, B, λ_min, λ_max)

    # Verify lambda_1 and lambda_2 using Gurobi 
    test_lambda =36.0
    gurobi_verify_parameters(di_g, src_node, tgt_node, B, test_lambda, test_lambda + 1)
    qubo_verify_parameters(str(graph_name), di_g, test_lambda, src_node, tgt_node, B, solver='sa')

    # solve NIP via iterative approach using QUBO solvers, e.g., neal, qci
    # solve_nip_qubo(graph_name, di_g, λ_min, λ_max, src_node, tgt_node, B)
    # solve_nip_qubo_repair_once_end(graph_name, di_g, λ_min, λ_max, src_node, tgt_node, B)

    flow_value, flow_dict = nx.maximum_flow(di_g, src_node, tgt_node, capacity='weight')
    print(flow_value)
    
if __name__ == "__main__":
    main()
