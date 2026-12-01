"""
Runs notebooks/analysis.ipynb's code cells and checks what its figures and
tables show against numbers computed independently from the raw CSVs, so the
notebook cannot silently drift from the data it describes.
"""
import json
import os
from unittest import mock

import matplotlib
import networkx as nx
import numpy as np
import pandas
import pytest

matplotlib.use('Agg')
# Import pyplot before Figure.savefig is stubbed: pyplot wraps it on import.
import matplotlib.pyplot  # noqa: E402,F401

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOK = os.path.join(REPO_ROOT, 'notebooks', 'analysis.ipynb')
RESULTS = os.path.join(REPO_ROOT, 'results')
SLIDE_CSV = os.path.join(RESULTS, 'slide_instances_sa.csv')
QAOA_CSV = os.path.join(RESULTS, 'qaoa_tiny.csv')
SAMPLE_CSV = os.path.join(RESULTS, 'sample_results_sa.csv')
SAVED_FIGURES = {'example_instances', 'problem_sizes', 'classical_gaps',
                 'time_vs_gap', 'qaoa_outcomes_depth', 'transfer_outcomes',
                 'mid_qaoa', 'decomposition', 'qaoa_sample_quality',
                 'lp_bounds', 'budget_curves', 'lp_gap'}


def read(name):
    return pandas.read_csv(os.path.join(RESULTS, name), comment='#')


@pytest.fixture(scope='module')
def run():
    """
    Execute every code cell in order, from the repo root, and return the
    resulting globals and the figure names saved. Needs no Jupyter kernel:
    IPython magics (``%...`` lines) are dropped, and Figure.savefig is
    stubbed so a test run does not rewrite the committed figures/.
    """
    with open(NOTEBOOK, encoding='utf-8') as handle:
        cells = json.load(handle)['cells']
    namespace = {}
    cwd = os.getcwd()
    os.chdir(REPO_ROOT)
    try:
        with mock.patch('matplotlib.figure.Figure.savefig') as savefig:
            for cell in cells:
                if cell['cell_type'] == 'code':
                    source = ''.join(cell['source']).splitlines()
                    code = '\n'.join(line for line in source
                                     if not line.lstrip().startswith('%'))
                    exec(code, namespace)
    finally:
        os.chdir(cwd)
    saved = {os.path.splitext(os.path.basename(str(call.args[0])))[0]
             for call in savefig.call_args_list}
    return namespace, saved


@pytest.fixture(scope='module')
def namespace(run):
    return run[0]


@pytest.fixture(scope='module')
def raw():
    return read('slide_instances_sa.csv')


@pytest.fixture(scope='module')
def legacy_tables(raw):
    """Keep regression coverage for diagnostic helpers removed from the main notebook."""
    import utils
    df = utils.load_results(SLIDE_CSV)
    qaoa = utils.load_qaoa_results(QAOA_CSV)
    return {
        'summary': utils.head_to_head_table(df),
        'cmp': utils.compare_with_slides(df),
        'qaoa': qaoa,
        'QAOA_TABLE_DEPTH': 3,
        'qaoa_table': utils.qaoa_vs_classical_table(
            qaoa, pandas.read_csv(SAMPLE_CSV, comment='#'), reps=3),
    }


# ── the notebook ────────────────────────────────────────────────────────────
def test_every_figure_is_saved_once(run):
    assert run[1] == SAVED_FIGURES


def test_no_figure_has_a_title(namespace):
    figures = {name: value for name, value in namespace.items()
               if isinstance(value, matplotlib.figure.Figure)}
    assert len(figures) == len(SAVED_FIGURES)
    for name, fig in figures.items():
        assert fig._suptitle is None or not fig._suptitle.get_text(), name
        for ax in fig.axes:
            for loc in ('left', 'center', 'right'):
                assert not ax.get_title(loc), (name, ax.get_title(loc))


@pytest.fixture(scope='module')
def notebook_text():
    """All markdown in the notebook, with runs of whitespace collapsed."""
    with open(NOTEBOOK, encoding='utf-8') as handle:
        cells = json.load(handle)['cells']
    text = ' '.join(''.join(cell['source']) for cell in cells
                    if cell['cell_type'] == 'markdown')
    return ' '.join(text.replace('*', '').split())


def test_numbers_in_the_text_match_the_data(notebook_text, raw):
    """
    The figures carry no titles, so the takeaways live in the notebook text;
    each number quoted there is recomputed here from the raw CSVs.
    """
    from math import comb
    import utils
    claims = []
    mid = read('mid_instances.csv')
    claims.append(f"{int(mid['cut_touches_st'].sum())} of the {len(mid)} mid-size cases")
    claims.append(f"all {len(mid)} mid-size cases")
    assert (mid['Greedy'] == mid['Opt_NIP']).all()
    share = mid.apply(lambda r: sum(comb(r.E, k) for k in range(r.B + 1)) / 2 ** r.E,
                      axis=1)
    claims.append(f"at most {share.max():.1%} on these cases, and at most "
                  f"{share[mid['qubits'] > 40].max():.3%} above 40 qubits")
    sizes = raw.drop_duplicates('instance')
    qubits = sizes['V'] - 2 + 3 * sizes['E']
    decomposition = read('decomposition_large.csv')
    fitted = decomposition[(decomposition['setting'] == 'fit156')
                           & decomposition['flow'].notna()]['instance'].nunique()
    claims.append(f"need {qubits.min():,}–{qubits.max():,} qubits")
    claims.append(f"brings {fitted} of the {len(sizes)} under 156")
    claims.append(f"Greedy is optimal in {(raw['Greedy'] == raw['Opt_NIP']).sum()} "
                  f"of {len(raw)} cases")
    sa = raw.dropna(subset=['SA_NIP_Greedy'])
    assert (sa['SA_NIP_Greedy'] < sa['Greedy']).sum() == 0
    claims.append(f"ties in {(sa['SA_NIP_Greedy'] == sa['Greedy']).sum()} of its "
                  f"{len(sa)} cases and does worse in {(sa['SA_NIP_Greedy'] > sa['Greedy']).sum()}")
    assert (raw['Random_Greedy'] == raw['Opt_NIP']).sum() == 0
    claims.append(f"Gurobi proves all {len(raw)} optima")
    found = raw.apply(utils.gurobi_time_to_optimum, axis=1)
    heuristic = pandas.concat([raw['Greedy_time_sec'], raw['Random_Greedy_time_sec'],
                               raw['SA_time_sec'] + raw['SA_repair_time_sec']]).dropna()
    claims.append(f"every optimum within {found.max():.2f} s")
    claims.append(f"fastest heuristic run takes {heuristic.min():.1f} s")
    assert (raw['Gurobi_time_sec'] - found).max() < 1e-3
    outcomes = read('qaoa_outcomes.csv')
    tiny = outcomes[outcomes['source'] == 'tiny'].groupby('reps')[['p_optimal', 'p_empty']].mean()
    claims.append(f"from {tiny.loc[0, 'p_optimal']:.2f} at the uniform start to "
                  f"{tiny.loc[3, 'p_optimal']:.2f} at p = 3")
    claims.append(f"grows from {tiny.loc[0, 'p_empty']:.2f} to {tiny.loc[3, 'p_empty']:.2f}")
    quality = read('qaoa_sample_quality.csv')
    best_ten = (quality[quality['measurements'] == 10]
                .groupby('reps')['expected_best_gap'].mean())
    claims.append(f"{best_ten.loc[0]:.0%} (uniform), {best_ten.loc[1]:.0%} (p = 1), "
                  f"{best_ten.loc[2]:.0%} (p = 2), and {best_ten.loc[3]:.0%} (p = 3)")
    transfer = outcomes[(outcomes['source'] == 'transfer') & (outcomes['reps'] == 2)]
    standard = transfer[transfer['method'].isin(['fixed', 'ibm', 'gat', 'optimized'])]
    per_method = standard.groupby('method')['p_optimal'].mean()
    claims.append(f"mean P(optimal) {per_method.min():.2f}–{per_method.max():.2f} at p = 2")
    claims.append(f"holds {transfer.loc[transfer['method'] == 'rws', 'p_empty'].mean():.0%} of it")
    qaoa_mid = read('qaoa_mid.csv')
    claims.append(f"at most {qaoa_mid.loc[qaoa_mid['qubits'] > 100, 'p_feasible'].max():.1%} "
                  "of shots stay within budget")
    claims.append(f"run up to {qaoa_mid.loc[qaoa_mid['angles'] == 'train', 'qubits'].max()} qubits")
    iterated = decomposition[(decomposition['mode'] == 'iterated') & decomposition['flow'].notna()]
    refined = iterated[iterated['rule'] == 'marginal+refine']
    claims.append(f"recovers the optimum in {(refined['flow'] == refined['optimum']).sum()} "
                  f"of the {len(refined)} cases")
    medians = (iterated[iterated['setting'] == 'fit156'].assign(
        gap=lambda d: d['flow'] / d['optimum'] - 1).groupby('rule')['gap'].median())
    assert medians.idxmin() == 'mincut'
    claims.append(f"(min-cut) leaves a median {medians.min():.0%} gap")
    import results_plots
    bounds = read('classical_bounds.csv')
    opt = bounds['Opt_NIP']
    lp_exact = (bounds['LP_lower_bound'] / opt - 1).abs() < 1e-9
    lagrangian_exact = (bounds['Lagrangian_lower_bound'] / opt - 1).abs() < 1e-9
    assert (lp_exact == lagrangian_exact).all()
    claims.append(f"The LP bound equals the optimum in {lp_exact.sum()} of the "
                  f"{len(bounds)} cases")
    assert (bounds['LP_Round_Repair'] == opt).all()
    lp_time = bounds['LP_time_sec'] + bounds['LP_repair_time_sec']
    claims.append(f"LP round + repair finds the optimal plan in all {len(bounds)} "
                  f"cases, with a median time of {lp_time.median():.3f} s")
    claims.append(f"Greedy is optimal in {(bounds['Greedy'] == opt).sum()} of the "
                  f"{len(bounds)} and takes a median "
                  f"{bounds['Greedy_time_sec'].median():.1f} s")
    short = bounds[~lp_exact]
    assert len(short) == 1
    case = short.iloc[0]
    # It is the one case section 2 skips for want of a valid penalty lambda.
    skipped = raw[raw['SA_NIP_Greedy'].isna()]
    assert list(zip(skipped['instance'], skipped['B'])) == [(case['instance'], case['B'])]
    claims.append(f"The one case where the bounds fall short is "
                  f"{results_plots.short_name(case['instance'])} with B = {case['B']}, "
                  "the case with no valid penalty λ in section 2")
    claims.append(f"the LP bound is {case['LP_lower_bound']:.2f} and the Lagrangian "
                  f"bound {case['Lagrangian_lower_bound']:.2f}, against an optimum of "
                  f"{case['Opt_NIP']:.0f} "
                  f"({1 - case['LP_lower_bound'] / case['Opt_NIP']:.1%} short)")
    cuts = {item['num_interdicted']
            for item in json.loads(case['Lagrangian_iterations'])}
    within = max(c for c in cuts if c <= case['B'])
    beyond = min(c for c in cuts if c > case['B'])
    claims.append(f"jumps from {within}-arc plans straight to {beyond}-arc plans")
    claims.append(f"leaves flow {case['Lagrangian_Feasible']:.0f}, a "
                  f"{case['Lagrangian_Feasible'] / case['Opt_NIP'] - 1:.0%} gap")
    import budget_curves
    import network_interdiction
    curves = read('budget_curves.csv')
    curves['wall'] = curves['wall'].map(json.loads)
    for row in bounds.itertuples():
        envelope = curves[curves['instance'] == row.instance].set_index('k')['envelope']
        assert row.LP_lower_bound == pytest.approx(envelope[row.B], rel=1e-9, abs=1e-9)
    claims.append(f"At each of the {len(bounds)} cases the LP bound equals this envelope")
    single = results_plots.single_wall_networks(curves)
    sink_wall = 0
    for instance, curve in curves.groupby('instance', sort=False):
        graph, _, sink = network_interdiction.read_flow_file(instance)
        capacities = [c for _, _, c in graph.in_edges(sink, data='weight')]
        sink_wall += budget_curves.wall_curve(capacities, len(curve)) == list(curve['flow'])
    claims.append(f"One wall is best at every budget in {single.sum()} of the "
                  f"{len(single)} networks, in {sink_wall} of them the arcs into the sink")
    off = curves[~curves['on_envelope']]
    assert not off['instance'].str.startswith('testcases/mid/').any()
    claims.append(f"In the other {len(single) - single.sum()} the best wall changes with "
                  f"the budget, and in {off['instance'].nunique()} large networks that "
                  f"lifts f above its envelope at {len(off)} budgets in total")
    hits = bounds.merge(off, left_on=['instance', 'B'], right_on=['instance', 'k'])
    assert len(hits) == 1
    claims.append(f"{results_plots.short_name(hits['instance'].iloc[0])} at "
                  f"B = {hits['B'].iloc[0]} is the only one of those budgets among the "
                  f"{len(bounds)} cases")
    for claim in claims:
        assert claim in notebook_text, claim


def test_raw_flow_columns_are_never_overwritten(namespace, raw):
    """
    Derived columns once reused the CSV's own column names, which overwrote
    the flows and turned every count comparing flows into nonsense.
    """
    large = namespace['large']
    for column in ('Greedy', 'SA_NIP', 'SA_NIP_Greedy', 'Random_Greedy', 'Opt_NIP'):
        pandas.testing.assert_series_equal(large[column], raw[column],
                                           check_names=False)


def test_classical_summary_counts(namespace, raw):
    summary = namespace['summary']
    for label, column in (('Greedy from scratch', 'Greedy'),
                          ('SA + greedy repair', 'SA_NIP_Greedy'),
                          ('Random start + repair', 'Random_Greedy')):
        ran = raw.dropna(subset=[column])
        assert summary.loc[label, 'cases'] == len(ran)
        assert summary.loc[label, 'optimal'] == (ran[column] == ran['Opt_NIP']).sum()
        assert summary.loc[label, 'median_gap'] == pytest.approx(
            (ran[column] / ran['Opt_NIP'] - 1).median(), abs=5e-4)
    assert summary.loc['Gurobi (exact MILP)', 'optimal'] == len(raw)


def test_heat_map_cells_are_the_gaps(namespace, raw):
    image = namespace['fig_gaps'].axes[0].images[0].get_array()
    for row, column in enumerate(('Greedy', 'SA_NIP_Greedy', 'Random_Greedy')):
        expected = 100 * (raw[column] / raw['Opt_NIP'] - 1)
        np.testing.assert_array_equal(image.mask[row], expected.isna())
        np.testing.assert_allclose(image.data[row][~expected.isna()],
                                   expected.dropna(), rtol=1e-12)


def test_time_plot_points(namespace, raw):
    """
    Gurobi is placed at its callback's first optimal incumbent, not at the
    end of the solve (Gurobi_time_sec), which also covers the proof.
    """
    found = np.array([next(t for t, flow in json.loads(trajectory) if flow == opt)
                      for trajectory, opt in zip(raw['Gurobi_trajectory'],
                                                 raw['Opt_NIP'])])
    assert (found < raw['Gurobi_time_sec']).all()
    collections = namespace['fig_time'].axes[0].collections
    gurobi, greedy = collections[0].get_offsets(), collections[2].get_offsets()
    np.testing.assert_allclose(gurobi[:, 0], found)
    np.testing.assert_allclose(gurobi[:, 1], 0)
    np.testing.assert_allclose(greedy[:, 0], raw['Greedy_time_sec'])
    np.testing.assert_allclose(greedy[:, 1], 100 * (raw['Greedy'] / raw['Opt_NIP'] - 1))


def test_example_instances_draw_optimal_cuts(namespace):
    """The red arcs are the stored cuts, and those cuts really are optimal."""
    import network_interdiction as ni
    import results_plots as rp
    mid = read('mid_instances.csv')
    for ax, (instance, B) in zip(namespace['fig_instances'].axes, rp.EXAMPLE_CASES):
        row = mid[(mid['instance'] == instance) & (mid['B'] == B)].iloc[0]
        cut = json.loads(row['optimal_cut'])
        red = [patch for patch in ax.patches
               if matplotlib.colors.to_hex(patch.get_edgecolor()) == rp.C_ALERT.lower()]
        assert len(red) == len(cut) <= B
        di_g, src, tgt = ni.read_flow_file(os.path.join(REPO_ROOT, instance))
        assert nx.maximum_flow_value(di_g, src, tgt, capacity='weight') == row['maxflow']
        di_g.remove_edges_from(map(tuple, cut))
        assert nx.maximum_flow_value(di_g, src, tgt, capacity='weight') == row['Opt_NIP']
        assert any(f"{row['maxflow']} → {row['Opt_NIP']}" in text.get_text()
                   for text in ax.texts)


def test_qubit_count_formula_matches_the_built_qubos():
    """V - 2 + 3E, used for the large instances, matches every compiled QUBO."""
    import results_plots as rp
    mid, tiny = read('mid_instances.csv'), read('qaoa_tiny.csv')
    np.testing.assert_array_equal(rp.qubo_qubits(mid['V'], mid['E']), mid['qubits'])
    np.testing.assert_array_equal(rp.qubo_qubits(tiny['V'], tiny['E']), tiny['qubits'])


def test_problem_sizes_mark_the_fitted_pieces(namespace, raw):
    decomposition = read('decomposition_large.csv')
    fitted = decomposition[(decomposition['setting'] == 'fit156')
                           & decomposition['flow'].notna()]
    largest = fitted.groupby('instance')['max_piece_qubits'].max()
    ax = namespace['fig_sizes'].axes[0]
    hollow = [c.get_offsets()[0, 1] for c in ax.collections
              if len(c.get_facecolors()) and np.allclose(c.get_facecolors()[0], [1, 1, 1, 1])]
    assert sorted(hollow) == sorted(largest)
    assert max(hollow) <= 155
    # Every large network is named once, at its own point; only the one
    # without a fitting partition says so.
    import results_plots as rp
    labels = {text.get_text(): text.xy for text in ax.texts
              if hasattr(text, 'xy')}
    sizes = raw.drop_duplicates('instance')
    assert len(labels) == len(sizes) == 9
    for _, row in sizes.iterrows():
        name = rp.short_name(row['instance'])
        fits = row['instance'] in largest.index
        label = name if fits else f'{name}: no split fits 155 qubits'
        assert labels[label] == (row['E'], rp.qubo_qubits(row['V'], row['E']))


def test_qaoa_depth_lines(namespace):
    outcomes = read('qaoa_outcomes.csv')
    tiny = outcomes[outcomes['source'] == 'tiny']
    left = namespace['fig_depth'].axes[0]
    assert len(left.lines) == tiny['case'].nunique() == 6
    for line, (_case, sub) in zip(left.lines, tiny.groupby('case', sort=False)):
        sub = sub.sort_values('reps')
        np.testing.assert_array_equal(line.get_xdata(), sub['reps'])
        np.testing.assert_allclose(line.get_ydata(), sub['p_optimal'])


def test_transfer_bars_are_method_means(namespace):
    outcomes = read('qaoa_outcomes.csv')
    transfer = outcomes[outcomes['source'] == 'transfer']
    order = [('uniform', 0), ('fixed', None), ('ibm', None), ('gat', None),
             ('optimized', None), ('rws', 0), ('rws', None)]
    for ax, depth in zip(namespace['fig_transfer'].axes, (1, 2)):
        optimal, _suboptimal, empty, _over = ax.containers
        for bar_optimal, bar_empty, (method, reps) in zip(optimal, empty, order):
            sub = transfer[(transfer['method'] == method)
                           & (transfer['reps'] == (depth if reps is None else reps))]
            assert len(sub) == 6
            assert bar_optimal.get_height() == pytest.approx(sub['p_optimal'].mean())
            assert bar_empty.get_height() == pytest.approx(sub['p_empty'].mean())
        dots = np.concatenate([c.get_offsets()[:, 1] for c in ax.collections])
        expected = np.concatenate([
            transfer[(transfer['method'] == method)
                     & (transfer['reps'] == (depth if reps is None else reps))]['p_optimal']
            for method, reps in order])
        np.testing.assert_allclose(np.sort(dots), np.sort(expected))


def test_sample_quality_lines_are_equal_case_means(namespace):
    quality = read('qaoa_sample_quality.csv')
    ax = namespace['fig_sample_quality'].axes[0]
    assert ax.get_xscale() == 'log'
    assert 'Expected best gap' in ax.get_ylabel()
    assert len(ax.containers) == quality['reps'].nunique() == 4
    for container, (depth, group) in zip(ax.containers, quality.groupby('reps')):
        line, caps, bars = container.lines
        assert group.groupby('measurements')['case'].nunique().eq(6).all()
        means = group.groupby('measurements')['expected_best_gap'].mean()
        per_case = group.pivot(index='case', columns='measurements',
                               values='expected_best_gap').to_numpy()
        sem = np.std(per_case, axis=0, ddof=1) / np.sqrt(len(per_case))
        np.testing.assert_array_equal(line.get_xdata(), means.index)
        np.testing.assert_allclose(line.get_ydata(), 100 * means)
        assert len(caps) == 2
        segments = np.asarray(bars[0].get_segments())
        np.testing.assert_allclose(segments[:, :, 0],
                                   np.repeat(means.index.to_numpy()[:, None], 2, axis=1))
        np.testing.assert_allclose(segments[:, 0, 1], 100 * (means - sem), atol=1e-12)
        np.testing.assert_allclose(segments[:, 1, 1], 100 * (means + sem), atol=1e-12)
        assert container.get_label() == ('Uniform random guessing' if depth == 0
                                         else f'QAOA p = {depth}')


def test_mid_qaoa_points(namespace):
    qaoa_mid = read('qaoa_mid.csv')
    for ax, column in zip(namespace['fig_mid'].axes, ('p_feasible', 'shot_p_optimal')):
        points = np.concatenate([c.get_offsets() for c in ax.collections])
        expected = qaoa_mid[['qubits', column]].to_numpy(dtype=float)
        np.testing.assert_allclose(points[np.lexsort(points.T[::-1])],
                                   expected[np.lexsort(expected.T[::-1])])


def test_mid_summary_counts(namespace):
    qaoa_mid = read('qaoa_mid.csv')
    summary = namespace['mid_summary']
    for (angles, reps), sub in qaoa_mid.groupby(['angles', 'reps']):
        assert summary.loc[(angles, reps), 'runs'] == len(sub)
        assert summary.loc[(angles, reps), 'optimal_after_repair'] == (
            sub['flow_after_repair'] == sub['opt_nip']).sum()
    # Repair is not QAOA's credit here: greedy alone is optimal on every case.
    mid = read('mid_instances.csv')
    assert (mid['Greedy'] == mid['Opt_NIP']).all()


def test_decomposition_medians(namespace, raw):
    decomposition = read('decomposition_large.csv')
    iterated = decomposition[(decomposition['mode'] == 'iterated')
                             & decomposition['flow'].notna()]
    greedy = 100 * (raw['Greedy'] / raw['Opt_NIP'] - 1).median()
    for ax, setting, rules in (
            (namespace['fig_decomposition'].axes[0], 'pieces4',
             ['mincut', 'local', 'marginal', 'marginal+refine']),
            (namespace['fig_decomposition'].axes[1], 'fit156',
             ['mincut', 'local', 'marginal'])):
        sub = iterated[iterated['setting'] == setting]
        expected = [100 * (sub.loc[sub['rule'] == rule, 'flow']
                           / sub.loc[sub['rule'] == rule, 'optimum'] - 1).median()
                    for rule in rules] + [greedy]
        np.testing.assert_allclose([line.get_ydata()[0] for line in ax.lines], expected)


def test_bounds_csv_matches_the_large_and_mid_results(raw):
    """classical_bounds.csv re-solved the same 50 cases: its optima and greedy
    flows must agree with the two CSVs the rest of the notebook reads."""
    bounds = read('classical_bounds.csv')
    mid = read('mid_instances.csv')
    columns = ['instance', 'B', 'Opt_NIP', 'Greedy']
    reference = pandas.concat([raw[columns], mid[columns]], ignore_index=True)
    merged = bounds.merge(reference, on=['instance', 'B'], suffixes=('', '_ref'),
                          validate='one_to_one')
    assert len(merged) == len(bounds) == len(reference) == 50
    assert (merged['Opt_NIP'] == merged['Opt_NIP_ref']).all()
    assert (merged['Greedy'] == merged['Greedy_ref']).all()
    # Bounds never exceed the optimum and plans never beat it.
    opt = bounds['Opt_NIP']
    assert (bounds['LP_lower_bound'] <= opt).all()
    assert (bounds['Lagrangian_lower_bound'] <= opt * (1 + 1e-9)).all()
    for column in ('LP_Round_Repair', 'Lagrangian_Feasible', 'Greedy'):
        assert (bounds[column] >= opt).all()
    assert bounds['Bound_conflicts'].isna().all()


def test_bound_summary_counts(namespace):
    bounds = read('classical_bounds.csv')
    summary = namespace['bound_summary']
    opt = bounds['Opt_NIP']
    lagrangian_time = bounds['Lagrangian_time_sec']
    rows = [(('LP relaxation', 'lower bound'), 'LP_lower_bound', bounds['LP_time_sec']),
            (('Lagrangian search', 'lower bound'), 'Lagrangian_lower_bound',
             lagrangian_time),
            (('LP round + repair', 'plan'), 'LP_Round_Repair',
             bounds['LP_time_sec'] + bounds['LP_repair_time_sec']),
            (('Lagrangian search', 'plan'), 'Lagrangian_Feasible', lagrangian_time),
            (('Greedy from scratch', 'plan'), 'Greedy', bounds['Greedy_time_sec'])]
    assert list(summary.index) == [key for key, _, _ in rows]
    for key, column, time in rows:
        miss = (bounds[column] / opt - 1).abs()
        assert summary.loc[key, 'cases'] == bounds[column].notna().sum()
        assert summary.loc[key, 'equals_optimum'] == (miss < 1e-9).sum()
        assert summary.loc[key, 'worst_miss_pct'] == pytest.approx(100 * miss.max())
        assert summary.loc[key, 'median_time_sec'] == pytest.approx(time.median())


def test_bound_plan_rows(namespace):
    """Each method's row holds one dot per case at its time, filled when the
    plan is optimal; the black line is the median time."""
    bounds = read('classical_bounds.csv')
    opt = bounds['Opt_NIP']
    found = np.array([next(t for t, flow in json.loads(trajectory) if flow == o)
                      for trajectory, o in zip(bounds['Gurobi_trajectory'], opt)])
    plans = [('Opt_NIP', found),
             ('LP_Round_Repair',
              (bounds['LP_time_sec'] + bounds['LP_repair_time_sec']).to_numpy()),
             ('Lagrangian_Feasible', bounds['Lagrangian_time_sec'].to_numpy()),
             ('Greedy', bounds['Greedy_time_sec'].to_numpy())]
    ax = namespace['fig_bounds'].axes[0]
    assert len(ax.collections) == 2 * len(plans) and len(ax.lines) == len(plans)
    labels = [label.get_text() for label in ax.get_yticklabels()]
    for row, (column, time) in enumerate(plans):
        optimal = (bounds[column] == opt).to_numpy()
        filled = ax.collections[2 * row].get_offsets()
        hollow = ax.collections[2 * row + 1].get_offsets()
        np.testing.assert_allclose(filled[:, 0], time[optimal])
        np.testing.assert_allclose(hollow[:, 0], time[~optimal])
        assert (np.abs(np.concatenate([filled[:, 1], hollow[:, 1]]) - row) <= 0.2).all()
        assert ax.lines[row].get_xdata()[0] == pytest.approx(np.median(time))
        assert labels[row].endswith(f'optimal in {optimal.sum()} of {len(bounds)}')


def test_budget_curve_panels(namespace):
    """Each panel shows one large network's f(k), split by whether it lies
    on its envelope, the envelope itself, and rings at the tested budgets."""
    curves = read('budget_curves.csv')
    bounds = read('classical_bounds.csv')
    large = [i for i in dict.fromkeys(curves['instance'])
             if not i.startswith('testcases/mid/')]
    axes = namespace['fig_curves'].axes
    assert len(axes) == len(large) == 9
    for ax, instance in zip(axes, large):
        curve = curves[curves['instance'] == instance]
        on, off = curve[curve['on_envelope']], curve[~curve['on_envelope']]
        filled, hollow, rings = (c.get_offsets() for c in ax.collections)
        np.testing.assert_allclose(filled, on[['k', 'flow']].to_numpy())
        np.testing.assert_allclose(hollow.reshape(-1, 2), off[['k', 'flow']].to_numpy())
        budgets = bounds.loc[bounds['instance'] == instance, 'B'].to_numpy()
        np.testing.assert_allclose(rings[:, 0], budgets)
        np.testing.assert_allclose(rings[:, 1], curve.set_index('k').loc[budgets, 'flow'])
        np.testing.assert_allclose(ax.lines[0].get_ydata(), curve['envelope'])



# ── networks where the LP falls short ───────────────────────────────────────
WORDS = {2: 'twice', 5: 'five'}


def lp_gap_cases():
    cases = read('lp_gap_cases.csv')
    cases['K'] = pandas.to_numeric(cases['instance'].str.extract(r'twowall_K(\d+)_')[0])
    return cases


def test_lp_gap_numbers_in_the_text(notebook_text):
    import lp_gap_instances
    cases = lp_gap_cases()
    walls, existing = cases[cases['K'].notna()], cases[cases['K'].isna()]
    opt = cases['Opt_NIP']
    claims = []
    sizes = sorted({K for K, _, _, _ in lp_gap_instances.CATALOG})
    assert len(lp_gap_instances.SEEDS) == 3 and len(lp_gap_instances.MIDDLES) == 2
    claims.append(f"covers {walls['instance'].nunique()} two-wall networks at every "
                  f"budget from 1 to K: {WORDS[len(sizes)]} sizes from K = {sizes[0]} "
                  f"to K = {sizes[-1]}, each with three seeds")
    claims.append(f"It also has the {len(existing)} budgets of the existing networks "
                  "where the LP falls short")
    short = cases['LP_lower_bound'] < opt * (1 - 1e-9)
    shortfall = 1 - cases['LP_lower_bound'] / opt.where(opt > 0)
    worst = shortfall.idxmax()
    claims.append(f"The LP bound lies below the optimum at {short.sum()} of the "
                  f"{len(cases)} cases, by up to {shortfall.max():.1%} at "
                  f"K = {cases.loc[worst, 'K']:.0f}")
    below, at_k = walls[walls['B'] < walls['K']], walls[walls['B'] == walls['K']]

    def optimal(part, column):
        return int((part[column] == part['Opt_NIP']).sum())
    claims.append(f"LP round + repair is optimal in {optimal(below, 'LP_Round_Repair')} "
                  f"of the {len(below)} two-wall cases and greedy in "
                  f"{optimal(below, 'Greedy')}")
    assert optimal(at_k, 'LP_Round_Repair') == len(at_k)
    claims.append(f"round + repair is optimal in all {len(at_k)} and greedy in only "
                  f"{optimal(at_k, 'Greedy')}")
    lagrangian = cases['Lagrangian_Feasible'] == opt
    assert (lagrangian == cases['lambda'].notna()).all()
    claims.append(f"The Lagrangian search's best plan is optimal in exactly the "
                  f"{lagrangian.sum()} cases where the QUBO has a valid penalty λ")
    misses = {column: len(existing) - optimal(existing, column)
              for column in ('LP_Round_Repair', 'Greedy')}
    assert len(set(misses.values())) == 1
    claims.append(f"On the {len(existing)} budgets of the existing networks, LP round + "
                  f"repair and greedy each miss the optimum "
                  f"{WORDS[misses['Greedy']]}")
    claims.append(f"Gurobi still solves every case in at most "
                  f"{cases['Gurobi_time_sec'].max():.2f} s")
    assert short[cases['lambda'].notna()].sum() == 0
    for claim in claims:
        assert claim in notebook_text, claim


def test_lp_gap_summary_counts(namespace):
    cases = lp_gap_cases()
    table = namespace['lp_gap_table']
    groups = [f'two-wall, K = {K}' for K in (2, 3, 4, 6, 10)] + ['existing networks']
    assert list(table.index) == groups
    for group, part in zip(groups, [cases[cases['K'] == K] for K in (2, 3, 4, 6, 10)]
                           + [cases[cases['K'].isna()]]):
        opt = part['Opt_NIP']
        row = table.loc[group]
        assert row['networks'] == part['instance'].nunique()
        assert row['cases'] == len(part)
        assert row['lp_short'] == (part['LP_lower_bound'] < opt * (1 - 1e-9)).sum()
        assert row['worst_lp_short_pct'] == pytest.approx(
            100 * (1 - part['LP_lower_bound'] / opt.where(opt > 0)).max())
        for column, name in [('LP_Round_Repair', 'round_repair_optimal'),
                             ('Lagrangian_Feasible', 'lagrangian_plan_optimal'),
                             ('Greedy', 'greedy_optimal')]:
            assert row[name] == (part[column] == opt).sum()
        assert row['valid_lambda'] == part['lambda'].notna().sum()
        assert row['slowest_gurobi_sec'] == pytest.approx(part['Gurobi_time_sec'].max())


def test_lp_gap_panels(namespace):
    """Left: one dot per two-wall case below K at (B/K, LP shortfall %), and a
    median line per size. Right: one bar per plan and budget group, as long
    as the share of cases where that plan is optimal."""
    cases = lp_gap_cases()
    walls = cases[cases['K'].notna()]
    left, right = namespace['fig_lp_gap'].axes
    sizes = sorted(walls['K'].unique())
    assert len(left.collections) == len(left.lines) == len(sizes)
    for dots, line, K in zip(left.collections, left.lines, sizes):
        part = walls[(walls['K'] == K) & (walls['B'] < K)]
        expected = np.column_stack([part['B'] / K,
                                    100 * (1 - part['LP_lower_bound'] / part['Opt_NIP'])])
        np.testing.assert_allclose(dots.get_offsets(), expected)
        medians = pandas.Series(expected[:, 1]).groupby(expected[:, 0]).median()
        np.testing.assert_allclose(line.get_xdata(), medians.index)
        np.testing.assert_allclose(line.get_ydata(), medians.to_numpy())
    bars = right.patches
    groups = [walls[walls['B'] < walls['K']], walls[walls['B'] == walls['K']]]
    columns = ['LP_Round_Repair', 'Lagrangian_Feasible', 'Greedy']
    expected = [100 * (part[column] == part['Opt_NIP']).mean()
                for part in groups for column in columns]
    np.testing.assert_allclose([bar.get_width() for bar in bars], expected)
    labels = [text.get_text() for text in right.texts]
    assert labels == [f"{int((part[column] == part['Opt_NIP']).sum())} of {len(part)}"
                      for part in groups for column in columns]

# ── helpers kept from the earlier notebook ──────────────────────────────────
def test_head_to_head_counts_match_the_csv(legacy_tables, raw):
    with_qubo = raw.dropna(subset=['SA_NIP_Greedy'])
    expected = {
        'rows': len(with_qubo),
        'SA+repair better': int((with_qubo['SA_NIP_Greedy']
                                 < with_qubo['Greedy']).sum()),
        'tie': int((with_qubo['SA_NIP_Greedy'] == with_qubo['Greedy']).sum()),
        'Greedy better': int((with_qubo['SA_NIP_Greedy']
                              > with_qubo['Greedy']).sum()),
        'Greedy optimal': int((with_qubo['Greedy']
                               == with_qubo['Opt_NIP']).sum()),
        'SA+repair optimal': int((with_qubo['SA_NIP_Greedy']
                                  == with_qubo['Opt_NIP']).sum()),
    }
    reported = legacy_tables['summary'].loc['all']
    for key, value in expected.items():
        assert reported[key] == value, key


def test_slide_repaired_values_match_plain_greedy(legacy_tables):
    """
    The slides' repaired bars are plain greedy, to the ~0.01 precision the
    figures can be read at, and they are not our SA + repair.
    """
    cmp = legacy_tables['cmp']
    assert len(cmp) == 27
    assert cmp['gap_vs_greedy'].max() <= 0.01
    assert cmp['gap_vs_sa_repair'].max() > 0.1


def test_qaoa_table_joins_the_two_csvs_row_by_row(legacy_tables):
    """
    utils.qaoa_vs_classical_table puts results/qaoa_tiny.csv beside
    results/sample_results_sa.csv. Each cell is checked against the raw file
    it comes from, matched on (instance, B), so a join that shifted rows or
    columns cannot pass.
    """
    table = legacy_tables['qaoa_table']
    reps = legacy_tables['QAOA_TABLE_DEPTH']
    qaoa = pandas.read_csv(QAOA_CSV, comment='#')
    qaoa = qaoa[qaoa['reps'] == reps]
    sample = pandas.read_csv(SAMPLE_CSV, comment='#')
    assert len(table) == len(qaoa) == len(sample)
    for _, q in qaoa.iterrows():
        name = os.path.splitext(os.path.basename(q['instance']))[0]
        row = table.loc[f"{name} B={q['B']}"]
        s = sample[(sample['instance'] == q['instance'])
                   & (sample['B'] == q['B'])].iloc[0]
        assert row['qubits'] == q['qubits']
        assert row['QAOA + repair'] == q['flow_after_repair']
        assert row['P(optimal), QAOA'] == q['p_optimal']
        assert row['P(optimal), uniform'] == q['uniform_p_optimal']
        assert row['optimum'] == s['Opt_NIP']
        assert row['greedy'] == s['Greedy']
        assert row['SA + repair'] == s['SA_NIP_Greedy']


def test_qaoa_enrichment_is_relative_to_the_uniform_state(legacy_tables):
    qaoa = legacy_tables['qaoa']
    raw = pandas.read_csv(QAOA_CSV, comment='#')
    pandas.testing.assert_series_equal(
        qaoa['enrichment'], raw['p_optimal'] / raw['uniform_p_optimal'],
        check_names=False)
    donor = raw['transfer_p_optimal'].isna()
    assert (raw.loc[donor, 'instance'] == raw['instance'].iloc[0]).all()
    pandas.testing.assert_series_equal(
        qaoa.loc[~donor, 'transfer_enrichment'],
        raw.loc[~donor, 'transfer_p_optimal']
        / raw.loc[~donor, 'uniform_p_optimal'], check_names=False)


def test_original_objective_metric_definitions():
    from utils import objective_metrics
    measured = objective_metrics(pandas.Series([12., 10., 30., 0., np.nan]),
                                 pandas.Series([10., 10., 10., 0., 10.]))
    np.testing.assert_allclose(measured['approx_ratio_minus_1'],
                               [0.2, 0., 2., np.nan, np.nan], equal_nan=True)
    # A twofold degradation is 0%, not 50%: this is the reference
    # notebook's definition, not the reciprocal ratio or flow reduction.
    np.testing.assert_allclose(measured['performance_pct'],
                               [80., 100., -100., np.nan, np.nan], equal_nan=True)


def test_transfer_metrics_ignore_hamiltonian_scores(tmp_path):
    from utils import load_transfer_objectives
    path = tmp_path / 'transfer.csv'
    pandas.DataFrame({'flow_after_repair': [12., 10.], 'opt_nip': [10., 10.],
                      'expected_energy': [-1000., 1000.],
                      'gap_closed': [1., 0.], 'p_optimal': [0., 1.]}).to_csv(path, index=False)
    measured = load_transfer_objectives(path)
    np.testing.assert_allclose(measured['performance_pct'], [80., 100.])
    np.testing.assert_allclose(measured['approx_ratio_minus_1'], [0.2, 0.])
