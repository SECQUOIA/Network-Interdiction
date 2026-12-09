# Network-Interdiction
Algorithms for solving maximum flow network interdiction problem with qubo-based solvers.

## Offline minor-embedding resources

[profile_embedding.py](profile_embedding.py) measures logical-to-physical qubit
overhead with bounded `minorminer` searches on ideal Pegasus P16 (5640 qubits)
and Zephyr Z12 with tile size 4 (4800 qubits). It uses only core dependencies,
with no sampler, credential, live device query or QPU execution:

```bash
python profile_embedding.py --case testcases/tiny_a.flow:1:10 \
    --case testcases/50.planarflow:5:10 --seed 0 --seed 1 \
    --tries 1 --max-no-improvement 10 --chainlength-patience 10 \
    --timeout 600 --out /tmp/embedding.json
```

Cases use explicit penalties; this resource study performs no exact solve or
penalty search. Every BQM variable is retained, including isolates; zero-valued
quadratic terms need no physical coupler. Each attempt runs single-threaded
with the supplied seed and explicit deterministic stopping controls (`--tries`,
`--max-no-improvement`, `--chainlength-patience`), recording embedding wall
time separately from BQM / interaction-graph construction. The construction is
reused across seeds and its time is repeated in those rows, so it should not be
summed once per seed. `--timeout` (default 600 s) is a generous wall-clock
safety ceiling rather than the primary work budget: deterministic
reproducibility across machines requires completing within the algorithmic
budget without wall-clock preemption, and any attempt that reaches `--timeout`
is flagged `wall_clock_truncated: true` (with status `timed_out` if no mapping
was returned). An outer process deadline and memory limit are still appropriate
for large campaigns.

Successful rows retain complete chains, physical qubits, overhead ratio, mean
and maximum chain length and its histogram. Before accepting them, the script
checks complete variable coverage, nonempty connected and disjoint chains, and
a physical coupler for every logical interaction. Failures that exhaust the
algorithmic search cleanly are `not_found_within_budget`; calls preempted by
`--timeout` are `timed_out`; only an excess of logical variables over target
qubits yields the stronger `too_many_logical_variables` refusal. Unmeasured
physical usage and QPU time remain null. Reports are flushed atomically via a
temporary sibling file after each attempt and pin source/input/topology hashes
and library versions. Large regenerable chain-mapping JSON outputs are not
committed to git; write outputs to `/tmp` or an untracked local path.

These are ideal graph models. A live device's defective qubits/couplers can
invalidate a mapping; embedding success says nothing about annealing quality,
chain strength, solution feasibility or speedup. See D-Wave's
[topology guidance](https://docs.dwavequantum.com/en/latest/quantum_research/example_topology_samplers.html)
and [heuristic-search contract](https://docs.dwavequantum.com/en/latest/ocean/api_ref_system/generated/minorminer.find_embedding.html).
This tool retains the existing `dwave-networkx` generator because its replacement,
`dwave-graphs`, currently requires NumPy 2, incompatible with the repository's
PyQUBO NumPy<2 requirement. No dependency constraints are overridden.

## Setup

```
pip install -r requirements.txt
```

You'll also need:

- **A Gurobi license** for `solve_nip_gurobi`, `solve_nip_gurobi_relaxation`, and
  `gurobi_verify_parameters` (in [network_interdiction.py](network_interdiction.py)).
  `pip install gurobipy` alone ships a size-limited trial license good for
  tiny models; anything past a few hundred variables/constraints needs a
  real license (academic licenses are free — see
  [Gurobi's site](https://www.gurobi.com/academia/academic-program-and-licenses/)).
  All production Gurobi models explicitly use eight threads by default,
  including exact references, penalty checks, Lagrangian solves, and pieces.
  The timed trajectory solver also defaults to eight; its
  `--gurobi-threads` option can override that dedicated solve and the
  Lagrangian baseline. Thread count
  is recorded in benchmark headers. Earlier saved timing results retain
  their original settings and must not be mixed with an eight-thread rerun.
  NetworkX partitioning, contraction, and max-flow calculations are separate
  from Gurobi and remain serial.
- **A D-Wave Leap API token** for the `qa` (real QPU) solver path in
  [solve_qubo_via_dwave.py](solve_qubo_via_dwave.py) — run `dwave setup` from
  the `dwave-ocean-sdk`, or set the `DWAVE_API_TOKEN` env var. The `sa`
  (simulated annealing, `dwave-neal`) path needs no credentials and is what
  `main()` uses by default.
- **A QCI token, API URL, and separate SDK environment**, only for the optional
  `qci` pass. Set `QCI_TOKEN` and `QCI_API_URL` in your environment and
  `QCI_PYTHON` to that environment's Python; see
  [Dirac-3 setup](#qci-dirac-3-bqm-backend) below.
- **Julia is not required.** `solve_nip_qubo` and
  `solve_nip_qubo_repair_once_end` call out to a `nip_cubic.jl` script that
  isn't included in this repo, so those two functions are currently
  unsupported (see [issue #5](../../issues/5)) — they raise
  `NotImplementedError` if called. Use `nip_to_qubo()` +
  `qubo_verify_parameters()` instead (the path `main()` actually runs), which
  builds the QUBO directly via PyQUBO with no external process.
- **Qiskit and CUDA-Q, only for the QAOA modules** (see
  [QAOA](#qaoa-on-simulators-qiskit-and-cuda-q) below):
  `pip install -r requirements.txt -r requirements-qaoa.txt`. No GPU or
  account is needed; both run on CPU simulators.

## Running

```
python network_interdiction.py
```

`main()` picks a test instance from [testcases/](testcases/), solves it
exactly via Gurobi, then via the QUBO formulation + simulated annealing, and
prints a comparison.

## QCI Dirac-3 BQM backend

[solve_qubo_via_qci.py](solve_qubo_via_qci.py) restores the missing QCI path
against the same `dimod.BinaryQuadraticModel` used by SA/QA. The current
[qci-client SDK](https://quantumcomputinginc.com/learn/module/introduction-to-dirac-3/qci-client-software-package/v5.0.3/modules/qci-client/optimization/client)
requires `networkx<3`, while this project requires `networkx>=3.2`. Keep the
SDK in a separate environment rather than overriding either constraint:

```bash
uv venv .venv-qci --python 3.12
uv pip install --python .venv-qci/bin/python -r requirements-qci.txt
export QCI_PYTHON="$PWD/.venv-qci/bin/python"
```

Set both `QCI_TOKEN` and `QCI_API_URL` using your usual credential management.
`qci-client` 5.0.3 requires both environment variables; neither is placed in
command arguments, request files, CSV provenance or diagnostic messages. The
core environment sends coefficient JSON to [qci_worker.py](qci_worker.py)
through stdin, then receives samples and a job receipt through stdout. The SDK
is pinned to 5.0.3 and tested in its own CI job; it is not a core dependency.

The [Dirac-3 integer protocol](https://quantumcomputinginc.com/learn/module/introduction-to-dirac-3/dirac-3-developer-beginner-guide)
with `num_levels=[2,...,2]` represents binary variables. Each BQM linear or
quadratic coefficient appears once in the one-based polynomial encoding;
the constant offset stays local. Returned samples must be binary, correctly
sized, and have positive occurrence counts summing to the requested sample
count. Energies are recomputed using the original BQM, including its offset.
No continuous relaxation, rounding of fractional samples or classical descent
is hidden in this backend.

This command **submits a hardware job** (it is an example, not a saved run):

```bash
python run_benchmark.py --exact brute --solvers qci \
    --case testcases/tiny_a.flow:1:auto --qci-samples 20 \
    --qci-relaxation-schedule 1 --qci-timeout 300 --out results/qci.csv
```

The `QCI_NIP`, `QCI_NIP_Greedy`, `QCI_QUBO` and `QCI_*` sample diagnostics
use the same exact reference, best-at-most-20-record selection and repair
as SA. All QCI columns stay empty when the pass is unselected or the strict
lambda window is empty. Measured zeros remain zero. QCI columns are available
in the CSV; the existing plotting script still displays its SA/QA series.
`QCI_time_sec` includes worker startup, authentication, upload, queue and result
retrieval; `QCI_repair_time_sec` covers diagnostics and repair. Both exclude
building the BQM and the exact-reference calculation. `QCI_device_usage_sec`
is the vendor's rounded **billable** usage, not precise QPU execution time,
and remains empty if the service omits it. Job ID, device and SDK version
are retained. QCI does not expose a reproducibility seed here.

The worker submits once with no automatic job resubmission. On timeout it stops waiting,
without cancelling the remote job, and reports its ID if the submission receipt
arrived. A failure before that receipt can have an unknown submission outcome;
inspect the QCI account before submitting again. `run_benchmark.py` atomically
writes completed rows to `--out` after each finished case (marking incomplete
runs as partial in the CSV header), so a later timeout, error, or interrupt
never discards earlier completed rows or job receipts. HTTP request attempts
use a 30-second timeout and `--qci-timeout` bounds the entire worker, including
startup/upload.
The local limit of 474 binary variables follows the cloud guide's 949-level
limit, and samples are limited to 1..100. These are input guards, not measured
hardware capacity. Empty/constant objectives and SPIN BQMs are rejected locally.

Validation uses exhaustive binary energy comparisons, offline benchmark scoring,
and the actual SDK serializer/job builder with HTTP forbidden. No QCI job was
submitted in this work. Largest successfully solved hardware instance and QPU
execution-time measurements remain unmeasured; simulator integration and device
resource studies continue under #17/#4/#14.

## Decomposition into smaller QUBOs

[decomposition.py](decomposition.py) splits an instance into pieces whose
QUBOs are smaller than the whole graph's `V + 3E - 2` variables (issue #14).
It partitions the graph into contiguous pieces, gives each arc to the piece
its tail lies in, and splits the budget between the pieces either in
proportion to the global minimum-cut arcs each owns (`mincut`) or to each
piece's local max flow (`local`). Each piece is then solved on its own
network: only its arcs may be cut, so they alone carry `x`/`gamma`/`w`
variables (`nip_to_qubo(..., interdictable=...)`), and the rest of the graph,
which has no budget there, is contracted exactly. To compare the sizes:

```
python decomposition.py testcases/50.planarflow --pieces 4 --budget 12
```

Each piece's subproblem is exact: cutting any set of its arcs leaves the
reduced network with the same max flow as the whole graph with those arcs
cut. The decomposition as a whole is a heuristic, since the budget split is
fixed before any piece is solved. Two limits to know:

- A piece's QUBO needs its own cardinality coefficient: the lambda window
  (issue #2) of the piece, not the whole graph's.
- The contraction solves `2**t` minimum cuts for a zone with `t` boundary
  terminals, so it is skipped above 12 (`--max-terminals`). Pieces of the
  Erdős–Rényi testcases have more than that and stay uncontracted; their
  QUBOs are smaller only by the three variables of each arc they do not own.

`solve_decomposed()` solves the pieces sequentially (each seeing what earlier
pieces cut), independently, or `iterated` (sequentially, then re-solving
every piece against all the others' cuts until nothing improves), with
`brute_force_piece_solver` for small pieces, `gurobi_piece_solver` for the
exact optimum of larger ones, or `qubo_piece_solver(lambda)` for the
annealer.

A third budget rule, `marginal`, solves each piece for 0 to B cuts first and
gives the budget to the pieces whose cuts save the most flow, solving a
separable allocation approximation exactly by dynamic programming.
`refine_split()` then moves one unit of budget at a time between pieces while
that lowers the combined flow. `--fit-qubits 156` picks the fewest pieces
whose QUBOs use at most 156 logical qubits. Device connectivity, embedding
and transpiled circuit depth require separate checks:

```
python decomposition.py testcases/50.planarflow --fit-qubits 156 --budget 6 --split marginal
```

The `multiplier` rule implements #14's alternative: one shared allocation
price, tuned by projected subgradient ascent. It measures the same curves
`f_i(k)` as `marginal`, then each piece chooses a count minimizing
`f_i(k) + lambda*k`. The allocation dual is
`L(lambda) = sum_i min_k(f_i(k) + lambda*k) - lambda*B`, with `lambda >= 0`.
The update uses count violation `sum_i k_i - B`, step
`M / (G*sqrt(iteration))`, and projection onto `[0, M]`; `M` is the largest
marginal flow drop and `G` bounds that count violation. Tied local minima
choose the smaller count. A deterministic repair removes the least costly
budget units or adds the most valuable ones until the available budget is
assigned. The best repaired allocation and best dual bound are retained.

```bash
python decomposition.py testcases/tiny_a.flow --pieces 2 --budget 1 \
    --split multiplier --multiplier-iterations 100
```

`common_multiplier_split()` returns budgets, measured curves, price history,
the repaired surrogate value and its lower bound. Arithmetic for curve
values and prices uses exact fractions of the supplied integer/binary-float
inputs; exported bounds round outward. `optimal_surrogate` means that
allocation gap closed exactly; `iteration_limit` preserves the incumbent
and bound after the allowed updates. The history includes the exact price
as a rational string for audits. Curves must be finite, nonnegative and
nonincreasing. With a heuristic piece solver, bounds describe its measured
curves only; the benchmark uses exact Gurobi piece solves.
The piece oracle requests zero MIP gap and requires `OPTIMAL`, subject to
solver numerical tolerances; an incomplete solve raises an error instead
of supplying an allegedly exact curve.

These are **allocation-surrogate bounds, not global NIP bounds**. Curves
measure each piece in isolation, so their savings can overlap. Every combined
cut is scored on the original graph. Nonconvex curves may also leave a
positive duality gap within the surrogate: for `f=[10,9,0]`, `B=1`, the
integer value is 9 but the best priced lower bound is 5. The method does
not replace its result with the dynamic-programming answer or report that
gap as closed. Changing the common allocation price also does not choose
each piece QUBO's cardinality penalty.

[run_decomposition_benchmark.py](run_decomposition_benchmark.py) measures
every rule and mode against Gurobi's optimum on the slide instances and
budgets, with each piece solved exactly, so the only error left is the
decomposition's own. `--rules` and `--modes` select a bounded subset;
`--max-terminals` caps exact contraction work (0 to 12), and
`--multiplier-iterations` caps price updates. The recorded allocation time
includes measuring every curve, and partition time is separate. The CSV
retains actual interdicted arcs, surrogate status/bounds/curves and the price
history. Each completed variant is flushed before another solve starts.

The saved [common-price comparison](results/common_multiplier_comparison.csv)
contains all 36 combinations of four allocation rules, three solve modes,
and the three cases in the [Benders sample](results/classical_baselines_sample.csv).
Its [manifest](results/common_multiplier_comparison.json) pins the source,
inputs, reference artifact, versions and limits. Four pieces, partition seed
0, at most six free terminals per exact contraction, and 100 price updates
were used. Within this sample, all three solve modes gave the same flow for
each rule:

| Instance (budget) | Exact / Benders | Mincut split | Local-flow split | DP marginal | Common price | Largest piece QUBO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `50.planarflow` (5) | 276 | 288 | 313 | 276 | 276 | 261 |
| `50_0.15.erdosflow` (5) | 358 | 414 | 405 | 358 | 358 | 315 |
| `50_5.2dnnflow` (4) | 165 | 172 | 285 | 165 | 165 | 355 |

The common-price allocation gap closed after 2 updates on planar and 6 on
2D nearest-neighbor. On Erdős–Rényi it remained `iteration_limit` after 100
updates: surrogate lower bound 2670.913498606068, feasible surrogate value
2671. Its actual combined flow nevertheless equals the independently known
global optimum, 358. That does not make the surrogate iteration converge.

For sequential solving, common-price elapsed time including partitioning
was 0.498, 0.517 and 0.399 seconds; the pinned Benders runs took 0.111, 0.049
and 0.075 seconds. The decomposition timers include all curve measurement
work. These are single runs in separate processes with different execution
orders and no dedicated warmup, so they do not support a statistical speedup
claim. The cases are easy synthetic networks; full-cohort and real-network
comparisons remain under #14/#15. None of these four-piece partitions fits
156 logical qubits, and no physical embedding or hardware run is claimed.

## QAOA on simulators (Qiskit and CUDA-Q)

The unified CSV runner also accepts `--solvers qaoa` (or `sa,qaoa`) through
[solve_qubo_via_qaoa.py](solve_qubo_via_qaoa.py). It uses the existing Qiskit
Aer statevector backend and COBYLA optimizer, then sends its raw samples through
the same reference scoring, <=20-lowest-energy-record selection and greedy
repair as the other solvers. This adapter does not repeat exact NIP solves
inside the sampler. Install the existing optional `requirements-qaoa.txt`
alongside core requirements; Qiskit/Aer remain optional for SA/QA/QCI.

```bash
python run_benchmark.py --exact brute --solvers sa,qaoa --baselines greedy \
    --case testcases/tiny_a.flow:1:auto --seed 0 \
    --qaoa-reps 1 --qaoa-shots 2500 --qaoa-maxiter 20 \
    --qaoa-max-qubits 24 --qaoa-threads 1 --out results/sa_qaoa.csv
```

`QAOA_NIP`, `QAOA_NIP_Greedy`, `QAOA_QUBO` and the raw/pre-greedy diagnostics
follow the same column conventions as SA. QAOA uses canonical sorted BQM
variable order, sorted Ising coupling order, deterministic single-threaded Aer
execution by default (`--qaoa-threads 1`, pinning `max_parallel_threads`,
`max_parallel_experiments=1`, and `max_parallel_shots=1`), and canonically
ordered shot records (`(-count, bits)`) so results do not depend on Python hash
seeds, dict order, or host CPU core count (on the same software stack). QAOA
records are distinct observed bitstrings with their shot counts; feasibility
counts remain unweighted record counts, not success probabilities. No classical
descent precedes repair. `QAOA_time_sec` includes imports, Hamiltonian/circuit
construction, angle training and final shots. BQM construction and the shared
exact reference are excluded; `QAOA_repair_time_sec` measures scoring/repair
separately. `QAOA_metadata` retains angles in beta-then-gamma order,
Hamiltonian scale, canonical variable order, Aer thread settings, versions,
seed, shots, evaluation count, resource limits and separate import/build/train/sample
wall times. Circuit depth and two-qubit gate count describe the existing logical
basis circuit with unconstrained connectivity, before measurement or device
routing. They are not hardware depth or QPU timing.

The sampler uses one linear-ramp start, `p=1`, 2500 shots, `--qaoa-threads 1`,
and at most 100 COBYLA evaluations by default. `--qaoa-maxiter` must be at
least `2*p+2`, COBYLA's minimum; invalid controls fail fast before any case
work. Direct calls to `solve_bqm_qaoa()` still raise `ValueError` for QUBOs
exceeding `max_qubits` (hard ceiling 24 for statevectors). In multi-case
`run_benchmark.py` batches, a case whose compiled QUBO exceeds
`--qaoa-max-qubits` skips only its QAOA pass (leaving `QAOA_*` blank and
recording the skip in CSV provenance) so other solvers/baselines on that row
and remaining batch cases still complete. The standalone modules below still
support larger approximate MPS runs. An unselected pass or an empty strict
lambda window leaves all QAOA columns empty. The existing plot still displays
SA/QA series; QAOA comparison data is available in the CSV. No IBM account or
hardware submission is involved in this default Aer path. The optional IBM path
below uses the same result columns and reference scoring.

The [saved shared-run sample](results/shared_sa_qaoa.csv) and
[manifest](results/shared_sa_qaoa.json) use seed 0, `--qaoa-threads 1`, 2500 SA
reads, 2500 Aer shots, `p=1` and 20 COBYLA evaluations on each of two tiny
instances:

| Case (budget) | Qubits | Exact / greedy / SA / QAOA flow | SA feasible records | QAOA feasible records | SA sampler seconds | QAOA adapter seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tiny_a` (1) | 14 | 5 | 20/20 | 16/20 | 0.414 | 0.842 |
| `tiny_b` (2) | 21 | 5 | 20/20 | 16/20 | 0.541 | 12.777 |

Both samplers reach the exact QUBO energy and optimal surviving flow before
and after repair. The feasibility fractions count selected records only;
SA can have repeated records while QAOA aggregates identical shot bitstrings.
These are easy cases that greedy also solves, and single timings have different
warmup histories: one-time Qiskit imports are charged to the first QAOA call's
`import_time_sec` (separate from `build_time_sec`). They do not establish a
speedup or an advantage. The 21-qubit case is the largest in this bounded
sample, not a demonstrated simulator limit. All selected cuts are independently
audited, and producing-commit source/input hashes are pinned in the manifest.

### IBM Runtime and offline routing

[qaoa_ibm.py](qaoa_ibm.py) implements fixed-angle sampling through the
[current client-side IBM Runtime Sampler](https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/executor-sampler-sampler).
Install `requirements-ibm.txt` alongside core and QAOA requirements. The tested
Runtime 0.50 API is bounded to its minor version; IBM dependencies stay optional.
The adapter takes a BQM, an explicit backend and `2*p` finite angles in the same
normalized-Hamiltonian beta-then-gamma order as Aer. Angles can be trained locally
or transferred; this path performs no hardware optimization loop. Measurements
are attached before routing so returned classical bit `i` still names BQM
variable `i`, even after placement and swaps. Energies are recomputed from the
original BQM, including its offset.

For a future hardware run, configure a saved account using IBM's
[account setup instructions](https://quantum.cloud.ibm.com/docs/en/guides/save-credentials),
then select a device and supplied angles explicitly:

```bash
python run_benchmark.py --exact brute --solvers qaoa --baselines greedy \
    --case testcases/tiny_a.flow:1:7.5 --qaoa-engine ibm \
    --ibm-backend YOUR_DEVICE --ibm-theta 0.441105168324448 -0.6094963505585733 \
    --qaoa-reps 1 --qaoa-shots 2500 --qaoa-max-qubits 24 \
    --ibm-max-depth 10000 --ibm-timeout 0 --ibm-max-execution-time 300 \
    --ibm-max-jobs 1 --ibm-max-total-execution-time 300 \
    --ibm-receipt-dir receipts --allow-ibm-hardware \
    --out results/ibm.csv
```

**That command submits a paid hardware job only when `--allow-ibm-hardware` is
explicitly supplied.** Without `--allow-ibm-hardware` (or `allow_hardware=True`
in `solve_bqm_ibm()`), live non-local hardware submissions are refused before
contacting IBM Runtime; use `--ibm-dry-run` to validate options, planned job
count (`--ibm-max-jobs`, default 1), and cumulative execution cap
(`--ibm-max-total-execution-time`, default 300 s) without connecting. The
example angles are the saved `tiny_a`, lambda 7.5 Aer angles; they are not
asserted to work well on a device. Variables, Ising couplings, and shot records
are canonically ordered (matching PR #21's Aer path). `--qaoa-maxiter` applies
only to Aer. `--seed` seeds the IBM transpiler, not QPU measurements. Runtime
jobs disable gate/measurement twirling and dynamical decoupling for a direct
sampled-circuit comparison. `QAOA_time_sec` includes transpilation, client
preparation, submission, queue and results; it excludes exact references/BQM
construction and does not include earlier angle training. `QAOA_metadata`
retains the job ID, execution mode, angles, canonical variables, target width,
active physical qubits, layout, routed depth/gate counts, stage times and SDK
versions. Service usage fields retain their original names and status: they
measure service accounting, not bare circuit duration. Missing usage stays
unmeasured; local SDK placeholder zeros are not reported as QPU timings.

Direct calls to `solve_bqm_ibm()` raise `ValueError` for oversized BQMs or
excessive routed depth before submission, and local simulation is capped at 24
logical **and active routed** qubits. In multi-case `run_benchmark.py` batches,
a case whose compiled QUBO exceeds the binding qubit limit skips only its QAOA
pass (matching Aer) so other solvers/baselines and remaining cases complete.
For live CLI hardware runs, durable uniquely named receipt JSONs (including
the job ID, canonical variables, and BQM SHA-256 digest) are always written
atomically immediately after submission — defaulting to
`<dirname(--out)>/ibm_receipts` unless `--ibm-receipt-dir` overrides the
directory — so repeated runs never overwrite prior paid receipts. Remote
polling backs off from 5 s up to 30 s, tolerates up to 10 consecutive transient
status-poll errors before failing cleanly (preserving the job ID and receipt),
and `--ibm-timeout` defaults to `0` (`result_timeout_sec=None`) so queued paid
jobs wait without timing out locally. A finite timeout, poll-error limit, or
interrupt never cancels or resubmits the remote job; retrieve and score
completed paid jobs later via `retrieve_bqm_ibm()` or
`run_benchmark.py --qaoa-engine ibm --ibm-resume <receipt.json>`.
The separate service execution cap excludes queue time. No live account or
hardware was used to validate this implementation. Tests use actual SDK
[local mode](https://quantum.cloud.ibm.com/docs/en/guides/local-testing-mode)
with Aer, `GenericBackendV2`, and a bundled fake backend, plus mocked non-local
backends, while forbidding HTTP requests.

[profile_ibm_resources.py](profile_ibm_resources.py) only builds and routes
circuits against bundled Sherbrooke (127 qubits) and Torino (133 qubits)
snapshots. It never creates a service or samples a circuit:

```bash
python profile_ibm_resources.py --case testcases/tiny_a.flow:1:10 \
    --case testcases/50.planarflow:5:10 --seed 0 --out results/ibm_fit.json
```

Each row retains input and snapshot hashes, controls, timing and either a routed
resource count or an explicit `too_wide` / `too_deep` refusal. Every routed
instruction is checked against the target, including coupling direction. These
historical snapshots establish offline routing fit for the supplied cohort, not
present-day device availability, noise tolerance or successful optimization.
QPU and execution times remain unmeasured. Run under an outer wall-time/memory
limit for larger studies.

The [saved routing study](results/ibm_snapshot_resources.json) and
[run manifest](results/ibm_snapshot_resources.manifest.json) cover all four tiny
cases, nine tracked medium cases, and `50.planarflow` on both snapshots. At
`p=1`, lambda 10, seed 0 and optimization level 1 with canonical variable order,
11 of 14 cases route on each:

| Snapshot | Largest fitted case in this cohort | Logical / active physical qubits | Routed depth | Two-qubit gates | Transpilation seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| Sherbrooke, 127 qubits | `planar_13_s0`, budget 3 | 116 / 119 | 966 | 1596 | 0.091 |
| Torino, 133 qubits | `planar_13_s0`, budget 3 | 116 / 121 | 723 | 1584 | 0.081 |

Both reject the 142-variable k-NN and 149-variable ER cases, and the
912-variable `50.planarflow` QUBO, before transpilation. Thus this formulation of
the 50-node case cannot fit either snapshot without decomposition or a different
encoding. The chosen penalties and fixed angles define a routing experiment;
they are not a certified penalty window or optimized solution. These are single
compilations in case order, with first-call imports included and no warmup, so
timings are observations rather than a compiler speed comparison. The study
finished within its 300-second/8-GiB bound; no circuit was executed.


The same QUBO the annealer samples can be solved with a penalty-QAOA, written
twice: once in Qiskit ([qaoa_qiskit.py](qaoa_qiskit.py), Aer simulators) and
once in CUDA-Q ([qaoa_cudaq.py](qaoa_cudaq.py)). Issues #3 and #16 start
here. Both build the Ising form of `nip_to_qubo()`'s QUBO through
[qaoa_common.py](qaoa_common.py), use the standard X mixer, train the angles
with COBYLA against the exact expectation value, and score the trained state
the same way:

```
python qaoa_qiskit.py testcases/tiny_a.flow --budget 1 --reps 2
python qaoa_cudaq.py  testcases/tiny_a.flow --budget 1 --reps 2
```

Each prints the expected QUBO energy, the probability of measuring the
ground state and of measuring an optimal interdiction (exact, from the
statevector), and the best surviving flow among the shots before and after
the same greedy repair the annealer passes use. The uniform superposition's
scores and the greedy baseline are printed alongside. `--json` saves the
result. Lambda is `auto` by default: the midpoint of its exact window, as
in `run_benchmark.py`. A budget with an empty window is refused, because no
lambda makes the ground state the answer.

[run_qaoa_benchmark.py](run_qaoa_benchmark.py) runs depths p = 1, 2, 3 over
the six rows of `results/sample_results_sa.csv` and writes
[results/qaoa_tiny.csv](results/qaoa_tiny.csv); its docstring has the exact
command. It also scores the angles trained on the first row, reused unchanged
on every other row, which is the baseline for parameter transfer (#16). The
QAOA section of [notebooks/analysis.ipynb](notebooks/analysis.ipynb) puts
these results next to simulated annealing and greedy. A rerun is close to the
committed file but not bit-identical: Aer's multithreaded simulation can sum
in a different order, so COBYLA can end a few 1e-5 away in the angles. In two
runs, the exact scores agreed to 1e-5 and the shot estimates of P(optimal) to
0.02.

The two backends prepare the same state for the same angles, and the tests
check both against an independent numpy simulation. The angles are ordered
`[beta..., gamma...]`, the order of Qiskit's `qaoa_ansatz()` and of
`qaoa_training_pipeline`. The Hamiltonian is scaled to coefficients of at
most 1, so angles are comparable across instances with different capacities
and lambdas, which parameter transfer (#16) needs.

Limits:

- Statevector simulation of the full `V + 3E - 2`-qubit QUBO caps the exact
  scores at 24 qubits, which means the `tiny_*` instances (14 to 22 qubits).
  Larger problems use matrix product states (next section).
- CUDA-Q's CPU simulator (`qpp-cpu`) is much slower than Aer: 0.3 to 1
  second per evaluation at 14 qubits, against milliseconds for Aer. It is
  faster with `OMP_NUM_THREADS=1` at these sizes. On a GPU, pass
  `--target nvidia`, or `--target tensornet-mps` for more qubits.

## Parameter transfer and regularized warm starts

[qaoa_transfer.py](qaoa_transfer.py) transfers schedules at a fixed depth
through IBM's `TransferTrainer`; [qaoa_gat.py](qaoa_gat.py) adapts the
[MIS GAT training path](https://github.com/jxsoortha/QAOA-Parameter-Transfer-via-GAT)
to NIP. Both return `[beta..., gamma...]` for the normalized Hamiltonian
above, without optimizing a circuit on the target. The IBM dependency is
pinned to the `provide_params()` API tested here.

The GAT reads the directed flow network: source/sink flags, in/out degrees
and capacity sums at nodes; capacity, direction and ownership on arcs;
size, budget fraction, lambda and capacity scale at graph level. Fixed
boundary arcs remain visible but cannot be interdicted. Three GATv2 layers
and mean pooling classify a graph into a donor schedule. The training-only
transfer-energy profiles are clustered, with a medoid schedule per cluster.
IBM uses nearest graph-level features standardized on the donor bank.
Neither method averages periodic angles.

Install the optional dependencies with Python 3.11 or newer and run the
controlled comparison:

```bash
pip install -r requirements.txt -r requirements-qaoa.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-transfer.txt
OMP_NUM_THREADS=1 python run_parameter_transfer.py --out results/parameter_transfer.csv
```

The default experiment trains on 12 weighted two-route networks with four
vertices, then freezes all models and evaluates six unseen five-vertex
networks at depths 1 and 2. Cases have budget 1 and are conditioned on a
nonempty penalty window; greedy is therefore exact on this cohort. Raw
energy and probability scores distinguish the quantum methods even when
repair returns the optimum for all of them. It compares per-instance COBYLA, the first fixed
donor, IBM transfer, GAT transfer, and a regularized warm start with a pooled
training schedule. The CSV reports exact QUBO approximation ratios, energy
gap closed, optimal-interdiction probability, raw feasibility and repaired
flow. Training times, every graph and donor angle, and GAT checkpoints are
saved alongside it. Output files are never overwritten. These small graphs
test the transfer workflow; they do not establish performance on hard NIP
instances. Split by graph before adding other budgets to a training bank.

The completed [60-row comparison](results/parameter_transfer.csv), its
[graph and donor record](results/parameter_transfer.json), and the two GAT
checkpoints are saved in `results/`. At depth 2, mean energy-gap closure
over the same six targets is 0.6528 for the fixed donor, 0.6511 for IBM,
0.6621 for GAT, 0.6695 for target-trained QAOA, and 0.8610 for the warm
start. The warm start has lower mean optimal-interdiction probability than
target-trained QAOA (0.1183 versus 0.1377), despite its better energy.
All 60 rows reach the exact flow after repair, as does greedy from scratch.
Transfer uses no target quantum-angle optimization evaluations, but model
training, exact penalty selection and warm-start classical setup still cost
work. The results come from one split and seed, not a generalization study.

[qaoa_warm_start.py](qaoa_warm_start.py) adapts the regularized product state
and tilted mixer of [RWS-QAOA](https://arxiv.org/abs/2603.10191) to the NIP
minimization Hamiltonian. The regularization strength is in normalized
Hamiltonian units and is separate from the budget penalty. Its fixed
schedule is trained on the small NIP graphs, not copied from Max-Cut.
Only the classical product-state optimization is repeated on a target.

`transferred_piece_solver(transfer)` supplies the callback expected by
`decomposition.solve_decomposed()`, using MPS and returning arcs in the
original graph. For example, with an `IBMTransfer` or `GATTransfer` model:

```python
from qaoa_transfer import transferred_piece_solver
from decomposition import solve_decomposed

solve_piece = transferred_piece_solver(transfer, max_qubits=156)
cuts, flow = solve_decomposed(graph, src, tgt, pieces, budgets, solve_piece)
```

Reload a saved training bank with
`load_donors('results/parameter_transfer.json', reps=1)` from `qaoa_transfer`,
then construct `IBMTransfer(donors)` or call
`GATTransfer.load('results/parameter_transfer.p1.gat.json', donors)`.

Each piece gets its own validated penalty window. An empty window is an
error, not a fallback to a different Hamiltonian. Window selection still
uses exact classical solves (Gurobi by default), so this integration does
not yet remove that scaling cost. The GAT and IBM dependencies are optional
and excluded from the core installation. Run their tests with
`REQUIRE_TRANSFER_BACKENDS=1 python -m pytest tests/test_parameter_transfer.py`.

## Mid-size instances and matrix-product-state QAOA

Between `tiny_c` (22 qubits) and `50.planarflow` (912) there were no
instances at all. [instances.py](instances.py) makes nine, in
[testcases/mid/](testcases/mid/): planar, Erdős–Rényi and k-NN networks
whose QUBOs have 39 to 149 variables, so each fits a 156-qubit IBM device.
They are seeded and reproducible, and
[results/mid_instances.csv](results/mid_instances.csv) lists their exact
optima for the 23 budgets worth benchmarking (λ window with an interior, and
flow left). On every one of those rows greedy is already optimal, and on 22
the optimal cut touches the source or sink: like the random `testcases/`
families, they exercise the machinery but are easy classically (#1).

Past 24 qubits, `qaoa_qiskit.py --method mps` simulates the circuit as a
matrix product state, with `--bond-dimension` capping it (approximate, but
polynomial). Qubits are then ordered by reverse Cuthill–McKee, which keeps
coupled variables close. Without that order, one 78-qubit evaluation had not
finished after ten minutes; with it a 40-qubit one takes 0.1 s. The exact
optimum and ground energy come from Gurobi (`--exact-backend gurobi`), and
the run is scored from shots and by `gap_closed`: the share of the energy
gap between the uniform state (0) and the ground state (1). That measure
replaces the approximation ratio, on which random guessing already scores
0.56–0.58.

```
python qaoa_qiskit.py testcases/mid/knn_11_2_s0.flow --budget 2 --reps 1 \
    --method mps --bond-dimension 32 --exact-backend gurobi --max-qubits 200
```

[run_qaoa_mid.py](run_qaoa_mid.py) runs every manifest row at depths 1 to 3
with the angles trained on `tiny_a` reused unchanged (parameter transfer,
#16). For comparison, it also trains the angles directly, at every depth, on
the rows of up to 81 qubits (`--train-max-qubits`).

[results/qaoa_mid.csv](results/qaoa_mid.csv) contains the completed run:
69 transferred-angle rows (all 23 cases at depths 1, 2 and 3), plus 30
directly trained rows (the ten cases of at most 81 qubits at those depths).
These use MPS bond dimension 32, 4096 shots and seed 0; the header identifies
the clean source commit and command. The simulations are approximate and
the instances are already solved optimally by greedy, so these rows show
simulator reach and angle-transfer behavior rather than a quantum advantage.

The saved `qaoa_mid.csv` predates the deterministic RCM-order fix and did
not record its variable permutation. Its original approximate energies and
timings are historical measurements; they are not exactly reproducible from
the seed alone, since Python hash randomization affected the old ordering.
New runs use stable integer labels for RCM and record the actual `variables`
order and framework versions. Regenerate into a separate file when comparing
new results; the historical CSV is retained unchanged.

## Benchmark results and plots

[network_interdiction_plot.py](network_interdiction_plot.py) draws the two
comparison figures (flow reduction and QUBO energy, each relative to the exact
optimum) from a results CSV. That CSV is produced by
[run_benchmark.py](run_benchmark.py), which runs the pipeline over a list of
`instance:budget:lambda` cases and writes one row per case.

A small sample is checked in, so the plotting script runs with no arguments and
no license or token:

```
python network_interdiction_plot.py
```

It reads [results/sample_results_sa.csv](results/sample_results_sa.csv) and
writes `sample_results_sa_flow_reduction.pdf` and
`sample_results_sa_qubo_energy.pdf` into the current directory (`--csv` and
`--outdir` change both). The sample covers the deliberately tiny
`testcases/tiny_*.flow` instances and only the simulated-annealing pass; its
`QA_*` columns are empty, and a solver whose columns are empty is skipped
rather than drawn as empty bars.

New benchmark CSVs record `SA_raw_feasible_count` and
`QA_raw_feasible_count`: the number of budget-feasible records among the
20 lowest-energy sampler records, or all records when fewer are returned.
`SA_raw_samples_examined` and `QA_raw_samples_examined` give the denominator.
Feasible means the decoded interdiction uses **at most B arcs**; this does
not assert feasibility of the QUBO's dual variables. A measured count of
zero is written as `0`; an unrun pass or an empty strict lambda window leaves
the diagnostics empty. A sampler returning no records raises a clear error.

Counts use **SampleSet records**, matching the best-20 selection used by
the repair, rather than weighting by `num_occurrences` or deduplicating
bitstrings. `SA_raw_samples` / `QA_raw_samples` retain JSON records with
rank, energy, occurrence count, interdicted arcs, surviving max flow and
budget feasibility. This lets the count and each cut's flow be audited.
Tied energies retain the sampler's record order.

For QA, “raw” means the logical samples returned by `EmbeddingComposite`
after unembedding and its chain-break handling, **before** the adapter's
classical steepest descent. The adapter continues to apply that descent
before the existing flow/energy and greedy-repair metrics, while copying each
originating raw record's `num_occurrences` onto its descended row (without
aggregating distinct raw records that descend to the same local minimum, so
legacy top-20 energy selection stays unchanged). Therefore the
`QA_pre_greedy_feasible_count`, `QA_pre_greedy_samples_examined` and
`QA_pre_greedy_samples` columns separately describe the actual repair input
pool, which can differ from raw QPU output. The equivalent `SA_pre_greedy_*`
columns equal the raw SA diagnostics because SA has no descent stage.
The legacy `QA_NIP(advantage1)` and `QA_QUBO(advantage1)` columns still measure
the post-descent pool; they must not be relabeled as raw QPU measurements.

[results/slide_instances_sa.csv](results/slide_instances_sa.csv) is the
same comparison on the nine instances behind the D-Wave slides (the original
D-Wave results were not stored), with Gurobi's optimum, simulated annealing,
and both baselines; the D-Wave column is empty. Its header records the exact
command that produced it. On those instances annealing followed by greedy
repair never beats plain greedy, and plain greedy reproduces the repaired
values reported on the slides, which were produced by a version of the repair
that ignored the annealer's sample (#12).
[notebooks/analysis.ipynb](notebooks/analysis.ipynb) is the results notebook:
one section per method, each built from committed results only (it runs no
solver and needs no license or token). Quality is the gap `f/f* - 1` of the
surviving max flow `f` to the exact optimum `f*` (approximation ratio minus
one, as in the quantum-preconditioning notebook). Its sections:

1. example networks with their optimal cuts, and QUBO size against the
   statevector, MPS and 156-qubit device limits;
2. Gurobi, greedy, SA + repair and random start + repair on the 27 large
   cases: a gap heat map and time against gap;
3. QAOA on the tiny instances and the parameter-transfer cohort, scored by
   where each state's probability goes: optimal plan, within budget, the
   empty plan, or over budget
   ([results/qaoa_outcomes.csv](results/qaoa_outcomes.csv), from
   [qaoa_outcomes.py](qaoa_outcomes.py)); a separate figure shows the expected
   best original-objective gap versus the number of independent measurements,
   with one line per QAOA depth and a uniform-random baseline
   ([results/qaoa_sample_quality.csv](results/qaoa_sample_quality.csv), from
   [qaoa_sample_quality.py](qaoa_sample_quality.py));
4. MPS QAOA at 39–149 qubits ([results/qaoa_mid.csv](results/qaoa_mid.csv));
5. decomposition of the large cases into four pieces or 156-qubit pieces
   ([results/decomposition_large.csv](results/decomposition_large.csv)).

The figures are drawn by [results_plots.py](results_plots.py) and saved to
[figures/](figures/). They carry no titles; the notebook text states each
takeaway. [tests/test_analysis_notebook.py](tests/test_analysis_notebook.py)
runs the notebook and checks every figure, and every number the text quotes,
against the raw CSVs. QAOA is not
scored by energy there: the budget penalty makes the empty plan a low-energy
state, so energy scores can rise while the proposed plans get worse.

The measurement-count figure uses `f/f* - 1` without repair. Over-budget
measurements receive the empty plan's gap (`maxflow/f* - 1`); they cannot
earn a better score by removing extra arcs. Each curve averages the exact
expected best gap over the same six tiny cases, with equal weight per case.
Error bars show ±1 SEM across cases (sample standard deviation divided by
the square root of six), rather than shot noise within a circuit.
This compares sampling quality, without accounting for training or execution
time. Regenerate its data from the saved angles (no retraining) with:

```
python qaoa_sample_quality.py --out results/qaoa_sample_quality.csv
```

The generator refuses to overwrite an existing file. The notebook itself
only reads the CSV and does not run a simulator.

Those historical CSVs predate the count columns and have no retained sample
records from which to recover them. They remain unchanged. The original QA
CSVs are still missing under #10 (`anurag-r20/Network-Interdiction#18`);
adding this instrumentation does not recover those runs, and no hardware rerun
was performed.

[results/raw_feasibility_sa.csv](results/raw_feasibility_sa.csv) is a fresh,
single-seed SA sample on three of those existing cases, with the selected
records retained. Its [manifest](results/raw_feasibility_sa.json) pins the
producing source commit (`8587ae93`), input hashes, versions, command and
resource limits (the subsequent QA-only post-descent `num_occurrences` fix in
`solve_qubo_via_dwave.py` does not affect the SA path).

| Instance (budget) | Raw budget-feasible / examined | Best feasible raw flow | Flow after repair |
| --- | ---: | ---: | ---: |
| `50.planarflow` (5) | 20 / 20 | 311 | 311 |
| `50_0.15.erdosflow` (5) | 20 / 20 | 393 | 393 |
| `50_5.2dnnflow` (4) | 0 / 20 | unavailable | 326 |

The last case illustrates why a count is useful: none of the selected raw
records respects the budget, even though repair produces a feasible result.
These three single runs validate the instrumentation; they do not establish
a size trend or reproduce the historical D-Wave experiments. All QA columns
remain empty. Audits independently recompute all 60 saved cuts' flows and
budget-feasibility flags.

### Regenerating the results CSV

The sample is reproducible on any machine, with no Gurobi license and no
D-Wave token:

```
python run_benchmark.py --exact brute --solvers sa \
    --case testcases/tiny_a.flow:1:auto \
    --case testcases/tiny_b.flow:1:auto \
    --case testcases/tiny_b.flow:2:auto \
    --case testcases/tiny_c.flow:1:auto \
    --case testcases/tiny_d.flow:1:auto \
    --case testcases/tiny_d.flow:2:auto \
    --out results/sample_results_sa.csv
```

`--exact brute` gets the `Opt_NIP`/`Opt_QUBO` columns by enumerating every edge
subset within the budget and by brute-forcing the QUBO's ground state with
`dimod.ExactSolver`. That costs `2**(3E + V - 2)` and is capped at 24 QUBO
variables, which is why the sample instances are as small as they are.

Every run also fills two classical baseline columns by default (issue #15):
`Greedy`, the surviving flow after cutting the single highest-impact arc `B`
times starting from nothing, and `Random_Greedy`, the best over 20 random
interdictions (each arc cut with probability `B/E`) after the same greedy
repair the annealer samples get. They hold the repair fixed and remove the
annealer's information, so an SA or QA result that does not beat them on an
instance contributed nothing measurable there. Both are free to compute;
`--baselines none` turns them off and `--seed` fixes the random one. On the
checked-in sample both baselines already reach the optimum on every row, so
the sample shows the format rather than separating SA from greedy.

Two additional baselines are opt-in:

```bash
python run_benchmark.py --exact brute --solvers sa --baselines greedy,random,lp \
    --case testcases/tiny_a.flow:1:auto --out /tmp/lp_comparison.csv
```

`lp` solves a **continuous LP relaxation** with SciPy/HiGHS, rounds each
interdiction variable at 0.5, and applies the same greedy budget repair used
for annealer samples. `LP_Round_Repair` is the surviving flow of that feasible
cut; `LP_lower_bound` is a lower bound, not a feasible solution. Both are in
flow-capacity units. `LP_time_sec` includes LP construction, solve and bound
verification; `LP_repair_time_sec` includes rounding, repair and final scoring.
The plot draws the feasible result alongside the other baselines. Historical
CSVs without these optional columns remain supported.

The LP minimizes `sum(c_e*z_e)` subject to `pi_u-pi_v <= x_e+z_e`,
`sum(x_e) <= B`, `pi_s=1`, `pi_t=0`, with every variable in `[0,1]`.
This is the projection of the McCormick linearization of the binary
min-cut/interdiction model. Relaxing integrality gives a lower bound; its
integrality gap can be large, as shown by
[Altner, Ergun and Uhan (2010)](https://doi.org/10.1016/j.orl.2009.09.013).
No approximation guarantee is claimed for rounding and repair.

The bound is independently reconstructed from HiGHS' inequality marginals.
For `A*v <= b`, box bounds `l <= v <= u`, and any `y <= 0`,
`b*y + min_{l<=v<=u} (c-A.T*y)*v` is a lower bound. We project the returned
duals to that sign, evaluate the expression using exact rational arithmetic
on the input numbers, and round the final float downward. Thus a numerical
dual-stationarity residual cannot silently turn an LP objective into an
invalid bound. `LP_objective` separately records the solver's primal value.

`--baselines lp,lagrangian` also runs the existing **binary Lagrangian**
search, requiring Gurobi. This is different from the LP relaxation: it
removes the budget constraint and adds `lambda*(sum(x)-B)` to the objective.
The search returns each iteration's multiplier, global solver lower bound,
objective, cut count and surviving flow in `Lagrangian_iterations` (JSON).
`Lagrangian_lower_bound` retains the best bound, subject to Gurobi's numerical
tolerances; `Lagrangian_Feasible` retains only budget-feasible incumbents and
is empty if none was found. The search uses `--gurobi-threads` threads
(default 8) and at most 100 iterations; midpoint selection need not maximize
the Lagrangian bound. Each case has a wall-time budget of
`--lagrangian-time-limit` seconds (default 60), and building each model
counts against it: the deadline is checked again just before each solve,
which gets only the time left then, and no solve starts once the budget is
spent. The budget is a soft limit. The search can still end after it,
because a model build or the max-flow check after a solve is not
interrupted, and Gurobi can run past its
[`TimeLimit`](https://docs.gurobi.com/projects/optimizer/en/current/reference/parameters.html#parameter:TimeLimit)
while it finishes a stopped solve and computes its result attributes. A
solve cut off by the limit still contributes its global
bound, which remains valid, and its incumbent if within budget; each
iteration's `status` is `OPTIMAL` or `TIME_LIMIT`. `Lagrangian_time_limited`
is `True` whenever the budget ended the search (even if every recorded solve
is `OPTIMAL`), `False` otherwise, and empty when the pass did not run.
`Lagrangian_time_sec` includes model construction and all iterations.

When any bound pass runs, `LP_lower_bound`, `Lagrangian_lower_bound` and
`Benders_lower_bound` are candidates for the shared bound. Each candidate is
first checked against the exact optimum `Opt_NIP`, the uncut flow `maxflow` and
every available feasible result. A candidate more than a rounding error above
any of them is contradicted, which points to a solver tolerance or a bug.
Instead of stopping the run, the row names each contradiction in
`Bound_conflicts` (for example `LP_lower_bound>Opt_NIP;LP_lower_bound>Greedy`),
keeps the raw value in the candidate's own column, and a warning is printed.
`Lower_bound` is the largest candidate that passes these checks, and is empty
when none does. Each available feasible SA, QA or baseline result `F` then gets
a `_gap` column `(F-Lower_bound)/F`, an upper bound on relative suboptimality
for this minimization problem, so no gap rests on a contradicted bound. Zero
flow has gap zero; unrun or infeasible results, and every result when
`Lower_bound` is empty, remain empty. These are gaps in **surviving flow**, not
the flow-reduction ratios plotted elsewhere.

`--baselines greedy,random,lp,lagrangian,benders` adds a **Benders baseline**
with a binary interdiction master solved by Gurobi and max-flow subproblems
solved by NetworkX. It accepts the nonnegative integer capacities used in
`.flow` files. `Benders` is the best feasible surviving flow,
`Benders_lower_bound` is the master lower bound, and `Benders_status` is
`optimal`, `time_limit`, `iteration_limit` or `interrupted`. A limited run
still returns its feasible incumbent and available lower bound; it does
not become an exact reference. The bound participates in the shared
`Bound_conflicts` / `Lower_bound` check and `_gap` columns. In
`network_interdiction_plot.py`, rows with `Benders_status == optimal` plot
under `Benders`, while non-optimal rows (`time_limit`, `iteration_limit`,
`interrupted`) plot separately as a hatched `Benders (unconverged)` series so
incomplete incumbents are never conflated with converged optima. Unrun Benders
columns remain empty.

```bash
python run_benchmark.py --exact brute --solvers sa \
    --baselines greedy,lp,benders --benders-time-limit 60 \
    --benders-max-iterations 1000 --case testcases/tiny_a.flow:1:auto \
    --out /tmp/benders_comparison.csv
```

The master minimizes `eta` over binary `x`, with `sum(x) <= B` and
`eta >= 0`. For any feasible original-network flow `f` of value `v`, add
`eta >= v - sum(f_e*x_e)`. To see validity, take any source–sink cut: its
surviving capacity is at least its surviving forward flow, which is at
least `v - sum(f_e*x_e)` because backward flow is nonnegative and the sum
subtracts removed flow over *all* arcs. The min-cut theorem gives the bound
on surviving max flow. A maximum flow after the current interdiction has
zero flow on removed arcs, making its inequality tight at that interdiction.
Thus exact master solves and complete cut generation converge over the
finite binary set. This argument is specific to maximum-flow interdiction;
[Israeli and Wood (2002)](https://doi.org/10.1002/net.10039) treats
shortest-path interdiction, and this implementation does not reproduce its
algorithm or supervalid inequalities.

`Benders_iterations` counts master solves; `Benders_history` records each
completed candidate's bounds, feasible flows, elapsed time and master status.
`Benders_interdicted_edges` records the final feasible cut as JSON so its
surviving flow can be independently recomputed.
`Benders_time_sec` includes model construction, all master solves and all
max-flow subproblems. Masters honor `--gurobi-threads` (default 8) and use zero
requested MIP gap; their bounds and stopping comparisons remain subject to
Gurobi's numerical tolerances (stopping tolerance
`min(0.1, max(1e-6, 1e-9 * max(1, upper)))`). The default limits are 60 seconds
and 1000 master solves per pass. The wall limit is cooperative: a NetworkX
max-flow call in progress may overrun it, after which no further solve starts. Exact reference and
other baseline passes have their own timing and are outside that allowance.
For timing comparisons, `Gurobi_total_time_sec` includes the monolithic
trajectory model's construction, solve and final flow scoring;
`SA_total_time_sec` includes QUBO construction, sampling and postprocessing.
The existing `Gurobi_time_sec` remains solver-only for compatibility.
`Reference_time_sec` separately records exact reference/QUBO verification
and any auto-lambda calibration; do not treat this setup work as free when
reporting the complete QUBO pipeline cost. These columns exclude graph-file
loading, and the total solve times include their usual diagnostic output.
The complete same-instance per-family comparison remains work under #15.

The saved [three-family sample](results/classical_baselines_sample.csv)
runs these methods on the same three existing slide cases, using the
command and environment recorded in its
[manifest](results/classical_baselines_sample.json). Surviving flow is
minimized; all three Benders runs closed their bound gaps.

| Instance (budget) | Exact | SA + repair | Greedy | LP + repair | Benders [lower, upper] | Master solves |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| `50.planarflow` (5) | 276 | 311 | 276 | 276 | [276, 276] | 9 |
| `50_0.15.erdosflow` (5) | 358 | 393 | 358 | 358 | [358, 358] | 6 |
| `50_5.2dnnflow` (4) | 165 | 326 | 165 | 165 | [165, 165] | 9 |

One-run elapsed seconds, rounded here only for readability:

| Instance | Gurobi total | SA total | Greedy | LP + repair | Benders total | Reference/calibration |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `50.planarflow` | 0.022 | 24.338 | 2.482 | 0.016 | 0.111 | 0.312 |
| `50_0.15.erdosflow` | 0.028 | 28.116 | 3.296 | 0.015 | 0.049 | 0.376 |
| `50_5.2dnnflow` | 0.027 | 31.562 | 2.281 | 0.017 | 0.075 | 0.311 |

The sample uses eight Gurobi threads, one thread for the listed numerical
libraries, and SA seed 0 with 2500 reads and the installed sampler's 1000
sweeps default. There is one run per case and no dedicated warmup; references
run first in the same process. These easy cases also have exact LP bounds
and optimal greedy solutions. They validate execution and saved-cut scoring,
not hardness, statistical timing differences, scaling or a speedup.
Its manifest pins producing commit `9c6feeaf` (which ran with the same default
8 threads and closed all three gaps cleanly; regenerating the 50-node sample
after subsequent `--gurobi-threads`, stopping-boundary, and `Bound_conflicts`
hardening requires a full Gurobi license beyond the pip size limit).
The CSV leaves hardware and other unrun methods empty. Decomposition and
the remaining same-instance baselines are still needed for #15's full table.

A real run needs the licensed tools:

```
python run_benchmark.py --exact gurobi --solvers sa,qa \
    --case testcases/50.planarflow:10:auto \
    --out result_dwave_planar.csv
```

`--exact gurobi` takes the exact columns from `solve_nip_gurobi()` and
`gurobi_verify_parameters()` (Gurobi license required), and `--solvers sa,qa`
adds the QPU pass (D-Wave Leap token required). Both are described under
[Setup](#setup) above.

The third field of each `--case` is the cardinality penalty coefficient, passed
to `nip_to_qubo()` as `(lambda, lambda+1)`. It is not a free parameter: only a
window of coefficients makes the QUBO ground state the optimal interdiction,
and outside it every ratio in the row would be measured against the wrong
target. Write `auto` to have `run_benchmark.py` compute that window exactly
from the optimal flow at neighbouring budgets and use its midpoint (issue #2;
the derivation is in the `run_benchmark.py` docstring). The chosen value and
the window are recorded in the `lambda`, `lambda_lo` and `lambda_hi` columns.
The window is often only about one unit wide on the benchmark instances. It
has no strict interior when `lambda_lo > lambda_hi` (the budget lies above
the lower convex envelope of optimal flow) or `lambda_lo == lambda_hi`
(other cut counts tie at the only candidate lambda, even for a convex flow
curve). Neither case guarantees exactly B cuts, so the row keeps the exact
optimum and the baselines but no QUBO or solver columns. With a hand-picked
number instead, `run_benchmark.py` still checks that the exact QUBO optimum
decodes to an optimal interdiction and refuses to write the row otherwise.

### Budget-preserving XY mixer

The Aer backend also supports a fixed-Hamming-weight XY mixer on the x
register, with either a feasible basis state or a bounded dense Dicke start.
The other variables keep X mixing and a cut-link penalty. See the
[formulation, API, resource guards and comparison protocol](docs/qaoa_xy.md).
`run_xy_comparison.py` compares it with penalty QAOA and SA using the same
original MILP references and shot/repair scorer. This is a simulator feature;
IBM Runtime remains on the existing penalty ansatz.

### Certified squared penalties and Lean arithmetic lemmas

The linear model remains the default. `certified_squared_qubo()` in
[`certified_penalties.py`](certified_penalties.py) offers an explicit alternative:
λ=β=1+sum(capacities) guarantees exact-budget feasibility for integer-capacity
instances, including budgets with an empty linear window. It adds all pairwise
interdiction couplings, so it trades sparse structure for an unconditional
sufficient encoding. The [derivation and Lean project](proofs/README.md) explain
the formalization boundary explicitly: `proofs/NIPPenalties.lean` machine-checks
the local single-arc Boolean identities and abstract real-arithmetic/secant
lemmas (dual-exchange inequality, strict linear window vs. exposed lower support,
squared cardinality gap, and simultaneous separation), while the graph, cut,
multi-arc QUBO sum, and compilation bridges are prose derivations corroborated by
exhaustive small-graph tests in `tests/test_certified_penalties.py`. The helper
validates integer capacities and the binary64 coefficient-mass range; arbitrary
hand-chosen coefficients carry no certificate.
