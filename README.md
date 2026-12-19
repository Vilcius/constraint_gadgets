# Partitioned-Constraint QAOA (PC-QAOA)

This repository accompanies *Partitioned-Constraint QAOA (PC-QAOA): Structural State Preparation and Penalty Enforcement for Quantum Optimization*. The paper studies constrained binary combinatorial optimization problems (COPs) using a hybrid constraint-handling strategy. A greedy partitioning rule separates constraints into a pairwise disjoint-support structural subset, handled through exact feasible-state preparation circuits and feasibility-preserving mixers, and a residual subset enforced through logarithmic slack-variable penalty terms.

![PC-QAOA pipeline illustrating constraint partitioning, structural gadget preparation, and energetic enforcement](assets/pc_qaoa_pipeline.png)

The benchmark evaluates 500 constrained binary optimization problems with $n \in \{4,\dots,10\}$ decision variables, grouped into 50 primary-constraint clusters of ten instances each. The code compares PC-QAOA against a fully penalized baseline (PenaltyQAOA) and two fully structural baselines (QAOA+ and GM-QAOA). Experiments cover equal circuit depths ($p = 1,\dots,5$) as well as matched logical gate budgets using variational optimization ($\mathrm{PC\text{-}QAOA}^{\mathrm{V\text{-}GB}}$) and a fixed non-variational linear-ramp schedule ($\mathrm{PC\text{-}QAOA}^{\mathrm{LR\text{-}GB}}$).

## Setup

Use Python 3.11 with [uv](https://docs.astral.sh/uv/). Dependencies are pinned in [pyproject.toml](pyproject.toml) and locked in [uv.lock](uv.lock). A matching [requirements.txt](requirements.txt) is also provided for `pip`.

```bash
uv sync
```

With `pip` in a Python 3.11 virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt jupyterlab ipykernel
```

Reproducing the paper figures and tables reads the saved 500-COP results and does not run optimization or circuit synthesis.

## Repository Organization

<pre>
📦 constraint_gadgets/
│
├── 📄 <a href="README.md">README.md</a>                                         ← Project overview and commands
├── 📄 <a href="LICENSE">LICENSE</a>                                           ← Repository license
├── 📄 <a href="pyproject.toml">pyproject.toml</a>                                    ← uv project and pinned dependencies
├── 📄 <a href="uv.lock">uv.lock</a>                                           ← Lockfile (Python 3.11)
├── 📄 <a href="requirements.txt">requirements.txt</a>                                  ← Pinned pip requirements
├── 📄 <a href="reproduce.py">reproduce.py</a>                                      ← Script to reproduce paper figures and tables
│
├── 📁 <a href="assets/">assets/</a>                                           ← Figures displayed in this README
│   ├── 📄 <a href="assets/pc_qaoa_pipeline.png">pc_qaoa_pipeline.png</a>
│   ├── 📄 <a href="assets/main_solution_comparison.png">main_solution_comparison.png</a>
│   └── 📄 <a href="assets/gate_budget_comparison.png">gate_budget_comparison.png</a>
│
├── 📁 <a href="core/">core/</a>                                             ← Quantum circuits, solvers, and resource estimator
│   ├── 📄 <a href="core/README.md">README.md</a>
│   ├── 📄 <a href="core/constraint_handler.py">constraint_handler.py</a>                         ← Constraint parsing, classification, partitioning
│   ├── 📄 <a href="core/dicke_state_prep.py">dicke_state_prep.py</a>                           ← Dicke prep, XY mixers, flow-conservation prep
│   ├── 📄 <a href="core/constraint_state_prep.py">constraint_state_prep.py</a>                      ← Exact StatePrep for small-support constraints
│   ├── 📄 <a href="core/pc_qaoa.py">pc_qaoa.py</a>                                    ← PC-QAOA solver
│   ├── 📄 <a href="core/penalty_qaoa.py">penalty_qaoa.py</a>                               ← PenaltyQAOA baseline
│   ├── 📄 <a href="core/qaoa_plus.py">qaoa_plus.py</a>                                  ← QAOA+ baseline
│   ├── 📄 <a href="core/gm_qaoa.py">gm_qaoa.py</a>                                    ← GM-QAOA baseline
│   ├── 📄 <a href="core/qaoa_base.py">qaoa_base.py</a>                                  ← Shared QUBO/Ising mapping and circuit base
│   ├── 📄 <a href="core/resource_estimation.py">resource_estimation.py</a>                        ← Logical gate-count estimator (NISQ and FTQC)
│   ├── 📄 <a href="core/optimization.py">optimization.py</a>                               ← Warm-start Adam optimization helpers
│   ├── 📄 <a href="core/penalty_heuristics.py">penalty_heuristics.py</a>                         ← Penalty coefficient rules
│   ├── 📄 <a href="core/vcg.py">vcg.py</a>                                        ← Variational constraint gadget implementation
│   ├── 📄 <a href="core/storage.py">storage.py</a>                                    ← Atomic JSON/pickle task storage and hashing
│   └── 📄 <a href="core/figure_style.py">figure_style.py</a>                               ← Matplotlib figure styling helpers
│
├── 📁 <a href="experiments/">experiments/</a>                                      ← 500-COP benchmark code, dataset, and results
│   ├── 📄 <a href="experiments/README.md">README.md</a>
│   ├── 📄 <a href="experiments/config.json">config.json</a>                                   ← Benchmark parameters and seeds
│   ├── 📄 <a href="experiments/generate_dataset.py">generate_dataset.py</a>                           ← Generate or audit the 500-COP manifest
│   ├── 📄 <a href="experiments/run_pcqaoa_stateprep.py">run_pcqaoa_stateprep.py</a>                       ← Equal-layer PC-QAOA runner
│   ├── 📄 <a href="experiments/run_penaltyqaoa.py">run_penaltyqaoa.py</a>                            ← Equal-layer PenaltyQAOA runner
│   ├── 📄 <a href="experiments/run_qaoa_plus.py">run_qaoa_plus.py</a>                              ← Equal-layer QAOA+ runner
│   ├── 📄 <a href="experiments/run_gm_qaoa.py">run_gm_qaoa.py</a>                                ← Equal-layer GM-QAOA runner
│   ├── 📄 <a href="experiments/run_gate_budget_stateprep.py">run_gate_budget_stateprep.py</a>                  ← Variational gate-budget PC-QAOA runner
│   ├── 📄 <a href="experiments/run_linear_ramp.py">run_linear_ramp.py</a>                            ← Linear-ramp gate-budget PC-QAOA runner
│   ├── 📄 <a href="experiments/compute_resources.py">compute_resources.py</a>                          ← Logical resource counts (PC-QAOA, QAOA+, Penalty)
│   ├── 📄 <a href="experiments/gm_analysis.py">gm_analysis.py</a>                                ← Logical resource counts (GM-QAOA)
│   ├── 📁 <a href="experiments/circuit_resources/">circuit_resources/</a>                         ← Logical and routed circuit resources
│   ├── 📁 <a href="experiments/partition_comparison/">partition_comparison/</a>                      ← Alternative constraint partitions
│   ├── 📄 <a href="experiments/paper_reproduction.py">paper_reproduction.py</a>                         ← Data loading and plotting for paper figures/tables
│   ├── 📁 <a href="experiments/artifacts/">artifacts/</a>                                    ← Fixed 500-COP manifest (<a href="experiments/artifacts/manifest.json">manifest.json</a>)
│   ├── 📁 <a href="experiments/gate_budget/">gate_budget/</a>                                  ← Gate-budget allocation rules and simulator
│   ├── 📁 <a href="experiments/linear_ramp/">linear_ramp/</a>                                  ← Linear-ramp schedule, simulator, and test split
│   └── 📁 <a href="experiments/results/">results/</a>                                      ← Saved 500-COP simulation and resource outputs
│       ├── 📁 <a href="experiments/results/equal_layer/">equal_layer/</a>                      ← Equal-layer runs (4 methods, p=1..5)
│       ├── 📁 <a href="experiments/results/resource_estimates/">resource_estimates/</a>               ← Logical gate counts (QAOA+, PenaltyQAOA)
│       ├── 📁 <a href="experiments/results/stateprep_resource_estimates/">stateprep_resource_estimates/</a>     ← Logical gate counts (PC-QAOA)
│       ├── 📁 <a href="experiments/results/gm_resource_estimates/">gm_resource_estimates/</a>            ← Logical gate counts (GM-QAOA)
│       ├── 📁 <a href="experiments/results/gate_budget/">gate_budget/</a>                      ← Variational gate-budget results (V-GB)
│       ├── 📁 <a href="experiments/results/linear_ramp_qaoa_p1/">linear_ramp_qaoa_p1/</a>              ← Linear-ramp results, QAOA+ p=1 budget (LR-GB)
│       └── 📁 <a href="experiments/results/linear_ramp_gm_p5/">linear_ramp_gm_p5/</a>                ← Linear-ramp results, GM-QAOA p=5 budget (LR-GB)
│
├── 📁 <a href="notebooks/">notebooks/</a>                                        ← Analysis and figure-reproduction notebooks
│   ├── 📄 <a href="notebooks/README.md">README.md</a>
│   ├── 📄 <a href="notebooks/01_paper_figures_and_tables.ipynb">01_paper_figures_and_tables.ipynb</a>             ← Reproduces paper figures and tables
│   ├── 📄 <a href="notebooks/02_equal_layer_benchmark.ipynb">02_equal_layer_benchmark.ipynb</a>                ← Equal-layer breakdown and timings
│   └── 📄 <a href="notebooks/03_gate_budget_and_linear_ramp.ipynb">03_gate_budget_and_linear_ramp.ipynb</a>          ← Gate-budget and linear-ramp diagnostics
│
└── 📁 <a href="tests/">tests/</a>                                            ← Unit tests for state prep and Grover mixers
    ├── 📄 <a href="tests/README.md">README.md</a>
    ├── 📄 <a href="tests/test_flow_state_prep.py">test_flow_state_prep.py</a>
    ├── 📄 <a href="tests/test_flow_graph.py">test_flow_graph.py</a>
    └── 📄 <a href="tests/test_grover_decomp.py">test_grover_decomp.py</a>
</pre>

Folder guides describe the [core package](core/README.md), [benchmark experiments](experiments/README.md), [notebooks](notebooks/README.md), and [unit tests](tests/README.md).

## Main Results

### Equal-Layer Comparison ($p = 1,\dots,5$)

![Equal-layer comparison of PC-QAOA, QAOA+, GM-QAOA, and PenaltyQAOA across layers and problem sizes](assets/main_solution_comparison.png)

### Gate-Budget Comparisons (1-Layer QAOA+ and 5-Layer GM-QAOA Budgets)

![Gate-budget comparison of variational and linear-ramp PC-QAOA against 1-layer QAOA+ and 5-layer GM-QAOA](assets/gate_budget_comparison.png)

Mean values and pointwise 95% Student-$t$ confidence-interval half-widths across all 500 COPs:

| Study (500 COPs) | Method | $\mathrm{AR}_{\mathrm{feas}}$ | $P(\mathrm{feas})$ | $P(\mathrm{opt})$ |
| --- | --- | --- | --- | --- |
| Equal layers ($p=5$) | PC-QAOA | $0.7198 \pm 0.0151$ | $0.9548 \pm 0.0101$ | $0.2573 \pm 0.0264$ |
| Equal layers ($p=5$) | QAOA+ | $0.8065 \pm 0.0131$ | $1.0000 \pm 0.0000$ | $0.3514 \pm 0.0353$ |
| Equal layers ($p=5$) | GM-QAOA | $0.8547 \pm 0.0089$ | $1.0000 \pm 0.0000$ | $0.3801 \pm 0.0300$ |
| Equal layers ($p=5$) | PenaltyQAOA | $0.5031 \pm 0.0095$ | $0.2341 \pm 0.0153$ | $0.0116 \pm 0.0018$ |
| 1-layer QAOA+ budget | $\mathrm{PC\text{-}QAOA}^{\mathrm{V\text{-}GB}}$ | $0.7240 \pm 0.0187$ | $0.9190 \pm 0.0155$ | $0.3411 \pm 0.0306$ |
| 1-layer QAOA+ budget | $\mathrm{PC\text{-}QAOA}^{\mathrm{LR\text{-}GB}}$ | $0.7547 \pm 0.0165$ | $0.9177 \pm 0.0155$ | $0.3428 \pm 0.0277$ |
| 1-layer QAOA+ budget | QAOA+, $p=1$ | $0.6877 \pm 0.0160$ | $1.0000 \pm 0.0000$ | $0.1565 \pm 0.0292$ |
| 5-layer GM-QAOA budget | $\mathrm{PC\text{-}QAOA}^{\mathrm{V\text{-}GB}}$ | $0.7873 \pm 0.0172$ | $0.9635 \pm 0.0088$ | $0.4065 \pm 0.0325$ |
| 5-layer GM-QAOA budget | $\mathrm{PC\text{-}QAOA}^{\mathrm{LR\text{-}GB}}$ | $0.7790 \pm 0.0155$ | $0.9892 \pm 0.0038$ | $0.3487 \pm 0.0271$ |
| 5-layer GM-QAOA budget | GM-QAOA, $p=5$ | $0.8547 \pm 0.0089$ | $1.0000 \pm 0.0000$ | $0.3801 \pm 0.0300$ |

## Reproduce the Figures and Tables

Completed simulation outputs are saved under [experiments/results/](experiments/results/). From the repository root, run:

```bash
uv run python reproduce.py all
```

This writes the manuscript figures as PDF and PNG files and prints the summary tables, circuit resources, partition comparisons, dataset counts, held-out test metrics, and paired confidence intervals.

To inspect the figures and tables interactively, open JupyterLab:

```bash
uv run jupyter lab notebooks/
```

[notebooks/01_paper_figures_and_tables.ipynb](notebooks/01_paper_figures_and_tables.ipynb) reproduces the manuscript figures and tables. [notebooks/02_equal_layer_benchmark.ipynb](notebooks/02_equal_layer_benchmark.ipynb) and [notebooks/03_gate_budget_and_linear_ramp.ipynb](notebooks/03_gate_budget_and_linear_ramp.ipynb) provide additional diagnostics.

## Run Experiments

Running the full 500-COP simulations from scratch takes several hours across CPU workers. Use the saved results above unless you need to rerun or extend the benchmark. Replace `run` with `smoke` for a short test run, or use `resume` and `status` to continue or inspect an in-progress run.

Audit the fixed 500-COP dataset:

```bash
uv run python experiments/generate_dataset.py --check
```

Run the equal-layer benchmarks ($p = 1,\dots,5$, 10 restarts, 50 Adam steps, 10,000 shots):

```bash
uv run python experiments/run_pcqaoa_stateprep.py run --workers 2 --threads 6
uv run python experiments/run_penaltyqaoa.py      run --workers 2 --threads 6
uv run python experiments/run_qaoa_plus.py        run --workers 2 --threads 6
uv run python experiments/run_gm_qaoa.py          run --workers 2 --threads 6
```

Compute the manuscript circuit resources:

```bash
uv run python -m experiments.circuit_resources.runner logical --output paper_outputs/circuit_resources --workers 2 --threads 6
uv run python -m experiments.circuit_resources.runner route --output paper_outputs/circuit_resources --workers 2 --threads 6
uv run python -m experiments.circuit_resources.analysis --results paper_outputs/circuit_resources --write
```

The [circuit-resource guide](experiments/circuit_resources/README.md) and [partition-comparison guide](experiments/partition_comparison/README.md) include the remaining checks and rerun commands.

Run the gate-budget and linear-ramp studies:

```bash
uv run python experiments/run_gate_budget_stateprep.py run --workers 2 --threads 6
uv run python experiments/run_linear_ramp.py run --reference-method qaoa_plus --workers 2 --threads 6
uv run python experiments/run_linear_ramp.py run --reference-method gm_qaoa   --workers 2 --threads 6
```

Run the unit tests:

```bash
uv run python -m tests.test_flow_state_prep
uv run python -m tests.test_flow_graph
uv run python -m tests.test_grover_decomp
```

Additional runner options and multi-machine sharding are described in [experiments/README.md](experiments/README.md).

## Reproducibility

The dataset manifest ([experiments/artifacts/manifest.json](experiments/artifacts/manifest.json)) stores all 500 objective matrices, constraint sets, structural partitions, feasible sets, optimal solutions, and random seeds. Each saved result directory records its manifest hash, hyperparameters, optimizer settings, and 10,000-shot measurement metrics so benchmark figures and tables can be regenerated from the saved results.

## Citation

If you use this code in your work, please cite:

```bibtex
@article{wilkie2026pcqaoa,
  title={Partitioned-Constraint QAOA (PC-QAOA): Structural State Preparation and Penalty Enforcement for Quantum Optimization},
  author={Wilkie, Anthony and DeLise, Alexander and Del Real, Andrew and Herrman, Rebekah and Ostrowski, James},
  year={2026}
}
```
