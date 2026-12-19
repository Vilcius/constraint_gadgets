# Benchmark Experiments (`experiments/`)

This folder holds the fixed 500-COP benchmark dataset, experiment runners, logical gate-count scripts, gate-budget and linear-ramp implementations, and saved raw results used in Section 6 and Appendices C through F of the paper.

## Key Files and Subdirectories

| Path | Description |
| --- | --- |
| [artifacts/manifest.json](artifacts/manifest.json) | Fixed 500-COP dataset manifest (constraints, objectives, optimal solutions, structural partitions, and seeds). |
| [config.json](config.json) | Shared benchmark settings ($p = 1,\dots,5$, 10 restarts, 50 Adam steps, learning rate $0.01$, 10,000 shots). |
| [generate_dataset.py](generate_dataset.py) | Generates or audits the 500-COP manifest (`--check`). |
| [run_pcqaoa_stateprep.py](run_pcqaoa_stateprep.py) | Equal-layer PC-QAOA runner using exact `StatePrep` on small-support weighted/quadratic gadgets. |
| [run_penaltyqaoa.py](run_penaltyqaoa.py) | Equal-layer PenaltyQAOA runner. |
| [run_qaoa_plus.py](run_qaoa_plus.py) | Equal-layer QAOA+ runner. |
| [run_gm_qaoa.py](run_gm_qaoa.py) | Equal-layer GM-QAOA runner. |
| [run_gate_budget_stateprep.py](run_gate_budget_stateprep.py) | Variational gate-budget PC-QAOA runner ($\mathrm{PC\text{-}QAOA}^{\mathrm{V\text{-}GB}}$). |
| [run_linear_ramp.py](run_linear_ramp.py) | Non-variational linear-ramp gate-budget PC-QAOA runner ($\mathrm{PC\text{-}QAOA}^{\mathrm{LR\text{-}GB}}$). |
| [compute_resources.py](compute_resources.py) | Logical gate-count estimation for PC-QAOA, QAOA+, and PenaltyQAOA. |
| [gm_analysis.py](gm_analysis.py) | Logical gate-count estimation for GM-QAOA. |
| [paper_reproduction.py](paper_reproduction.py) | Data loader and plotting functions used by [reproduce.py](../reproduce.py) and [notebooks/01_paper_figures_and_tables.ipynb](../notebooks/01_paper_figures_and_tables.ipynb). |
| [gate_budget/README.md](gate_budget/README.md) | Gate-budget allocation rules, NumPy statevector simulator, and simulator details. |
| [linear_ramp/](linear_ramp/) | Linear-ramp schedule ($g_\ell = \frac{1.2}{\sigma_i}\frac{\ell}{p_i}$, $d_\ell = 0.9\frac{p_i - \ell + 1}{p_i}$), simulator, and 100-COP test split (`calibration_split.json`). |
| [calibration/](calibration/) | Linear-ramp calibration code, candidate grids, stage results, and held-out test data (Appendix E). |
| [circuit_resources/](circuit_resources/) | Ancilla-free logical gate counts, depth, two-qubit depth, and routed resources on line and grid connectivity (Section 6.2.2, Table 10). |
| [partition_comparison/](partition_comparison/) | Comparison of alternative constraint partitions on the 250 overlapping COPs (Appendix F.1). |
| [results/](results/) | Saved 500-COP optimization results and logical resource tables. |

## Running Commands

Run all commands from the repository root using `uv run`:

```bash
# Audit the fixed 500-COP dataset
uv run python experiments/generate_dataset.py --check

# Equal-layer runs (replace 'run' with 'smoke', 'resume', or 'status')
uv run python experiments/run_pcqaoa_stateprep.py run --workers 2 --threads 6
uv run python experiments/run_penaltyqaoa.py      run --workers 2 --threads 6
uv run python experiments/run_qaoa_plus.py        run --workers 2 --threads 6
uv run python experiments/run_gm_qaoa.py          run --workers 2 --threads 6

# Logical gate counts
uv run python experiments/compute_resources.py
uv run python experiments/compute_resources.py --stateprep-only
uv run python -m experiments.gm_analysis --limit 0 --timeout 120

# Ancilla-free circuit resources and partition comparison (see each folder's README)
uv run python -m experiments.circuit_resources.analysis --verify
uv run python -m experiments.partition_comparison.analysis --verify

# Gate-budget variational and linear-ramp runs
uv run python experiments/run_gate_budget_stateprep.py run --workers 2 --threads 6
uv run python experiments/run_linear_ramp.py run --reference-method qaoa_plus --workers 2 --threads 6
uv run python experiments/run_linear_ramp.py run --reference-method gm_qaoa   --workers 2 --threads 6
```

Each worker processes one COP and exits to release memory. Optimizer parameters, Adam moments, and RNG states are checkpointed every ten steps and at restart and depth boundaries. Use `--shard-count N --shard-index I` to split a run across machines, then copy per-instance directories into the shared results folder.

## Reproducing Paper Figures and Tables

To regenerate the paper figures and summary tables from the saved results under `results/`, run `uv run python reproduce.py all` from the repository root or open [notebooks/01_paper_figures_and_tables.ipynb](../notebooks/01_paper_figures_and_tables.ipynb).
