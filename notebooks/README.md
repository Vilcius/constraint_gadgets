# Notebooks (`notebooks/`)

The notebooks in this folder read the saved 500-COP datasets, simulation outputs, and logical resource tables under [experiments/](../experiments/README.md). They do not run circuit optimization or synthesis.

## Launching JupyterLab

From the repository root:

```bash
uv sync
uv run jupyter lab notebooks/
```

## Contents

| Notebook | Description | Data Sources |
| --- | --- | --- |
| [01_paper_figures_and_tables.ipynb](01_paper_figures_and_tables.ipynb) | Reproduces the manuscript figures and summary tables, circuit resources, partition comparisons, dataset counts, held-out test metrics, and paired confidence intervals. Writes PDF and PNG figures. | `experiments/artifacts/manifest.json`, `experiments/results/equal_layer/`, `experiments/results/*resource_estimates/`, `experiments/results/circuit_resources/`, `experiments/results/partition_comparison/`, `experiments/results/gate_budget/`, `experiments/results/linear_ramp_*/`, `experiments/linear_ramp/calibration_split.json` |
| [02_equal_layer_benchmark.ipynb](02_equal_layer_benchmark.ipynb) | Detailed equal-layer ($p = 1,\dots,5$) breakdown for PC-QAOA, QAOA+, GM-QAOA, and PenaltyQAOA, including per-size resource curves and optimization timings. | `experiments/results/equal_layer/`, `experiments/results/circuit_resources/`, `experiments/results/*resource_estimates/` |
| [03_gate_budget_and_linear_ramp.ipynb](03_gate_budget_and_linear_ramp.ipynb) | Gate-budget diagnostics comparing $\mathrm{PC\text{-}QAOA}^{\mathrm{V\text{-}GB}}$ and $\mathrm{PC\text{-}QAOA}^{\mathrm{LR\text{-}GB}}$ under the one-layer QAOA+ and five-layer GM-QAOA budgets. | `experiments/results/gate_budget/`, `experiments/results/linear_ramp_*/` |

Manuscript Figure 1 (PC-QAOA pipeline diagram) and Appendix Figure 5 (flow-conservation circuit) are TikZ figures defined in LaTeX rather than data plots.
