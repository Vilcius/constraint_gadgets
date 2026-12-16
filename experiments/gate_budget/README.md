# Gate-Budget Comparisons

The benchmark allocates PC-QAOA layers using the total logical gate count of one-layer QAOA+ or five-layer GM-QAOA. Counts include state preparation and use the common gate set defined in the paper. PC-QAOA receives the largest whole number of layers within each budget. The one-layer QAOA+ comparison retains the 133 minimum-one-layer exceptions.

## Implementation

- [budgets.py](budgets.py) defines the layer allocations.
- [simulator.py](simulator.py) implements NumPy statevector evolution and adjoint gradients.
- [optimization.py](optimization.py) provides warm-start Adam optimization.
- [analysis.py](analysis.py) and [gm_analysis.py](gm_analysis.py) summarize the two comparisons.

Run the variational comparisons from the repository root.

```bash
uv run python experiments/run_gate_budget_stateprep.py run --reference-method qaoa_plus --workers 2 --threads 6
uv run python experiments/run_gate_budget_stateprep.py run --reference-method gm_qaoa --workers 2 --threads 6
```

The linear-ramp comparisons use the same layer allocations and the fixed schedule in [../linear_ramp/config.json](../linear_ramp/config.json), with cost amplitude 1.6, mixer amplitude 0.9, and initial-state energy standard-deviation normalization. The parameters are shared across both reference budgets.

```bash
uv run python experiments/run_linear_ramp.py run --reference-method qaoa_plus --workers 2 --threads 6
uv run python experiments/run_linear_ramp.py run --reference-method gm_qaoa --workers 2 --threads 6
```

## Saved Results

The saved comparisons are under [../results/gate_budget/](../results/gate_budget/), [../results/linear_ramp_qaoa_p1/](../results/linear_ramp_qaoa_p1/), and [../results/linear_ramp_gm_p5/](../results/linear_ramp_gm_p5/). The fixed dataset is [../artifacts/manifest.json](../artifacts/manifest.json).

[../../notebooks/03_gate_budget_and_linear_ramp.ipynb](../../notebooks/03_gate_budget_and_linear_ramp.ipynb) reads the saved results. To reproduce the paper figures and tables, run `uv run python reproduce.py all`.
