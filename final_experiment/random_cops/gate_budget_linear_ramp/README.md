> The main gate-budget notebooks now use the selected strict linear schedule in
> `../calibrated_linear_ramp/`. This page documents the earlier schedule, whose
> saved results remain available. The StatePrep launch wrapper now selects the
> calibrated runner; the trained-VCG wrapper retains this earlier schedule.

# Gate-Budget Linear Ramp with Mixer-Specific Angles

This experiment changes the deterministic angle assignments of the existing
PC-QAOA circuits. It uses all 500 COPs and the existing one-layer QAOA+ gate
budgets. VCG and StatePrep variants have their own existing target depths. The
same preparations, partitions, penalty coefficients, slack registers, gate
operations and gate order are retained. Every COP is executed afresh, including
depth-one cases. There is no calibration or angle optimization.

## Schedule

For layer l=1,...,p, g=0.6*l/p and b=0.3*(p-l+1)/p. C is the largest absolute
nonidentity Pauli coefficient of the full cost Hamiltonian, including penalties
and slack terms, with C=1 when those coefficients vanish.

| Component | Native Angle | Evolution |
|---|---|---|
| Cost | 2*g/C | exp(-i*g*H/C) |
| Grover | pi*b | exp(+i*b*projector) |
| Free-qubit RX | -2*b | exp(+i*b*X) |
| XY | b passed to the existing mixer | exp(+i*b*(XX+YY)/2) per exchange |

The constants and ramp follow https://arxiv.org/html/2405.09169v3. Applying
this prescription to Grover and XY generators is an adaptation. Different
mixer generators have different spectra; these assignments do not establish
an adiabatic guarantee. No optimal-solution labels enter angle construction.

The separate NumPy adapter in `simulator.py` changes the angle passed to each
existing operation. The shared optimized-experiment simulator and core circuits
are unchanged. Circuits are not compiled. Each task executes only its target
circuit, then takes 10,000 shots; it does not optimize intermediate depths.

## Run Commands

Run one variant per machine for timing comparisons. From the repository root:

```bash
conda activate testWH
python final_experiment/random_cops/run_gate_budget_linear_ramp_pcqaoa.py run --workers 2 --threads 6
python final_experiment/random_cops/run_gate_budget_linear_ramp_stateprep.py run --workers 2 --threads 6
```

Replace `run` with `resume` to continue or skip completed work, or `status` to
read saved progress. `smoke` checks three COPs at their real target depths,
including depth one, a deep disjoint instance, and an instance with slack. Smoke
uses 1,000 shots and separate output directories. `export` refreshes the CSV.
`--shard-count N --shard-index I` splits a variant across separate output folders.
Configuration, source, dataset, budget, or environment changes reject a resume.

## Saved Results and Notebook

Full results are stored in:

- `../results/gate_budget_linear_ramp_mixer_scaled/pcqaoa/`
- `../results/gate_budget_linear_ramp_mixer_scaled/pcqaoa_stateprep/`

Each COP saves results, decision probabilities and counts, schedule angles, and
ordered native mixer-angle columns. The schedule's second column is generator
time b, not a shared native gate angle. The mixer columns follow the model's
mixer-preparation order and then its free wires. `mixer_kinds` identifies each
column. Repeat the native cost gamma over all cost terms to reproduce the gate
circuit with the model's existing multi-angle input layout. These columns are
fixed conversions, not separately optimized parameters.

A statevector checkpoint is saved every ten layers and at boundaries, with one
valid predecessor. Only the current statevector is checkpointed. Sampling is
seeded and resumed executions reproduce uninterrupted probabilities and counts.
Each task owns its output files; a run lock prevents two writers sharing a root.

The existing `../notebooks/gate_budget_results.ipynb` reads these results and
compares them with optimized gate-budget PC-QAOA and the uncompiled one-layer
QAOA+ reference. It never launches runs. The previous shared-native-angle ramp
is excluded. Use `PCQAOA_GATE_BUDGET_LINEAR_RAMP_MIXER_SCALED_RESULTS` to override
the result root. Figures use the notebook's Computer Modern fonts and method
colors; line styles identify optimized and scheduled angles. Figures export as
standalone PDF and PNG files with the prefix `linear_ramp_mixer_scaled_`.

Mean intervals are pointwise 95% Student-t intervals across common COPs. The
minimum-one-layer gate-overrun flags are retained. Timing comparisons distinguish
optimizer-update time from schedule-plus-forward time. A separate ramp run-time
figure includes preparation, sampling, metrics and measured checkpoint writes,
but excludes Python startup, final output writes and offline VCG training.

## Archived Experiment

The previous shared-native-angle results remain unchanged in
`../results/old/gate_budget_linear_ramp/`. Their figures and summary table are in
`../results/old/gate_budget/`. A notebook backup is saved with those results.
New run metadata and the active reader reject the old angle convention.
