# Calibrated Linear Ramp: Manuscript Handoff

The gate-budget notebooks now use the strict linear schedule below for exact-StatePrep PC-QAOA. It replaces the previous ramp in both comparisons: QAOA+ at one layer and GM-QAOA at five layers. The same schedule parameters are used in both comparisons. GM-QAOA budgets were not used for calibration.

## Formula and Circuit Convention

For the full PC-QAOA cost Hamiltonian H_C, including the unchanged penalty terms and slack register, let

$$\sigma_0=\sqrt{\langle\psi_0|H_C^2|\psi_0\rangle-\langle\psi_0|H_C|\psi_0\rangle^2},$$

where |psi_0> is the existing prepared initial state. At layer l=1,...,p, use

$$g_l=\frac{1.6}{\sigma_0}\frac lp,\qquad b_l=0.9\frac{p-l+1}{p}.$$

The cost evolution is exp(-i g_l H_C). Grover mixer operations use exp(i 2b_l P_j), where P_j projects onto a locally prepared feasible state. Free-wire mixers use exp(i b_l X), and the existing ordered XY mixing operations retain their generator convention. The factor of two for Grover rotations is part of the selected schedule. It changes rotation angles, not the circuit structure, constraint partition, or gate counts. It matches the nontrivial eigenvalue separation of a local X or XY operation; it does not assert equal spectra for the complete mixed drivers.

The code uses native cost angle gamma=2g_l because its cost unitary has a factor of one half. Native mixer parameters are 2*pi*b_l for the Grover preparation mixer, -2*b_l for RX, and b_l for the existing XY helper, which applies IsingXY(2*b_l). Zero initial-state variance falls back to the largest absolute nonidentity Hamiltonian coefficient, or one for a constant Hamiltonian.

These formulas also apply when p=1. Every such COP was reevaluated with these angles; optimized angles were not carried over. The allocated p still comes from the existing whole-circuit gate budget, including preparation. The minimum-one-layer exceptions remain flagged. There is no depth cap, angle optimization, or circuit JIT compilation.

## How the Parameters Were Determined

1. We used the original 500-COP dataset and the already defined QAOA+ one-layer gate budgets. The circuit, squared-residual penalties, slack encoding, and depth allocation were fixed throughout calibration.
2. We split the 50 canonical primary constraints by support size. At every support size 4–8, six primary constraints went to training, two to validation, and two to testing. All ten COPs using a primary constraint remained together. The resulting subsets contained 300 training, 100 validation, and 100 test COPs. The split seed was 20261206.
3. An initial screen tested 205 schedule specifications on 60 training COPs, one disjoint and one overlapping example for each training primary constraint. Sixteen candidates advanced to all 300 training COPs. We then tested 46 amplitude refinements and 121 wider follow-up specifications on those 300 COPs. Across the search there were 372 saved specifications, corresponding to 368 schedules after merging numerically equivalent floating-point settings.
4. We varied cost and mixer amplitudes, eight Hamiltonian normalizers, Grover rotation scale, ramp shape, and depth-dependent amplitude reductions. The normalizers included coefficient-based choices, initial-state energy standard deviation, and a spectral-range diagnostic. The latter enumerates the spectrum and was not selected for deployment.
5. Eight candidates advanced to the 100 validation COPs. Selection used mean exact P(opt), calculated using the known reference solutions of these small calibration problems. Among the strict linear candidates reaching validation, the initial-state-standard-deviation schedule with amplitudes 1.6 and 0.9 and doubled Grover rotation had the highest mean, 37.9157%.
6. The exploratory search also considered nonlinear schedules. A square-root schedule had a slightly higher validation mean, 38.3776%. We subsequently restricted the main presentation to strict linear schedules. Therefore, describe the adopted schedule as the highest-validation strict linear candidate tested, not the highest-scoring schedule of any form or a globally optimal schedule.
7. The selected strict linear schedule was evaluated on the 100 test COPs and transferred unchanged to the 500 extension COPs. Its QAOA+-budget research means were 34.2753% and 11.1259% exact P(opt), respectively. It was then evaluated afresh at the GM-QAOA five-layer budgets, without parameter retuning.

The search uses known optima for calibration and evaluation. The deployed formula uses only the initial state, cost Hamiltonian, and allocated depth; it does not use the optimum or select parameters separately for an evaluation COP. Initial-state variance is computed exactly from the simulated initial-state energy distribution here. At larger sizes it would need an efficient analytic calculation or estimation from initial-state measurements. It is not a cost-free coefficient normalization.

## Literature and Attribution

Montañez-Barrera and Michielsen, “Toward a linear-ramp QAOA protocol: evidence of a scaling advantage in solving some combinatorial optimization problems,” npj Quantum Information 11, 131 (2025), DOI: [10.1038/s41534-025-01082-1](https://doi.org/10.1038/s41534-025-01082-1). [Published PDF](https://publications.rwth-aachen.de/record/1016588/files/1016588.pdf).

The paper motivates linear schedules, calibrating endpoint amplitudes on representative instances, transferring parameters to other instances, and considering Hamiltonian normalization. Its driver is an X mixer. Our initial-state-variance normalization, mixed Grover/XY/X driver, doubled Grover rotations, and selected numerical amplitudes are adaptations investigated in our experiments. Do not attribute those choices directly to the paper.

## Suggested Short Description

We calibrated the cost and mixer amplitudes of a fixed linear schedule using the one-layer QAOA+ gate budgets. The original 500 COPs were partitioned by their canonical primary constraints into training, validation, and test subsets containing 300, 100, and 100 COPs, respectively. We compared coefficient-based and initial-state energy normalizations, ramp amplitudes, and mixer rotation scales. Among the strict linear candidates evaluated on validation, the largest mean optimal-solution probability was obtained using initial-state energy standard deviation for normalization, cost amplitude 1.6, mixer amplitude 0.9, and doubled Grover projector rotations. We fixed these settings for subsequent evaluation, including the five-layer GM-QAOA gate budgets. Each COP required a single circuit evaluation at its allocated depth, with no per-COP angle optimization.

## Interpretation to Preserve

- The original-all benchmark figures include COPs used for calibration. They are descriptive results for the benchmark, not an independent test of parameter generalization. Use the 100 held-out COPs for the stronger generalization check. The extension contains new COPs; 100 of them also use held-out primary constraints.
- The parameters were calibrated for QAOA+ budgets. The GM-QAOA-budget results test transfer to different allocated depths; they are not separately tuned GM-budget schedules.
- The calibrated ramp substantially improved aggregate P(opt) relative to the earlier ramp. The exploratory results showed that most of the advantage over QAOA+ came from disjoint COPs. Do not claim uniform improvement for overlapping problems or every problem size.
- Calibration computation and the use of reference optima must be distinguished from later execution with fixed angles. Removing angle optimization on an evaluation COP does not make calibration free or prove a quantum speedup.
- Mean plots use the existing pointwise 95% Student-t intervals across COPs and sampled metrics from 10,000 shots. Research selection used exact probabilities. Do not substitute exact means from the research report for sampled notebook values without labeling the change.
- The schedule in this handoff is strict linear, not square-root. Earlier manuscript descriptions using amplitudes 0.6/0.3 and maximum-coefficient normalization are now outdated for the main ramp curves.
- These results concern exact-StatePrep PC-QAOA. The trained-VCG runner retains the earlier schedule and is not automatically promoted by this change.

## Files for Writing

- `config.json`, `schedule.py`, `simulator.py`: exact settings and angle conversions.
- `calibration_candidates.csv`: all candidate specifications.
- `calibration_split.json`: frozen constraint-group split and screening IDs.
- `calibration_validation.csv`, `calibration_rankings.csv`: numerical selection evidence.
- `calibration_provenance.json`: research source identity, validation ranking, and selection details.
- `../results/gate_budget_linear_ramp_calibrated/pcqaoa_stateprep/`: original 500 COPs at QAOA+ p=1 budgets.
- `../results/gate_budget_linear_ramp_calibrated_gm_p5/pcqaoa_stateprep/`: original 500 COPs at GM-QAOA p=5 budgets.
- `../../extension/results/` has the corresponding two folders for the 500 extension COPs.
- `../results/gate_budget/figures/compact/qaoa_p1/` and `gm_p5/`: figures from the original notebook.
- `../../extension/results/gate_budget/figures/compact/`: figures from the combined original-plus-extension notebook.

The previous ramp data remain at their original paths. Neither notebook silently falls back to them if calibrated data are missing. No manuscript prose was changed by this integration.


## Completed Integration Results

The new main records use 10,000-shot sampled metrics, matching the notebooks.
Mean sampled P(opt) across all 500 COPs in each dataset is:

| Dataset | Reference Budget | Previous Ramp | Selected Linear Ramp |
|---|---|---:|---:|
| Original | QAOA+, p=1 | 15.6779% | 32.7421% |
| Original | GM-QAOA, p=5 | 14.0071% | 36.8648% |
| Extension | QAOA+, p=1 | 5.0029% | 11.1223% |
| Extension | GM-QAOA, p=5 | 7.5188% | 12.7994% |

`selected_results_summary.csv` provides sampled and exact P(opt), P(feas), and
AR_feas means for these comparisons. `integration_audit.json` verifies all four
sets of 500 results, their source identities, native angle conversions,
measurement distributions, and equivalence with the selected research schedule
where it was previously evaluated. The new runner reproduced the QAOA+-budget
research samples exactly on both datasets.
