# Linear-ramp calibration

This folder contains the code and results for the calibration in Appendix E. It uses the benchmark's [500 COPs](../artifacts/manifest.json), [training/validation/test split](../linear_ramp/calibration_split.json), and public simulator.

## Saved results

| Stage | Candidates | COPs | Evaluations |
|---|---:|---:|---:|
| Screen | 175 | 60 | 10,500 |
| Train | 16 | 300 | 4,800 |
| Refine | 46 | 300 | 13,800 |
| Wide | 91 | 300 | 27,300 |
| Validation | 6 | 100 | 600 |

All candidates are linear schedules. Screening, refinement and wide-search grids are saved in `inputs/`. The top 16 screening candidates advance to training. The six best candidates evaluated on all training COPs advance to validation. The inventory has 312 specifications, or 308 settings when parameters are rounded to 12 decimal places.

The selected schedule is `dea23ca882c7`:

- Cost amplitude: 1.2
- Mixer amplitude: 0.9
- Cost normalization: initial-state energy standard deviation
- Grover gap: 2
- No reduction in amplitude as depth increases

Its mean exact P(opt) is 0.3862883902 on validation and 0.3522137969 on the 100 held-out test COPs. Test results are not used to select the schedule.

Each stage includes run settings, source hashes, per-COP JSON results and summary CSVs. Calibration results contain exact and 10,000-shot metrics, energies and timings. Full distributions and counts were not saved for every calibration candidate. The separate `test/` folder includes angles, probabilities and counts. Source hashes and run identities describe the original runs.

## Check the saved results

Run these commands from the repository root. They do not rerun calibration.

```bash
# Show stage rankings and the selected schedule
uv run python -m experiments.calibration.analysis

# Check saved results, rankings and selection
uv run python -m experiments.calibration.analysis --verify

# Also replay a sample of saved candidates
uv run python -m experiments.calibration.analysis --verify --replay
```

## Rerun calibration

Choose a separate output directory. The runner will not write to the published `results/` folder. It uses two CPU workers and six threads per worker by default, with no angle optimization or circuit compilation.

```bash
uv run python -m experiments.calibration.runner run --output paper_outputs/calibration --workers 2 --threads 6
```

Review the validation results, then select the best candidate and run the held-out test:

```bash
uv run python -m experiments.calibration.runner select --output paper_outputs/calibration --candidate best
uv run python -m experiments.calibration.runner test --output paper_outputs/calibration --workers 2 --threads 6
uv run python -m experiments.calibration.analysis --results paper_outputs/calibration --verify
```

To run one stage, add `--stage screen`, `train`, `refine`, `wide` or `validation` to the `run` command. Later stages need the earlier results. Repeating a command resumes compatible saved work. New timings depend on the machine and do not replace the saved historical timings.
