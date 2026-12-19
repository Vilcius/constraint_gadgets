# Constraint-partition comparison

This folder contains the code for the partition comparison in Appendix F.1 and Table 11. It uses the benchmark's [500 COPs](../artifacts/manifest.json) and the saved [equal-layer PC-QAOA results](../results/equal_layer/pcqaoa_stateprep/).

## Method

For each of the 250 overlapping COPs, every maximal set of pairwise support-disjoint constraints is a candidate structural set. Each overlapping COP has exactly two: the greedy partition used in the benchmark, which enforces the constraint with the largest support, and an alternative that penalizes it and enforces the smaller constraints that overlap it. The saved equal-layer results cover the greedy partition. The runner evaluates each alternative with the same configuration, seeds and penalty weight.

The analysis compares four selections at p = 5:

- the greedy partition.
- a weighted independent-set partition that maximizes the total search-space reduction, the sum of log2(2^|supp(c_k)| / |F_k|) over the structural set, with ties broken toward smaller supports.
- the alternative partition alone.
- an oracle that takes whichever partition gave the higher P(opt) for each COP. It is used only for evaluation.

Intervals for the differences from the greedy partition are computed over the 50 primary-constraint means.

## Saved results

The results are in [`results/partition_comparison/`](../results/partition_comparison/).

| Path | Contents |
|---|---|
| `plan.json` | Supports, feasible counts, candidate structural sets, and the greedy and weighted choices for each overlapping COP |
| `structural_1/` | 176 COPs whose alternative enforces constraint 1 |
| `structural_1-2/` | 74 COPs whose alternative enforces constraints 1 and 2 |
| `greedy_check/` | A rerun of the greedy partition for `final_0006`, which reproduces the saved result |

Each COP folder holds `depths.json` (metrics at p = 1 to 5), `result.json` and `status.json`.

## Check the saved results

Run these commands from the repository root. They do not rerun any optimization.

```bash
# Show the comparison
uv run python -m experiments.partition_comparison.analysis

# Also check the plan against the manifest and the completeness of all runs
uv run python -m experiments.partition_comparison.analysis --verify
```

## Rerun the comparison

Choose a separate output directory. The runner will not write to the published `results/` folder.

```bash
uv run python -m experiments.partition_comparison.runner plan --output paper_outputs/partition_comparison
uv run python -m experiments.partition_comparison.runner check --output paper_outputs/partition_comparison --instance final_0006
uv run python -m experiments.partition_comparison.runner run --output paper_outputs/partition_comparison --workers 2 --threads 6
uv run python -m experiments.partition_comparison.analysis --results paper_outputs/partition_comparison
```

Repeating `run` skips completed COPs.

Runs use two workers with six physical CPU cores each by default.
