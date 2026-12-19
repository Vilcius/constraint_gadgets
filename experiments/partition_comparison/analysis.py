"""Compare constraint partitions on the 250 overlapping COPs.

    uv run python -m experiments.partition_comparison.analysis            # print the comparison
    uv run python -m experiments.partition_comparison.analysis --verify   # also check the saved plan and runs

Four selections are compared at p = 5: the greedy partition (saved equal-layer results),
the weighted independent-set partition that maximizes total search-space reduction, the
alternative partition alone, and an oracle that takes the partition with the higher
P(opt) for each COP after running both. Intervals are paired differences against the
greedy partition, averaged within each primary constraint and then taken over the 50
primary-constraint means.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from .runner import EQUAL_LAYER, PUBLISHED, ROOT, folder_name

METRICS = [("ar", "AR_feas"), ("pf", "P(feas)"), ("po", "P(opt)")]


def final_layer(path):
    record = json.loads(Path(path).read_text())[-1]
    if record["depth"] != 5:
        raise ValueError(f"{path}: missing p=5")
    quality = record["conditional_quality"]
    return dict(ar=0.0 if quality is None else quality, pf=record["p_feasible"], po=record["p_optimal"])


def collect(results, rows):
    out = []
    for row in rows:
        values = {}
        for structural in row["options"]:
            if sorted(structural) == row["greedy"]:
                path = EQUAL_LAYER / row["id"] / "depths.json"
            else:
                path = results / folder_name(structural) / row["id"] / "depths.json"
            values[tuple(sorted(structural))] = final_layer(path)
        greedy = values[tuple(row["greedy"])]
        alternative = next(v for k, v in values.items() if list(k) != row["greedy"])
        out.append(dict(id=row["id"], o=row["o"], greedy=greedy, weighted=values[tuple(row["weighted"])],
                        alternative=alternative, oracle=max(values.values(), key=lambda v: v["po"])))
    return out


def interval(values):
    x = np.asarray(values, float)
    return x.mean(), stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def verify(results, rows):
    from .runner import configure, load, plan
    configure()
    manifest, _ = load()
    if plan(manifest) != rows:
        raise ValueError("Saved plan differs from the plan recomputed from the manifest")
    count = 0
    for row in rows:
        if sorted(row["greedy"]) != sorted(next(i for i in manifest["instances"] if i["id"] == row["id"])["structural_indices"]):
            raise ValueError(f"{row['id']}: greedy partition mismatch")
        for structural in row["options"]:
            if sorted(structural) == row["greedy"]:
                continue
            task = results / folder_name(structural) / row["id"]
            status = json.loads((task / "status.json").read_text())
            if status["status"] != "complete":
                raise ValueError(f"{task}: incomplete")
            if [r["depth"] for r in json.loads((task / "depths.json").read_text())] != [1, 2, 3, 4, 5]:
                raise ValueError(f"{task}: missing layers")
            count += 1
    print(f"Plan matches the manifest; {count} alternative-partition runs complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=PUBLISHED)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    rows = json.loads((args.results / "plan.json").read_text())
    if args.verify:
        verify(args.results, rows)
    data = collect(args.results, rows)
    print(f"{len(data)} overlapping COPs; weighted == greedy on {sum(r['weighted'] == r['greedy'] for r in rows)}")
    groups = [("All overlapping", data), ("Overlap o=1", [r for r in data if r["o"] == 1]),
              ("Overlap o=2", [r for r in data if r["o"] == 2])]
    for title, subset in groups:
        print(f"\n{title} ({len(subset)} COPs), mean ± 95% t half-width at p=5")
        print(f"{'':34s}" + "".join(f"{name:>20s}" for _, name in METRICS))
        for key, label in [("greedy", "Greedy"), ("weighted", "Weighted independent set"),
                           ("alternative", "Alternative partition"), ("oracle", "Oracle (best of two)")]:
            cells = [interval([r[key][m] for r in subset]) for m, _ in METRICS]
            print(f"{label:34s}" + "".join(f"{mean:>12.4f} ± {half:.4f}" for mean, half in cells))
    primary = {i["id"]: i["vcg_id"] for i in json.loads((ROOT / "experiments/artifacts/manifest.json").read_text())["instances"]}
    print("\nPaired differences from greedy, clustered by primary constraint")
    for key, label in [("weighted", "Weighted independent set"), ("alternative", "Alternative partition"),
                       ("oracle", "Oracle (best of two)")]:
        cells = []
        for metric, _ in METRICS:
            clusters = {}
            for r in data:
                clusters.setdefault(primary[r["id"]], []).append(r[key][metric] - r["greedy"][metric])
            cells.append(interval([np.mean(v) for v in clusters.values()]))
        print(f"{label:34s}" + "".join(f"{mean:>+12.4f} ± {half:.4f}" for mean, half in cells)
              + f"   ({len(clusters)} clusters)")


if __name__ == "__main__":
    main()
