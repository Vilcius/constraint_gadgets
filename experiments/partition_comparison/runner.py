"""Run equal-layer PC-QAOA on every alternative constraint partition.

For each of the 250 overlapping COPs, every maximal set of pairwise support-disjoint
constraints is a candidate structural set. The saved equal-layer results already cover the
greedy partition; this runner evaluates the others with the same configuration and seeds.

    uv run python -m experiments.partition_comparison.runner plan --output DIR
    uv run python -m experiments.partition_comparison.runner check --output DIR --instance final_0006
    uv run python -m experiments.partition_comparison.runner run --output DIR --workers 2

``check`` reruns the greedy partition for one COP and compares it with the saved result.
Results are written to ``DIR/structural_<indices>/<instance_id>/``.
"""
import argparse
import itertools
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PUBLISHED = ROOT / "experiments/results/partition_comparison"
EQUAL_LAYER = ROOT / "experiments/results/equal_layer/pcqaoa_stateprep"


def configure():
    for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
        os.environ[name] = "1"
    os.environ["JAX_ENABLE_X64"] = "true"
    os.environ["JAX_PLATFORMS"] = "cpu"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))


def load():
    manifest = json.loads((ROOT / "experiments/artifacts/manifest.json").read_text())
    run = json.loads((EQUAL_LAYER / "run.json").read_text())
    config = dict(run["config"])
    config.update(uncompiled=True,
                  execution_backend="NumPy exact adjoint; JAX PRNG and NumPy Adam; no circuit compilation")
    return manifest, config


def _satisfied(raw, assignment):
    expression = raw.replace(" x", "*x")
    for variable in sorted(assignment, reverse=True):
        expression = expression.replace(f"x_{variable}", str(assignment[variable]))
    return bool(eval(expression, {"__builtins__": {}}))


def constraint_info(parsed, raw):
    """Support and number of feasible assignments of one constraint on its support."""
    variables = sorted(parsed.variables)
    feasible = sum(_satisfied(raw, dict(zip(variables, bits)))
                   for bits in itertools.product([0, 1], repeat=len(variables)))
    return variables, feasible


def maximal_disjoint_sets(supports):
    sets = []
    for size in range(len(supports), 0, -1):
        for combo in itertools.combinations(range(len(supports)), size):
            if all(set(supports[a]).isdisjoint(supports[b]) for a, b in itertools.combinations(combo, 2)):
                if not any(set(combo) < set(s) for s in sets):
                    sets.append(combo)
    return [list(s) for s in sets]


def plan(manifest):
    """Candidate structural sets, the greedy set, and the weighted independent-set choice."""
    from core import constraint_handler as ch
    rows = []
    for instance in manifest["instances"]:
        if instance["regime"] == "disjoint":
            continue
        parsed = ch.parse_constraints(instance["constraints"])
        info = [constraint_info(p, raw) for p, raw in zip(parsed, instance["constraints"])]
        supports = [v for v, _ in info]
        reduction = [len(v) - math.log2(f) for v, f in info]  # log2(2^|supp| / |F_k|)
        options = maximal_disjoint_sets(supports)
        greedy = sorted(instance["structural_indices"])
        if greedy not in [sorted(o) for o in options]:
            raise ValueError(f"{instance['id']}: saved partition is not a maximal disjoint set")
        weighted = max(options, key=lambda s: (sum(reduction[i] for i in s), -sum(len(supports[i]) for i in s)))
        rows.append(dict(id=instance["id"], o=instance["o"], m=instance["m"], n_x=instance["n_x"],
                         supports=supports, feasible_counts=[f for _, f in info],
                         reduction_bits=reduction, options=options, greedy=greedy, weighted=sorted(weighted)))
    return rows


def folder_name(structural):
    return "structural_" + "-".join(map(str, sorted(structural)))


def with_partition(instance, structural):
    penalty = [i for i in range(len(instance["constraints"])) if i not in structural]
    alternative = dict(instance)
    alternative.update(structural_indices=sorted(structural), penalty_indices=penalty,
                       n_structural=len(structural), n_penalty=len(penalty))
    return alternative


def run_one(job):
    configure()
    from experiments.equal_layer import run_instance
    instance, config, directory = job
    run_instance("pcqaoa_stateprep", instance, config, directory, "partition-comparison", "alt")
    return instance["id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["plan", "check", "run"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--instance", default="final_0006")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.output.resolve() == PUBLISHED.resolve():
        parser.error("choose an output directory other than the published results")
    configure()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest, config = load()
    instances = {i["id"]: i for i in manifest["instances"]}
    plan_path = args.output / "plan.json"
    if not plan_path.exists():
        plan_path.write_text(json.dumps(plan(manifest), indent=1))
    rows = json.loads(plan_path.read_text())
    if args.command == "plan":
        alternatives = sum(len(r["options"]) - 1 for r in rows)
        agree = sum(r["weighted"] == r["greedy"] for r in rows)
        print(f"{len(rows)} overlapping COPs, {alternatives} alternative partitions, weighted == greedy on {agree}")
        return
    if args.command == "check":
        run_one((instances[args.instance], config, str(args.output / "greedy_check")))
        new = json.loads((args.output / "greedy_check" / args.instance / "depths.json").read_text())
        old = json.loads((EQUAL_LAYER / args.instance / "depths.json").read_text())
        for a, b in zip(new, old):
            print(f"p={a['depth']}: exact P(opt) {a['exact_p_optimal']:.6f} rerun, {b['exact_p_optimal']:.6f} saved")
        return
    jobs = []
    for row in rows:
        for structural in row["options"]:
            directory = args.output / folder_name(structural)
            if sorted(structural) == row["greedy"] or (directory / row["id"] / "result.json").exists():
                continue
            jobs.append((with_partition(instances[row["id"]], structural), config, str(directory)))
    print(f"{len(jobs)} runs, {args.workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, future in enumerate(as_completed([pool.submit(run_one, job) for job in jobs]), 1):
            try:
                future.result()
            except Exception as exc:
                print("FAILED", exc, flush=True)
            if done % 20 == 0:
                print(f"{done}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
