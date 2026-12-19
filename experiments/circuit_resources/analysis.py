"""Summarize saved circuit-resource records.

    uv run python -m experiments.circuit_resources.analysis            # print summaries
    uv run python -m experiments.circuit_resources.analysis --verify   # rebuild CSVs and compare
    uv run python -m experiments.circuit_resources.analysis --write    # rebuild CSVs in place
    uv run python -m experiments.circuit_resources.analysis --figure DIR  # resource figure (Figure 3)

Per-COP records in ``logical/`` and ``routing/`` are combined into ``logical.csv`` (one row
per COP, method and p), ``resources.csv`` (one row per COP and method) and ``routing.csv``
(one row per COP, method and topology). Because all layers are identical, the initial
preparation is 2 G(1) - G(2), each layer adds G(2) - G(1), and routed p = 5 values are
extrapolated linearly from p = 1 and p = 2.
"""
import argparse
import glob
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .circuits import METHODS, ROOT

PUBLISHED = ROOT / "experiments/results/circuit_resources"


def read_records(folder):
    rows = []
    for path in sorted(glob.glob(str(folder / "*.json"))):
        rows += json.loads(Path(path).read_text())
    return pd.DataFrame(rows)


def verify_records(results):
    from .circuits import load_manifest
    identifiers = [i["id"] for i in load_manifest()]
    for folder, levels in [("logical", [identifiers, METHODS, [1, 2, 5]]),
                           ("routing", [identifiers, METHODS, [1, 2], ["line", "grid"]])]:
        keys = ["instance_id", "method", "p"] + (["topology"] if folder == "routing" else [])
        frame = read_records(results / folder)
        actual = pd.MultiIndex.from_frame(frame[keys])
        expected = pd.MultiIndex.from_product(levels, names=keys)
        if actual.has_duplicates or len(actual.difference(expected)) or len(expected.difference(actual)):
            raise ValueError(f"{folder}: missing, unexpected, or duplicate records")


def verify_routing_validation(results):
    directory = results / "routing_validation"
    selected = json.loads((directory / "selection.json").read_text())
    from .circuits import load_manifest
    configuration = json.loads((directory / "run.json").read_text())["config"]
    expected_selection = random.Random(configuration["seed"]).sample(load_manifest(), configuration["sample"])
    if selected != [i["id"] for i in expected_selection]:
        raise ValueError("Routing validation selection differs from its saved seed")
    extrapolated = pd.read_csv(results / "routing.csv").set_index(["instance_id", "method", "topology"])
    rows, skipped = [], []
    for identifier in selected:
        records = json.loads((directory / f"{identifier}.json").read_text())
        for method in METHODS:
            group = [r for r in records if r["method"] == method]
            complete = [r for r in group if r["status"] == "complete"]
            if not (len(group) == 1 and group[0]["status"] == "skipped"):
                if len(complete) != 2 or {r["topology"] for r in complete} != {"line", "grid"}:
                    raise ValueError(f"Incomplete routing validation: {identifier}, {method}")
        for record in records:
            if record["instance_id"] != identifier or record["method"] not in METHODS:
                raise ValueError(f"Unexpected routing validation record: {identifier}")
            if record["status"] == "skipped":
                skipped.append(record)
                continue
            e = extrapolated.loc[(identifier, record["method"], record["topology"])]
            rows.append({**record, "cnot_relative": e.routed_cnot_5 / record["cnot"] - 1,
                         "depth_relative": e.routed_depth_5 / record["depth"] - 1})
    rebuilt = pd.DataFrame(rows)
    for metric in ("cnot", "depth"):
        rebuilt[f"{metric}_absolute_relative"] = rebuilt[f"{metric}_relative"].abs()
    saved = pd.read_csv(directory / "validation.csv")
    rebuilt = pd.read_csv(pd.io.common.StringIO(rebuilt.to_csv(index=False)))
    pd.testing.assert_frame_equal(saved, rebuilt, check_exact=False, rtol=1e-12)
    if skipped != json.loads((directory / "skipped.json").read_text()):
        raise ValueError("Routing validation skip records differ")
    print(f"Direct routing validation: {len(selected)} COPs, {len(saved)} circuits, {len(skipped)} skipped method/COP combinations")
    print(f"Mean absolute relative errors: CNOT {100 * saved.cnot_absolute_relative.mean():.2f}%, "
          f"depth {100 * saved.depth_absolute_relative.mean():.2f}%")


def build_tables(results):
    logical = read_records(results / "logical").sort_values(["instance_id", "method", "p"], ignore_index=True)
    wide = logical.pivot_table(index=["instance_id", "method"], columns="p",
                               values=["total_gates", "cnot", "depth", "two_qubit_depth"]).reset_index()
    wide.columns = ["_".join(map(str, c)).strip("_") for c in wide.columns]
    wide["prep_total"] = 2 * wide.total_gates_1 - wide.total_gates_2
    wide["prep_cnot"] = 2 * wide.cnot_1 - wide.cnot_2
    wide["layer_total"] = wide.total_gates_2 - wide.total_gates_1
    if not (wide.total_gates_5 == wide.prep_total + 5 * wide.layer_total).all():
        raise ValueError("Layers are not identical")
    routing = read_records(results / "routing")
    routing = routing.pivot_table(index=["instance_id", "method", "topology"], columns="p",
                                  values=["swaps", "routed_cnot", "routed_depth", "routed_two_qubit_depth",
                                          "logical_cnot", "logical_depth"]).reset_index()
    routing.columns = ["_".join(map(str, c)).strip("_") for c in routing.columns]
    for column in ["swaps", "routed_cnot", "routed_depth", "routed_two_qubit_depth", "logical_cnot", "logical_depth"]:
        routing[f"{column}_5"] = routing[f"{column}_1"] + 4 * (routing[f"{column}_2"] - routing[f"{column}_1"])
    routing["cnot_overhead_5"] = routing.routed_cnot_5 / routing.logical_cnot_5
    routing["depth_overhead_5"] = routing.routed_depth_5 / routing.logical_depth_5
    return logical, wide, routing


def interval(values):
    x = np.asarray(values, float)
    return x.mean(), stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def summarize(logical, wide, routing):
    print(f"COPs: {wide.instance_id.nunique()}")
    rows = [("Qubits", None), ("Initial total gates", "prep_total"), ("Total gates p=1", "total_gates_1"),
            ("Total gates p=5", "total_gates_5"), ("CNOT p=5", "cnot_5"), ("Depth p=1", "depth_1"),
            ("Depth p=5", "depth_5"), ("Two-qubit depth p=1", "two_qubit_depth_1"),
            ("Two-qubit depth p=5", "two_qubit_depth_5")]
    print("\nLogical resources (mean ± 95% t half-width)")
    print(f"{'':22s}" + "".join(f"{m:>24s}" for m in METHODS))
    for label, column in rows:
        cells = []
        for method in METHODS:
            values = (logical[(logical.method == method) & (logical.p == 1)].qubits if column is None
                      else wide[wide.method == method][column])
            mean, half = interval(values)
            cells.append(f"{mean:>14.1f} ± {half:<7.1f}")
        print(f"{label:22s}" + "".join(cells))
    pc = wide[wide.method == "PC-QAOA"].set_index("instance_id")
    print("\nTotal gates relative to PC-QAOA (ratio of means, per-COP median)")
    for method in METHODS[1:]:
        other = wide[wide.method == method].set_index("instance_id")
        for column in ["prep_total", "total_gates_1", "total_gates_5"]:
            ratio = other[column] / pc[column]
            print(f"  {method:12s} {column:14s} {other[column].mean() / pc[column].mean():7.2f}  {ratio.median():7.2f}")
    for topology in ["line", "grid"]:
        print(f"\nRouted resources on the {topology} at p=5 (extrapolated from p=1 and p=2)")
        pc_routed = routing[(routing.method == "PC-QAOA") & (routing.topology == topology)].set_index("instance_id")
        for method in METHODS:
            s = routing[(routing.method == method) & (routing.topology == topology)].set_index("instance_id")
            cnot, depth = interval(s.routed_cnot_5), interval(s.routed_depth_5)
            print(f"  {method:12s} routed CNOT {cnot[0]:10.1f} ± {cnot[1]:<8.1f} routed depth {depth[0]:10.1f} ± {depth[1]:<8.1f}"
                  f" CNOT overhead {s.cnot_overhead_5.median():.2f}x  depth overhead {s.depth_overhead_5.median():.2f}x (medians)"
                  + ("" if method == "PC-QAOA" else
                     f"  vs PC-QAOA {s.routed_cnot_5.mean() / pc_routed.routed_cnot_5.mean():.2f}x mean,"
                     f" {(s.routed_cnot_5 / pc_routed.routed_cnot_5).median():.2f}x median"))


def compare_estimator_counts(wide):
    """Compare with the logical counts in results/*resource_estimates (pennylane.estimator)."""
    base = ROOT / "experiments/results"
    old = pd.concat([
        pd.read_csv(base / "stateprep_resource_estimates/stateprep_circuit_resources.csv"),
        pd.read_csv(base / "gm_resource_estimates/gm_circuit_resources.csv"),
        pd.read_csv(base / "resource_estimates/final_circuit_resources.csv").query("method in ['QAOA+', 'PenaltyQAOA']"),
    ])
    old = old[old.gate_set == "nisq"].replace({"method": {"PC-QAOA (StatePrep)": "PC-QAOA"}})
    print("\nMean total gates: estimator counts vs ancilla-free synthesis")
    for method in METHODS:
        for p in (1, 5):
            before = old[(old.method == method) & (old.depth == p)].total_gates.mean()
            after = wide[wide.method == method][f"total_gates_{p}"].mean()
            print(f"  {method:12s} p={p}: {before:10.1f} -> {after:10.1f} ({after / before - 1:+.1%})")


def compare_layer_allocations(wide):
    """Layers that the gate-budget rule would allocate under the ancilla-free counts."""
    pc = wide[wide.method == "PC-QAOA"].set_index("instance_id")
    for reference, p, folder in [("QAOA+", 1, "pcqaoa_stateprep_qaoa_p1"), ("GM-QAOA", 5, "pcqaoa_stateprep_gm_qaoa_p5")]:
        budget = wide[wide.method == reference].set_index("instance_id")[f"total_gates_{p}"]
        layers = np.maximum(1, np.floor((budget - pc.prep_total) / pc.layer_total)).astype(int)
        saved = pd.read_csv(ROOT / "experiments/results/gate_budget" / folder / "comparisons.csv").set_index("instance_id")
        saved_layers = saved.target_depth.reindex(layers.index)
        print(f"\n{reference} p={p} budget: median layers {np.median(layers):g} with ancilla-free counts,"
              f" {np.median(saved_layers):g} as allocated; changed on {int((layers != saved_layers).sum())}/500 COPs")


def figure(wide, directory):
    """Draw the resource figure with the ancilla-free total-gate counts."""
    from experiments import paper_reproduction as reproduction
    data = reproduction.load_paper_data(ROOT)
    counts = wide.set_index(["instance_id", "method"])
    resources = data.resources
    for p in (1, 5):
        rows = resources.depth.eq(p)
        resources.loc[rows, "total_gates"] = [counts.loc[(i, m), f"total_gates_{p}"]
                                              for i, m in zip(resources.loc[rows, "instance_id"], resources.loc[rows, "method"])]
    preparation = counts["prep_total"]
    if not all(abs(preparation[(i, m)] - t) <= 3 for i, m, t in
               zip(data.prep.instance_id, data.prep.method, data.prep.total_gates)):
        raise ValueError("Initial-preparation counts differ from the saved preparation analysis")
    reproduction.figure_3_resources(data, save_dir=Path(directory))
    print(f"Saved the resource figure to {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=PUBLISHED)
    parser.add_argument("--verify", action="store_true", help="rebuild the CSVs and compare with the saved files")
    parser.add_argument("--write", action="store_true", help="rebuild the CSVs in --results")
    parser.add_argument("--figure", type=Path, help="directory for the resource figure")
    args = parser.parse_args()
    if args.verify:
        verify_records(args.results)
        if (args.results / "routing_validation").exists():
            verify_routing_validation(args.results)
    logical, wide, routing = build_tables(args.results)
    tables = {"logical.csv": logical, "resources.csv": wide, "routing.csv": routing}
    if args.write:
        for name, table in tables.items():
            table.to_csv(args.results / name, index=False)
    if args.verify:
        for name, table in tables.items():
            saved = pd.read_csv(args.results / name)
            rebuilt = pd.read_csv(pd.io.common.StringIO(table.to_csv(index=False)))
            pd.testing.assert_frame_equal(saved, rebuilt, check_exact=False, rtol=1e-12)
            print(f"{name}: {len(saved)} rows match the per-COP records")
    summarize(logical, wide, routing)
    if args.figure:
        figure(wide, args.figure)
    if args.results.resolve() == PUBLISHED.resolve():
        compare_estimator_counts(wide)
        compare_layer_allocations(wide)


if __name__ == "__main__":
    main()
