"""Compute logical and routed circuit resources for the 500-COP benchmark.

Commands (run from the repository root):

    uv run python -m experiments.circuit_resources.runner verify --instance final_0001
    uv run python -m experiments.circuit_resources.runner logical --output DIR --workers 2 --threads 6
    uv run python -m experiments.circuit_resources.runner route --output DIR --workers 2 --threads 6
    uv run python -m experiments.circuit_resources.runner check-routing --output DIR

``logical`` records gate counts, depth and two-qubit depth at p = 1, 2 and 5. ``route``
maps the p = 1 and p = 2 circuits onto a linear chain and a near-square grid with Qiskit's
SABRE layout and routing. ``check-routing`` routes p = 5 circuits directly for a random
sample of COPs and compares them with the linear extrapolation used in ``analysis``.
"""
import argparse
import json
import math
import random
import time
from concurrent.futures import as_completed
from pathlib import Path

from .circuits import BASIS, METHODS, ROOT, configure, load_manifest

PUBLISHED = ROOT / "experiments/results/circuit_resources"
SEED = 11


def coupling_maps(n):
    from qiskit.transpiler import CouplingMap
    rows = math.ceil(math.sqrt(n))
    return {"line": CouplingMap.from_line(n), "grid": CouplingMap.from_grid(rows, math.ceil(n / rows))}


def route(qc, cmap):
    from qiskit import transpile
    return transpile(qc, basis_gates=BASIS, coupling_map=cmap, optimization_level=0,
                     layout_method="sabre", routing_method="sabre", seed_transpiler=SEED)


def logical_task(job):
    configure()
    from .circuits import build_ops, metrics, patch_reflection, to_qiskit
    patch_reflection("single")
    instance, output = job
    rows = []
    for method in METHODS:
        for p in (1, 2, 5):
            start = time.perf_counter()
            ops, wires, n_slack = build_ops(method, instance, p)
            qc = to_qiskit(ops, wires)
            rows.append(dict(instance_id=instance["id"], method=method, p=p, n_x=instance["n_x"],
                             regime=instance["regime"], o=instance["o"], qubits=len(wires),
                             slack_qubits=n_slack, seconds=time.perf_counter() - start, **metrics(qc)))
    from experiments.storage import write_json
    write_json(Path(output) / "logical" / f"{instance['id']}.json", rows)
    return instance["id"]


def route_task(job):
    configure()
    from .circuits import build_ops, metrics, patch_reflection, to_qiskit
    patch_reflection("single")
    instance, output = job
    rows = []
    for method in METHODS:
        for p in (1, 2):
            ops, wires, _ = build_ops(method, instance, p)
            qc = to_qiskit(ops, wires)
            logical = metrics(qc)
            for topology, cmap in coupling_maps(qc.num_qubits).items():
                start = time.perf_counter()
                routed = metrics(route(qc, cmap))
                rows.append(dict(instance_id=instance["id"], method=method, p=p, topology=topology,
                                 swaps=(routed["cnot"] - logical["cnot"]) // 3, routed_cnot=routed["cnot"],
                                 routed_depth=routed["depth"], routed_two_qubit_depth=routed["two_qubit_depth"],
                                 logical_cnot=logical["cnot"], logical_depth=logical["depth"],
                                 seconds=time.perf_counter() - start))
    from experiments.storage import write_json
    write_json(Path(output) / "routing" / f"{instance['id']}.json", rows)
    return instance["id"]


def run_all(kind, output, workers, threads=6, limit=None):
    from experiments.runner import experiment_pool, experiment_task
    from experiments.storage import ensure_run, digest
    if not (output / "run.json").exists() and any(output.glob("*/final_*.json")):
        raise ValueError("Existing records have no run provenance. Use a new output directory.")
    manifest = load_manifest()
    from importlib.metadata import version
    ensure_run(output, {"workers": workers, "threads": threads, "seed_transpiler": SEED,
                        "qiskit": version("qiskit"), "rustworkx": version("rustworkx")},
               "circuit_resources", digest(manifest))
    task, folder = {"logical": (logical_task, "logical"), "route": (route_task, "routing")}[kind]
    (output / folder).mkdir(parents=True, exist_ok=True)
    instances = load_manifest()[:limit] if limit else load_manifest()
    jobs = [(i, str(output)) for i in instances if not (output / folder / f"{i['id']}.json").exists()]
    jobs.sort(key=lambda job: -job[0]["n_x"])  # largest first
    print(f"{len(jobs)} {kind} jobs, {workers} workers", flush=True)
    if not jobs:
        print("All selected tasks are complete")
        return
    with experiment_pool(workers, threads, len(jobs)) as pool:
        failures = 0
        for done, future in enumerate(as_completed([pool.submit(experiment_task, task, job) for job in jobs]), 1):
            try:
                future.result()
            except Exception as exc:
                failures += 1
                print("FAILED", repr(exc)[:300], flush=True)
            if done % 25 == 0:
                print(f"{done}/{len(jobs)}", flush=True)

    if failures:
        raise RuntimeError(f"{failures} experiment tasks failed")


def verify(instance_id):
    """Compare each converted circuit's unitary with PennyLane's, and the single
    multi-controlled phase with the cascade in core."""
    configure()
    import numpy as np
    import pennylane as qml
    from qiskit.quantum_info import Operator
    from .circuits import build_ops, metrics, patch_reflection, to_qiskit
    instance = {i["id"]: i for i in load_manifest()}[instance_id]
    patch_reflection("single")
    for method in METHODS:
        ops, wires, _ = build_ops(method, instance, 2, angle=0.37)
        if len(wires) > 11:
            print(method, "skipped (too many qubits for a dense unitary)")
            continue
        expected = qml.matrix(qml.tape.QuantumScript(ops), wire_order=wires)
        qc = to_qiskit(ops, wires)
        actual = Operator(qc.reverse_bits()).data
        overlap = abs(np.trace(expected.conj().T @ actual)) / expected.shape[0]
        np.testing.assert_allclose(overlap, 1, rtol=0, atol=1e-10)
        print(f"{method}: {len(wires)} qubits, |tr(U_PennyLane^dag U_Qiskit)|/d = {overlap:.10f}", metrics(qc))
    for method in ["PC-QAOA", "GM-QAOA"]:
        patch_reflection("single")
        single, wires, _ = build_ops(method, instance, 2, angle=0.37)
        patch_reflection("chain")
        chain, _, _ = build_ops(method, instance, 2, angle=0.37)
        if len(wires) > 11:
            continue
        a = qml.matrix(qml.tape.QuantumScript(single), wire_order=wires)
        b = qml.matrix(qml.tape.QuantumScript(chain), wire_order=wires)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
        print(f"{method}: single phase vs cascade, max |difference| = {float(np.max(np.abs(a - b))):.2e}")


def routing_check_task(job):
    configure()
    from .circuits import build_ops, metrics, patch_reflection, to_qiskit
    from experiments.storage import write_json
    instance, output = job
    patch_reflection("single")
    rows = []
    for method in METHODS:
        ops, wires, _ = build_ops(method, instance, 5)
        qc = to_qiskit(ops, wires)
        if sum(qc.count_ops().values()) > 400_000:
            rows.append(dict(instance_id=instance["id"], method=method,
                             status="skipped", reason="more than 400000 logical gates"))
            continue
        for topology, cmap in coupling_maps(qc.num_qubits).items():
            rows.append(dict(instance_id=instance["id"], method=method, topology=topology,
                             status="complete", **metrics(route(qc, cmap))))
    write_json(Path(output) / "routing_validation" / f"{instance['id']}.json", rows)
    return instance["id"]


def check_routing(output, sample=20, seed=3, workers=2, threads=6):
    """Save direct p=5 routing checks and report signed and absolute errors."""
    import pandas as pd
    from experiments.runner import experiment_pool, experiment_task
    from experiments.storage import ensure_run, write_json, digest
    from importlib.metadata import version
    manifest = load_manifest()
    ensure_run(output / "routing_validation", dict(sample=sample, seed=seed, workers=workers,
               threads=threads, seed_transpiler=SEED, routing_hash=digest((output / "routing.csv").read_text()),
               qiskit=version("qiskit"),
               rustworkx=version("rustworkx")), "routing_validation", digest(manifest))
    selected = random.Random(seed).sample(manifest, sample)
    write_json(output / "routing_validation/selection.json", [i["id"] for i in selected])
    jobs = [(i, str(output)) for i in selected
            if not (output / "routing_validation" / f"{i['id']}.json").exists()]
    if jobs:
        with experiment_pool(workers, threads, len(jobs)) as pool:
            for future in as_completed([pool.submit(experiment_task, routing_check_task, job) for job in jobs]):
                print(f"Validated {future.result()}", flush=True)
    extrapolated = pd.read_csv(output / "routing.csv").set_index(["instance_id", "method", "topology"])
    rows, skipped = [], []
    for instance in selected:
        for record in json.loads((output / "routing_validation" / f"{instance['id']}.json").read_text()):
            if record["status"] == "skipped":
                skipped.append(record)
                continue
            e = extrapolated.loc[(instance["id"], record["method"], record["topology"])]
            rows.append({**record, "cnot_relative": e.routed_cnot_5 / record["cnot"] - 1,
                         "depth_relative": e.routed_depth_5 / record["depth"] - 1})
    table = pd.DataFrame(rows)
    for metric in ("cnot", "depth"):
        table[f"{metric}_absolute_relative"] = table[f"{metric}_relative"].abs()
    table.to_csv(output / "routing_validation/validation.csv", index=False)
    write_json(output / "routing_validation/skipped.json", skipped)
    columns = ["cnot_relative", "depth_relative", "cnot_absolute_relative", "depth_absolute_relative"]
    print(table.groupby(["method", "topology"])[columns].agg(["count", "mean", "min", "max"]).round(4))
    print(f"Skipped {len(skipped)} method/COP combinations")


def main():
    from contextlib import ExitStack
    with ExitStack() as stack:
        return command(stack)


def command(stack):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["verify", "logical", "route", "check-routing"])
    parser.add_argument("--instance", default="final_0001")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sample", type=int, default=20)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not 1 <= args.sample <= 500:
        parser.error("--sample must be between 1 and 500")
    if args.workers < 1 or args.threads < 1:
        parser.error("workers and threads must be positive")
    configure(args.threads)
    from experiments.runner import output_lock
    if args.command == "verify":
        verify(args.instance)
        return
    if args.command == "check-routing":
        if args.output is None or args.output.resolve().is_relative_to(PUBLISHED.resolve()):
            parser.error("choose a separate --output directory containing routing.csv")
        stack.enter_context(output_lock(args.output))
        check_routing(args.output, args.sample, workers=args.workers, threads=args.threads)
        return
    if args.output is None:
        parser.error("--output is required")
    if args.output.resolve().is_relative_to(PUBLISHED.resolve()):
        parser.error("choose an output directory other than the published results")
    stack.enter_context(output_lock(args.output))
    run_all(args.command, args.output, args.workers, args.threads, args.limit)


if __name__ == "__main__":
    main()
