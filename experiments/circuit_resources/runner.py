"""Compute logical and routed circuit resources for the 500-COP benchmark.

Commands (run from the repository root):

    uv run python -m experiments.circuit_resources.runner verify --instance final_0001
    uv run python -m experiments.circuit_resources.runner logical --output DIR --workers 8
    uv run python -m experiments.circuit_resources.runner route --output DIR --workers 8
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
from concurrent.futures import ProcessPoolExecutor, as_completed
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
    (Path(output) / "logical" / f"{instance['id']}.json").write_text(json.dumps(rows))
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
    (Path(output) / "routing" / f"{instance['id']}.json").write_text(json.dumps(rows))
    return instance["id"]


def run_all(kind, output, workers, limit=None):
    task, folder = {"logical": (logical_task, "logical"), "route": (route_task, "routing")}[kind]
    (output / folder).mkdir(parents=True, exist_ok=True)
    instances = load_manifest()[:limit] if limit else load_manifest()
    jobs = [(i, str(output)) for i in instances if not (output / folder / f"{i['id']}.json").exists()]
    jobs.sort(key=lambda job: -job[0]["n_x"])  # largest first
    print(f"{len(jobs)} {kind} jobs, {workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, future in enumerate(as_completed([pool.submit(task, job) for job in jobs]), 1):
            try:
                future.result()
            except Exception as exc:
                print("FAILED", repr(exc)[:300], flush=True)
            if done % 25 == 0:
                print(f"{done}/{len(jobs)}", flush=True)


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
        print(f"{method}: single phase vs cascade, max |difference| = {float(np.max(np.abs(a - b))):.2e}")


def check_routing(output, sample=20, seed=3):
    """Route p = 5 circuits directly and compare with the extrapolated values."""
    configure()
    import pandas as pd
    from .circuits import build_ops, metrics, patch_reflection, to_qiskit
    patch_reflection("single")
    extrapolated = pd.read_csv(output / "routing.csv").set_index(["instance_id", "method", "topology"])
    random.seed(seed)
    rows = []
    for instance in random.sample(load_manifest(), sample):
        for method in METHODS:
            ops, wires, _ = build_ops(method, instance, 5)
            qc = to_qiskit(ops, wires)
            if sum(qc.count_ops().values()) > 400_000:
                continue
            for topology, cmap in coupling_maps(qc.num_qubits).items():
                direct = metrics(route(qc, cmap))
                e = extrapolated.loc[(instance["id"], method, topology)]
                rows.append(dict(method=method, topology=topology,
                                 cnot_relative=e.routed_cnot_5 / direct["cnot"] - 1,
                                 depth_relative=e.routed_depth_5 / direct["depth"] - 1))
    table = pd.DataFrame(rows).groupby(["method", "topology"])[["cnot_relative", "depth_relative"]]
    print(table.agg(["mean", "min", "max"]).round(3))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["verify", "logical", "route", "check-routing"])
    parser.add_argument("--instance", default="final_0001")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sample", type=int, default=20)
    args = parser.parse_args()
    if args.command == "verify":
        verify(args.instance)
        return
    if args.command == "check-routing":
        check_routing(args.output or PUBLISHED, args.sample)
        return
    if args.output is None:
        parser.error("--output is required")
    if args.output.resolve() == PUBLISHED.resolve():
        parser.error("choose an output directory other than the published results")
    run_all(args.command, args.output, args.workers, args.limit)


if __name__ == "__main__":
    main()
