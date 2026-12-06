"""Parallel, checkpointed fixed-ramp runs at the existing gate-budget depths."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import signal
import traceback

from tuning.storage import digest, environment, write_json
from ..gate_budget import runtime as cpu
from ..gate_budget.budgets import ROOT, HERE, LABELS, budget_table
from ..gate_budget.task_storage import TaskStore
from ..analyze import status_summary
from .schedule import ANGLE_SCHEME, MIXER_CONVENTION

CONFIG = Path(__file__).with_name("config.json")
RESULTS = HERE / "results/gate_budget_linear_ramp_calibrated"


def worker(job):
    from .studies import run_instance, RunInterrupted
    if cpu.STOP.is_set():
        return "interrupted"
    try:
        run_instance(*job, should_stop=cpu.STOP.is_set)
        return "complete"
    except RunInterrupted:
        return "interrupted"
    except Exception:
        method, instance, budget, config, output, run_id = job
        details = traceback.format_exc()
        TaskStore(Path(output) / instance["id"], digest([run_id, instance["id"], budget])).status(
            "failed", method=method, traceback=details)
        print(details, flush=True)
        return "failed"


def export_results(output):
    import pandas as pd
    output = Path(output)
    rows = [json.loads(path.read_text()) for path in sorted(output.glob("final_*/result.json"))]
    temporary = output / "results.csv.tmp"
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(output / "results.csv")


def ensure_run(output, provenance):
    """Reject source, settings, dataset, budget, or environment changes on resume."""
    identifier = digest(provenance)
    path = output / "run.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old["identifier"] != identifier:
            raise ValueError("Configuration, source, dataset, budget or environment changed; use a new output directory")
    else:
        write_json(path, dict(identifier=identifier, **provenance))
    return identifier


def smoke_selection(table, references):
    """Exercise depth one, the longest disjoint circuit, and a slack register."""
    candidates = [table.sort_values("target_depth").iloc[0].to_dict(),
                  table[table.regime == "disjoint"].sort_values("target_depth").iloc[-1].to_dict()]
    slack = table[table.instance_id.map(lambda iid: references[iid]["n_slack_pcqaoa"] > 0)]
    candidates.append(slack.iloc[0].to_dict())
    return list({row["instance_id"]: row for row in candidates}.values())


def main(method="pcqaoa_stateprep"):
    global HERE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["original","extension"], default="original")
    parser.add_argument("command", choices=["run", "resume", "smoke", "status", "export"])
    parser.add_argument("--reference-method", choices=["qaoa_plus", "gm_qaoa"], default="qaoa_plus")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--manifest", type=Path, default=HERE / "artifacts/manifest.json")
    parser.add_argument("--database", type=Path, default=ROOT / "tuning/results/full/selected_vcg_db.pkl")
    parser.add_argument("--resource-dir", type=Path, default=HERE / "results/resource_estimates")
    parser.add_argument("--stateprep-resources", type=Path,
                        default=HERE / "results/stateprep_resource_estimates/stateprep_circuit_resources.csv")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    if method != 'pcqaoa_stateprep':
        parser.error('This selected schedule was calibrated for exact-StatePrep PC-QAOA')
    if args.dataset == 'extension':
        original = HERE
        HERE = ROOT/'final_experiment/extension'
        from ..gate_budget import budgets as budget_module
        budget_module.HERE = HERE
        budget_module.LABELS = {'pcqaoa_stateprep':'PC-QAOA (StatePrep)'}
        for name in ('manifest','resource_dir','stateprep_resources'):
            value=getattr(args,name)
            if value.is_relative_to(original):setattr(args,name,HERE/value.relative_to(original))
    if min(args.workers, args.threads, args.shard_count) < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("Positive workers, threads and shard count, and a valid shard index are required")
    smoke = args.command == "smoke"
    suffix = f"_shard_{args.shard_index}" if args.shard_count > 1 else ""
    results_root = (HERE / "results/gate_budget_linear_ramp_calibrated_gm_p5"
                    if args.reference_method == "gm_qaoa" else HERE/"results/gate_budget_linear_ramp_calibrated")
    output = (args.output or results_root / (("smoke_" if smoke else "") + method + suffix)).resolve()
    if args.command == "status":
        print(json.dumps(status_summary(output), indent=2))
        return 0
    if args.command == "export":
        export_results(output)
        return 0
    cpu.runtime_environment(args.threads)
    config = json.loads(args.config.read_text())
    if config["cost_normalization"] != "initial_state_energy_std" or config["mixer_convention"] != MIXER_CONVENTION:
        raise ValueError("Unsupported schedule convention")
    if config["checkpoint_layers"] < 1 or config["shots"] < 1:
        raise ValueError("Checkpoint interval and shots must be positive")
    # Validate scales before starting workers.
    from .schedule import linear_angles
    linear_angles(1, config["delta_gamma"], config["delta_beta"], 1.)
    config.update(method=method, angle_scheme=ANGLE_SCHEME, compiled=False,
                  reference_method=args.reference_method, reference_depth=5 if args.reference_method == "gm_qaoa" else 1,
                  database=str(args.database.resolve()), profile="smoke" if smoke else "full")
    if smoke:
        config.update(shots=1000, checkpoint_layers=2)
    manifest = json.loads(args.manifest.read_text())
    if manifest["hash"] != digest(manifest["instances"]):
        raise ValueError("Manifest hash mismatch")
    references = {row["id"]: row for row in manifest["instances"]}
    table = budget_table(args.resource_dir, args.stateprep_resources, reference_depths=(config["reference_depth"],),
                         reference_method="GM-QAOA" if args.reference_method == "gm_qaoa" else "QAOA+")
    table = table[table.method == method]
    if set(table.instance_id) != set(references):
        raise ValueError("Resource/dataset ID mismatch")
    selected = smoke_selection(table, references) if smoke else table.to_dict("records")
    selected = [row for i, row in enumerate(selected) if i % args.shard_count == args.shard_index]
    files = [*(Path(__file__).parent / name for name in ("runner.py", "studies.py", "schedule.py", "simulator.py")), args.config,
             ROOT / "final_experiment/random_cops/gate_budget_linear_ramp/studies.py",
             ROOT / "final_experiment/random_cops/gate_budget_linear_ramp/simulator.py",
             ROOT / "final_experiment/random_cops/gate_budget_linear_ramp/schedule.py",
             HERE / "gate_budget/simulator.py", HERE / "gate_budget/studies.py",
             HERE / "gate_budget/budgets.py", HERE / "gate_budget/runtime.py",
             HERE / "gate_budget/task_storage.py", ROOT / "tuning/storage.py",
             *sorted((ROOT / "core").glob("*.py")), args.database,
             args.resource_dir / "final_circuit_resources.csv", args.stateprep_resources]
    if args.reference_method == "gm_qaoa":
        files.append(HERE / "results/gm_resource_estimates/gm_circuit_resources.csv")
    source = {str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path):
              hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    provenance = dict(config=config, manifest_hash=manifest["hash"], source=source,
                      environment=environment(), budgets=selected)
    with cpu.output_lock(output):
        run_id = ensure_run(output, provenance)
        write_json(output / "selection.json", dict(instance_ids=[r["instance_id"] for r in selected],
                   shard_count=args.shard_count, shard_index=args.shard_index))
        jobs = []
        for budget in selected:
            iid = budget["instance_id"]
            result = output / iid / "result.json"
            if result.exists():
                if json.loads(result.read_text())["identity"] != digest([run_id, iid, budget]):
                    raise ValueError("Completed result identity mismatch")
                TaskStore(output / iid, digest([run_id, iid, budget])).status(
                    "complete", method=method, depth=budget["target_depth"],
                    completed_layers=budget["target_depth"])
                continue
            jobs.append((method, references[iid], budget, config, str(output), run_id))
        if not jobs:
            export_results(output)
            print("All selected tasks are complete; nothing to resume.")
            return 0
        cpus = cpu.physical_cpus()
        workers = min(args.workers, len(cpus), len(jobs))
        threads = min(args.threads, max(1, len(cpus) // workers))
        print(f"{len(jobs)} {LABELS[method]} COPs; {workers} workers x {threads} physical cores; "
              f"fixed ramp ({config['delta_gamma']}, {config['delta_beta']}); no optimization or compilation", flush=True)
        context = mp.get_context("spawn")
        stop, slots = context.Event(), context.Queue()
        for index in range(workers):
            slots.put(cpus[index * threads:(index + 1) * threads])
        old = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        for sig in old:
            signal.signal(sig, lambda *_: stop.set())
        failures = 0
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=context,
                    initializer=cpu.initialize_worker, initargs=(slots, stop, threads)) as pool:
                for future in as_completed([pool.submit(worker, job) for job in jobs]):
                    failures += future.result() == "failed"
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)
            slots.close()
        export_results(output)
        return 130 if stop.is_set() else (1 if failures else 0)


if __name__ == "__main__":
    raise SystemExit(main())
