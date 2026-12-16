"""One forward execution at the full gate-budget target; no optimizer or JIT."""
from pathlib import Path
import json
try:
    import resource
except ImportError:
    resource = None
import time
import numpy as np

from core.storage import digest, write_json
from .simulator import Simulator
class RunInterrupted(Exception):
    pass


def forward(simulator, angles, task, checkpoint, checkpoint_layers, should_stop):
    """Resume with only the current statevector; never save a vector per layer."""
    if task.get("state") is None:
        task["state"] = simulator.initial.copy()
        task["next_layer"] = 0
    while task["next_layer"] < len(angles):
        if should_stop():
            checkpoint(task)
            raise RunInterrupted("Stopped before circuit layer")
        index = task["next_layer"]
        gamma, beta = angles[index]
        begin = time.perf_counter()
        state = task["state"] * np.exp(-0.5j * gamma * simulator.phase_energy)
        task["state"] = simulator.mixer(state, beta)
        task["next_layer"] = index + 1
        task["forward_seconds"] += time.perf_counter() - begin
        stopped = should_stop()
        if task["next_layer"] % checkpoint_layers == 0 or task["next_layer"] == len(angles) or stopped:
            checkpoint(task)
        if stopped:
            raise RunInterrupted("Stopped after circuit layer")
    return task["state"]
from ..gate_budget.studies import metrics, seed_for
from ..gate_budget.task_storage import TaskStore
from .schedule import cost_scale, linear_angles, ANGLE_SCHEME, MIXER_CONVENTION


def run_instance(method, instance, budget, config, output, run_id, should_stop=lambda: False):
    if config.get("mixer_convention") != MIXER_CONVENTION or config.get("angle_scheme") != ANGLE_SCHEME:
        raise ValueError("Expected the calibrated linear-ramp convention")
    identity = digest([run_id, instance["id"], budget])
    store = TaskStore(Path(output) / instance["id"], identity)
    path = store.directory / "result.json"
    if path.exists():
        if json.loads(path.read_text())["identity"] != identity:
            raise ValueError("Completed result identity mismatch")
        return
    task = store.load() or dict(next_layer=0, state=None, forward_seconds=0.,
                                prepare_seconds=0., schedule_seconds=0.,
                                checkpoint_seconds=0., measurement_seconds=0.)
    begin = time.perf_counter()
    simulator = Simulator(instance, method, config["database"])
    task["prepare_seconds"] += time.perf_counter() - begin
    begin = time.perf_counter()
    scale = cost_scale(simulator)
    angles = linear_angles(budget["target_depth"], config["delta_gamma"],
                           config["delta_beta"], scale)
    task["schedule_seconds"] += time.perf_counter() - begin

    def checkpoint(state):
        begin = time.perf_counter()
        # A second save is unnecessary: the checkpoint-write timer can lag by
        # its most recent write after a crash, but the circuit state cannot.
        store.save(state)
        store.status("running", method=method, depth=budget["target_depth"],
                     completed_layers=state["next_layer"])
        state["checkpoint_seconds"] += time.perf_counter() - begin

    store.status("running", method=method, depth=budget["target_depth"],
                 completed_layers=task["next_layer"])
    try:
        state = forward(simulator, angles, task, checkpoint,
                        config["checkpoint_layers"], should_stop)
    except RunInterrupted:
        store.status("interrupted", method=method, depth=budget["target_depth"],
                     completed_layers=task["next_layer"])
        raise
    begin = time.perf_counter()
    probabilities = (abs(state) ** 2).reshape(1 << instance["n_x"], -1).sum(axis=1)
    probabilities /= probabilities.sum()
    seed = seed_for(config["sampling_seed"], instance["id"], budget["target_depth"])
    counts = np.random.default_rng(seed).multinomial(config["shots"], probabilities)
    sampled = metrics(counts / counts.sum(), instance)
    exact = metrics(probabilities, instance)
    energy = float(np.vdot(state, simulator.energy * state).real)
    task["measurement_seconds"] += time.perf_counter() - begin
    summary = dict(budget)
    summary.update(dict(
        identity=identity, instance_id=instance["id"], method=method,
        angle_scheme=ANGLE_SCHEME, compiled=False, compile_seconds=0.,
        optimize_seconds=0., depth=budget["target_depth"], n_total=simulator.n,
        n_slack=simulator.model.n_slack, overlap_level=instance["o"],
        feasible_fraction=instance["feasible_fraction"], delta=instance["delta"],
        delta_gamma=config["delta_gamma"], delta_beta=config["delta_beta"],
        cost_normalization=scale, normalization_rule=config["cost_normalization"],
        grover_gap=2.0, mixer_convention=config["mixer_convention"],
        shots=config["shots"], sampling_seed=seed, expected_penalized_energy=energy,
        process_peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        **sampled, **{"exact_" + key: value for key, value in exact.items()},
        **{key: value for key, value in task.items() if key.endswith("_seconds")}))
    summary["computation_seconds"] = task["schedule_seconds"] + task["forward_seconds"]
    summary["total_seconds"] = sum(value for key, value in task.items() if key.endswith("_seconds"))
    native_betas, mixer_kinds = simulator.native_angles(angles)
    write_json(store.directory / "angles.json", dict(
        layout="native_gamma_then_generator_time_b", angles=angles,
        native_mixer_angles=native_betas, mixer_kinds=mixer_kinds,
        mixer_convention=MIXER_CONVENTION, angle_scheme=ANGLE_SCHEME,
        delta_gamma=config["delta_gamma"], delta_beta=config["delta_beta"],
        cost_normalization=scale, target_depth=budget["target_depth"]))
    write_json(store.directory / "distribution.json", dict(
        probabilities=probabilities, counts=counts, shots=config["shots"], sampling_seed=seed))
    write_json(path, summary)
    store.status("complete", method=method, depth=budget["target_depth"],
                 completed_layers=budget["target_depth"])
    print(f"{method} {instance['id']}: calibrated linear ramp p={budget['target_depth']}, "
          f"P(opt)={sampled['p_optimal']:.4f}, forward={task['forward_seconds']:.3f}s", flush=True)
