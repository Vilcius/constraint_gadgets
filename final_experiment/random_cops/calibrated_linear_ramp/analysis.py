"""Read fixed-ramp results and compare them with the existing gate-budget runs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from tuning.storage import digest
LABELS={'pcqaoa_stateprep':'PC-QAOA (StatePrep)'}
from .schedule import ANGLE_SCHEME, MIXER_CONVENTION


def load_results(output, budgets, references):
    """Only completed, full-profile, true-target ramp results enter comparisons."""
    output = Path(output)
    rows, completion = [], []
    manifest_hash = digest(list(references.values()))
    common_settings = None
    expected_budgets = {(row["method"], row["instance_id"]): row
                        for row in budgets.to_dict("records")}
    for key, label in LABELS.items():
        seen, statuses = set(), []
        directories = [output / key, *sorted(output.glob(key + "_shard_*"))]
        for directory in directories:
            path = directory / "run.json"
            if not path.exists():
                continue
            run = json.loads(path.read_text())
            config = run["config"]
            if (config.get('delta_gamma') != 1.6 or config.get('delta_beta') != .9 or
                    config.get('cost_normalization') != 'initial_state_energy_std'):
                raise ValueError(f'Not the selected calibrated schedule: {directory}')
            if config.get("profile") != "full":
                continue
            if (run["manifest_hash"] != manifest_hash or config.get("method") != key or
                    config.get("angle_scheme") != ANGLE_SCHEME or
                    config.get("mixer_convention") != MIXER_CONVENTION or config.get("compiled") is not False):
                raise ValueError(f"Not a matching uncompiled linear-ramp run: {directory}")
            settings = {name: config[name] for name in (
                "delta_gamma", "delta_beta", "shots", "sampling_seed",
                "cost_normalization", "mixer_convention")}
            if common_settings is not None and settings != common_settings:
                raise ValueError("Calibrated linear-ramp settings differ across methods or shards")
            common_settings = settings
            for path in directory.glob("final_*/status.json"):
                statuses.append(json.loads(path.read_text()).get("status"))
            for path in sorted(directory.glob("final_*/result.json")):
                row = json.loads(path.read_text())
                iid = path.parent.name
                if iid in seen:
                    raise ValueError(f"Duplicate linear-ramp result: {key}, {iid}")
                expected = expected_budgets[(key, iid)]
                for field in ("target_depth", "reference_depth", "gate_budget", "actual_gates", "minimum_depth_overrun"):
                    if row[field] != expected[field]:
                        raise ValueError(f"Calibrated linear-ramp budget mismatch: {path}, {field}")
                if row["identity"] != digest([run["identifier"], iid, expected]):
                    raise ValueError(f"Calibrated linear-ramp result identity mismatch: {path}")
                if (row.get("method") != key or row.get("instance_id") != iid or
                        row.get("depth") != expected["target_depth"] or
                        row.get("angle_scheme") != ANGLE_SCHEME or row.get("mixer_convention") != MIXER_CONVENTION or
                        row.get("compiled") is not False or
                        row.get("compile_seconds") != 0 or row.get("optimize_seconds") != 0 or
                        any(row.get(name) != config[name] for name in ("delta_gamma", "delta_beta", "shots"))):
                    raise ValueError(f"Invalid linear-ramp result: {path}")
                rows.append({**row, "method": label, "source": str(path),
                             "overlap_level": references[iid]["o"],
                             "n_x": references[iid]["n_x"]})
                seen.add(iid)
        expected = int((budgets.method == key).sum())
        completion.append({"Method": label, "Expected": expected, "Completed": len(seen),
                           "Running": statuses.count("running"), "Failed": statuses.count("failed"),
                           "Interrupted": statuses.count("interrupted"), "Remaining": expected - len(seen)})
    frame = pd.DataFrame(rows)
    if frame.empty:
        frame = pd.DataFrame(columns=["instance_id", "method", "reference_depth", "minimum_depth_overrun"])
    return frame, pd.DataFrame(completion)
