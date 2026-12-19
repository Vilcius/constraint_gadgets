"""Provenance and storage helpers for the final comparison experiment."""
import hashlib
import json
from pathlib import Path
import subprocess

from core.storage import (TaskStore, atomic_bytes, digest, environment,
                            write_json, write_pickle)

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "experiments"


def source_identity():
    files = list((ROOT / "core").glob("*.py"))
    files += [
        HERE / "config.json",
        HERE / "datasets.py",
        HERE / "runner.py",
        HERE / "storage.py",
        HERE / "studies.py",
        HERE / "equal_layer.py",
        HERE / "gate_budget" / "simulator.py",
    ]
    files += [
        ROOT / "tuning" / "storage.py",
        ROOT / "tuning" / "results" / "full" / "selected_vcg_db.pkl",
        ROOT / "tuning" / "results" / "full" / "manifest_a.json",
    ]
    files += list((HERE / "circuit_resources").glob("*.py"))
    files += list((HERE / "partition_comparison").glob("*.py"))
    hashes = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files if path.exists()
    }
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    return {"commit": commit, "files": hashes}


def ensure_run(directory, config, method, manifest_hash):
    directory = Path(directory)
    provenance = {
        "method": method,
        "manifest_hash": manifest_hash,
        "config": config,
        "source": source_identity(),
        "environment": environment(),
    }
    identifier = digest(provenance)
    path = directory / "run.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old["identifier"] != identifier:
            raise ValueError(
                "Configuration, dataset, source, or environment changed. "
                "Use a new output directory."
            )
        return old
    result = {"identifier": identifier, **provenance}
    write_json(path, result)
    return result
