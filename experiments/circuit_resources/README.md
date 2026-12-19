# Circuit resources

This folder contains the code for the logical and routed circuit resources in Section 6.2.2, Figure 3 and Table 10. It uses the benchmark's [500 COPs](../artifacts/manifest.json) and the circuit classes in [`core/`](../../core/).

## Method

Each method's executable circuit is built from `core/`. Each Grover-mixer reflection is implemented as one multi-controlled phase gate, which equals the cascade of multi-controlled RZ gates in `core.qaoa_base.apply_grover_mixer` exactly. Every gate on three or more qubits is synthesized in isolation with Qiskit, so no ancilla qubits are used and the register qubits are the total qubits. All gates are translated to the gate set {RX, RY, RZ, H, X, Y, Z, T, S, CNOT}.

Routed resources use Qiskit's SABRE layout and routing on a linear chain and on a near-square grid, with each inserted SWAP decomposed into three CNOT gates. Because all layers are identical, p = 5 values are extrapolated linearly from routed p = 1 and p = 2 circuits.

## Saved results

The results are in [`results/circuit_resources/`](../results/circuit_resources/).

| File | Contents |
|---|---|
| `logical/<COP>.json` | Qubits, total gates, CNOT gates, depth and two-qubit depth for each method at p = 1, 2 and 5 |
| `routing/<COP>.json` | SWAP gates, routed CNOT gates, routed depth and routed two-qubit depth for each method, topology and p = 1, 2 |
| `routing_validation/` | Direct p = 5 routing checks on 20 sampled COPs, selection, skipped circuits, and relative errors |
| `logical.csv` | All logical records |
| `resources.csv` | One row per COP and method, with initial-preparation and per-layer gate counts |
| `routing.csv` | One row per COP, method and topology, with p = 5 extrapolations and routing overheads |

## Check the saved results

Run these commands from the repository root. They do not rebuild any circuits.

```bash
# Show the resource summaries
uv run python -m experiments.circuit_resources.analysis

# Rebuild the CSV files from the per-COP records and compare
uv run python -m experiments.circuit_resources.analysis --verify

# Draw the resource figure
uv run python -m experiments.circuit_resources.analysis --figure paper_outputs/figures
```

## Rebuild the circuits

Choose a separate output directory. The runner will not write to the published `results/` folder.

```bash
# Check the synthesized unitaries against PennyLane for one COP
uv run python -m experiments.circuit_resources.runner verify --instance final_0001

# Logical and routed resources for all 500 COPs
uv run python -m experiments.circuit_resources.runner logical --output paper_outputs/circuit_resources --workers 2 --threads 6
uv run python -m experiments.circuit_resources.runner route --output paper_outputs/circuit_resources --workers 2 --threads 6
uv run python -m experiments.circuit_resources.analysis --results paper_outputs/circuit_resources --write

# Route p = 5 circuits directly for 20 random COPs and compare with the extrapolation
uv run python -m experiments.circuit_resources.runner check-routing --output paper_outputs/circuit_resources --workers 2 --threads 6
```

Repeating a command skips COPs that already have a saved record.

Runs use two workers with six physical CPU cores each by default. Direct routing checks are saved in `routing_validation/`, including skipped circuits and signed and absolute relative errors.
