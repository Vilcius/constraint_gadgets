# Core Package (`core/`)

This package implements constraint parsing and partitioning, feasible-state preparation circuits, mixers, the four QAOA solvers, and logical gate-count estimation.

## Modules

| Module | Description |
| --- | --- |
| [constraint_handler.py](constraint_handler.py) | Parses constraint strings, identifies constraint families (cardinality, assignment, flow conservation, independent set, weighted, quadratic), checks feasibility, and partitions constraints using the greedy disjoint-support rule. |
| [dicke_state_prep.py](dicke_state_prep.py) | Log-depth Dicke-state preparation circuits (equality, $\le k$, $\ge k$), $XY$ mixers, and the four-step ancilla-free flow-conservation preparation circuit (`FlowStatePrep`). |
| [constraint_state_prep.py](constraint_state_prep.py) | Exact uniform feasible-state preparation via `qml.StatePrep` (Möttönen decomposition) for arbitrary small-support constraints. |
| [pc_qaoa.py](pc_qaoa.py) | PC-QAOA solver combining structural gadgets and mixers on disjoint supports with penalty terms on residual constraints. |
| [penalty_qaoa.py](penalty_qaoa.py) | PenaltyQAOA baseline with logarithmic slack variables for inequality constraints. |
| [qaoa_plus.py](qaoa_plus.py) | QAOA+ baseline using SOPform controlled bit-flips, $XY$ swaps, and two-state bridge rotations to connect $\mathcal{F}$. |
| [gm_qaoa.py](gm_qaoa.py) | GM-QAOA baseline preparing the joint uniform feasible state $|\mathcal{F}\rangle$ with a global Grover mixer. |
| [qaoa_base.py](qaoa_base.py) | Shared QUBO-to-Ising Hamiltonian construction, slack encoding, and circuit utilities. |
| [resource_estimation.py](resource_estimation.py) | Logical gate-count estimator for the NISQ gate set $\mathcal{G} = \{RX,RY,RZ,H,X,Y,Z,T,S,\mathrm{CNOT}\}$ and FTQC Clifford+$T$ counts via PennyLane `qre`. |
| [optimization.py](optimization.py) | Warm-start Adam optimization routines. |
| [penalty_heuristics.py](penalty_heuristics.py) | Penalty-weight formulas (coefficient range, feasible-solution bound, Verma-Lewis signed local change, absolute local change, maximum coefficient). |
| [vcg.py](vcg.py) | Variational constraint gadget (VCG) implementation. |
| [storage.py](storage.py) | Atomic JSON/pickle task storage, hashing, and provenance recording. |
| [figure_style.py](figure_style.py) | Shared Matplotlib styling and export helpers used by the exploratory notebooks. |

## Related Folders

- [experiments/README.md](../experiments/README.md)
- [notebooks/README.md](../notebooks/README.md)
- [tests/README.md](../tests/README.md)
