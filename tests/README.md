# Unit Tests (`tests/`)

Verification scripts for the exact flow-conservation state-preparation circuit and Grover mixer decomposition in [core/](../core/README.md).

## Running the Tests

From the repository root:

```bash
uv run python -m tests.test_flow_state_prep
uv run python -m tests.test_flow_graph
uv run python -m tests.test_grover_decomp
```

## Scripts

| Script | Description |
| --- | --- |
| [test_flow_state_prep.py](test_flow_state_prep.py) | Checks exact uniform amplitudes, normalization, and zero infeasible probability for `prepare_flow_state` and `FlowStatePrep` across $(p, q)$ sizes, plus connectivity of the flow Grover mixer across Hamming-weight sectors. |
| [test_flow_graph.py](test_flow_graph.py) | Checks non-contiguous wire layouts, parallel composition of disjoint flow constraints, named graph topologies (star, path, $K_{2,3}$, $K_{3,3}$), and `ParsedConstraint` integration. |
| [test_grover_decomp.py](test_grover_decomp.py) | Checks matrix equivalence of the decomposed Grover reflection $e^{-i\phi |0\rangle\langle 0|}$ for $n \in \{2,3,4,5\}$ qubits and phase angles $\phi$. |
