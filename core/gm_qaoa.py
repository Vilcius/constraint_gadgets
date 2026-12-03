"""Joint-feasible Grover-mixer QAOA, with lazy bounded circuit synthesis.

Bärtschi and Eidenbenz, IEEE QCE 2020, doi:10.1109/QCE49297.2020.00020.
The native cost and mixer angles match the existing PC-QAOA conventions.
"""
import time
import numpy as np
import pennylane as qml
from . import qaoa_base as base


class GMQAOA:
    def __init__(self, Q, feasible_mask, max_qubits=16):
        start = time.perf_counter()
        Q = np.asarray(Q, dtype=float)
        self.n_x = self.n_total = len(Q)
        if Q.shape != (self.n_x, self.n_x) or not 1 <= self.n_x <= max_qubits:
            raise ValueError(f'GM-QAOA supports 1..{max_qubits} decision qubits; refusing allocation')
        self.n_slack = 0
        self.all_wires = self.var_wires = list(range(self.n_x))
        mask = np.asarray(feasible_mask, dtype=bool)
        if mask.shape != (1 << self.n_x,) or not mask.any():
            raise ValueError('Expected a nonempty full decision-space feasible mask')
        self.state = mask.astype(complex) / np.sqrt(mask.sum())
        self.preparation_metrics = dict(target_build_seconds=time.perf_counter()-start,
            target_bytes=self.state.nbytes, feasible_count=int(mask.sum()),
            enumerated_in_runner=False, synthesis_performed=False)
        start = time.perf_counter()
        self.problem_ham = base.build_qubo_hamiltonian(Q, self.all_wires)
        self.preparation_metrics['hamiltonian_build_seconds'] = time.perf_counter()-start
        self.operations = None

    def synthesize(self, max_seconds=30., max_operations=200000):
        if self.operations is not None:
            return self.operations
        start = time.perf_counter()
        # A stack avoids the quadratic list-front insertion used by older helpers.
        with qml.QueuingManager.stop_recording():
            pending = [qml.StatePrep(self.state, wires=self.all_wires)]
            result = []
            while pending:
                if time.perf_counter()-start > max_seconds:
                    raise TimeoutError('GM preparation synthesis exceeded its time budget')
                if len(result)+len(pending) > max_operations:
                    raise RuntimeError('GM preparation exceeded its operation budget')
                op = pending.pop()
                if op.name in ('RY', 'RZ', 'CNOT', 'GlobalPhase'):
                    result.append(op)
                else:
                    pending.extend(reversed(op.decomposition()))
        self.operations = tuple(result)
        self.preparation_metrics.update(synthesis_performed=True,
            synthesis_seconds=time.perf_counter()-start, preparation_operations=len(result))
        return self.operations

    def opt_circuit(self):
        for op in self.synthesize():
            qml.apply(op)

    def mixer_circuit(self, beta):
        base.apply_grover_mixer(beta, self.all_wires, [self])

    def circuit(self, angles):
        self.opt_circuit()
        coeffs, terms = self.problem_ham.terms()
        for gamma, beta in angles:
            for coefficient, term in zip(coeffs, terms):
                if any(p != 'I' for p in qml.pauli.pauli_word_to_string(term)):
                    qml.MultiRZ(float(coefficient)*gamma, wires=term.wires)
            self.mixer_circuit(beta)
