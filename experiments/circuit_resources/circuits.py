"""Circuit construction and ancilla-free gate synthesis.

Each method's executable circuit is built from the classes in ``core/``. Each Grover-mixer
reflection is implemented as one multi-controlled phase gate, which is exactly equal to
the cascade of multi-controlled RZ gates used for differentiation in
``core.qaoa_base.apply_grover_mixer``. Every gate on three or more qubits is synthesized
in isolation with Qiskit, so no ancilla qubits are introduced, and all gates are
translated to the gate set {RX, RY, RZ, H, X, Y, Z, T, S, CNOT}.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASIS = ["rx", "ry", "rz", "h", "x", "y", "z", "t", "s", "cx"]
METHODS = ["PC-QAOA", "QAOA+", "GM-QAOA", "PenaltyQAOA"]


def configure(threads=None):
    """Configure numerical libraries and CPU-only 64-bit JAX."""
    for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS"]:
        os.environ[name] = str(threads) if threads is not None else os.environ.get(name, "6")
    os.environ["JAX_ENABLE_X64"] = "true"
    os.environ["JAX_PLATFORMS"] = "cpu"


def load_manifest():
    return json.loads((ROOT / "experiments/artifacts/manifest.json").read_text())["instances"]


def patch_reflection(mode):
    """mode='single': one multi-controlled PhaseShift; mode='chain': the cascade in core."""
    import numpy as np
    import pennylane as qml
    from core import qaoa_base as base
    global _ORIGINAL
    if "_ORIGINAL" not in globals():
        _ORIGINAL = base.apply_grover_mixer
    if mode == "chain":
        base.apply_grover_mixer = _ORIGINAL
        return

    def apply_grover_mixer(beta, all_wires, state_prep_circuits):
        for gadget in reversed(state_prep_circuits):
            qml.adjoint(gadget.opt_circuit)()
        for wire in all_wires:
            qml.PauliX(wires=wire)
        phi = beta / np.pi  # same phase as the cascade in core.qaoa_base
        if len(all_wires) == 1:
            qml.PhaseShift(phi, wires=all_wires[0])
        else:
            qml.ctrl(qml.PhaseShift(phi, wires=all_wires[-1]), control=list(all_wires[:-1]))
        for wire in all_wires:
            qml.PauliX(wires=wire)
        for gadget in state_prep_circuits:
            gadget.opt_circuit()

    base.apply_grover_mixer = apply_grover_mixer


def build_ops(method, inst, p, angle=0.3):
    import numpy as np
    import pennylane as qml
    from core import constraint_handler as ch
    from core import qaoa_base as base
    angles = np.full((p, 2), angle)
    if method == "PC-QAOA":
        from core.pc_qaoa import PCQAOA
        m = PCQAOA(np.asarray(inst["Q"], float), ch.parse_constraints(inst["constraints"]),
                   inst["structural_indices"], inst["penalty_indices"],
                   penalty_pen=float(inst["delta"]), angle_strategy="QAOA", n_layers=p,
                   gadget_preparation="stateprep", compile_on_init=False)
        fn, wires, n_slack = (lambda: m.circuit(angles)), m.all_wires, m.n_slack
    elif method == "GM-QAOA":
        from core.gm_qaoa import GMQAOA
        m = GMQAOA(inst["Q"], inst["feasible_mask"])
        fn, wires, n_slack = (lambda: m.circuit(angles)), m.all_wires, 0
    elif method == "QAOA+":
        from core.qaoa_plus import QAOAPlus
        m = QAOAPlus(np.asarray(inst["Q"]), inst["constraints"], angle_strategy="QAOA",
                     feasible_states=inst["feasible_bitstrings"], compile_on_init=False)
        m.n_layers = p
        fn, wires, n_slack = (lambda: m.circuit(angles)), m.all_wires, 0
    elif method == "PenaltyQAOA":
        from core.penalty_qaoa import PenaltyQAOA
        m = PenaltyQAOA(np.asarray(inst["Q"], float), inst["constraints"], penalty=1.0,
                        angle_strategy="QAOA", n_layers=p, compile_on_init=False)
        unit = base.build_penalty_hamiltonian(m.parsed_constraints, m.slack_info, 1.0,
                                              fallback_wire=m.x_wires[0])
        q_rep, p_rep = m.qubo_Ham.pauli_rep, unit.pauli_rep
        words = [w for w in dict.fromkeys([*q_rep, *p_rep])
                 if q_rep.get(w, 0) != 0 or p_rep.get(w, 0) != 0]
        delta = float(inst["delta"])
        ham = qml.Hamiltonian([float(np.real(q_rep.get(w, 0) + delta * p_rep.get(w, 0))) for w in words],
                              [w.operation(wire_order=m.all_wires) for w in words])
        fn, wires, n_slack = (lambda: m.qaoa_circuit(angles, hamiltonian=ham)), m.all_wires, m.n_slack
    else:
        raise ValueError(method)
    with qml.queuing.AnnotatedQueue() as q:
        fn()
    ops = qml.tape.QuantumScript.from_queue(q).operations
    return ops, list(wires), n_slack


_CACHE = {}


def _num(x):
    import numpy as np
    return float(np.real(np.asarray(x)))


def base_gate(op):
    """Qiskit Gate acting on len(op.wires) qubits, same qubit order as op.wires."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import library as L
    name = op.name
    simple = {"PauliX": L.XGate, "PauliY": L.YGate, "PauliZ": L.ZGate, "Hadamard": L.HGate,
              "S": L.SGate, "T": L.TGate, "CNOT": L.CXGate, "CZ": L.CZGate, "CY": L.CYGate,
              "SWAP": L.SwapGate, "Toffoli": L.CCXGate}
    rot = {"RX": L.RXGate, "RY": L.RYGate, "RZ": L.RZGate, "PhaseShift": L.PhaseGate,
           "CRX": L.CRXGate, "CRY": L.CRYGate, "CRZ": L.CRZGate,
           "ControlledPhaseShift": L.CPhaseGate}
    if name in simple:
        return simple[name]()
    if name in rot:
        return rot[name](_num(op.parameters[0]))
    if name.startswith("Adjoint("):
        return base_gate(op.base).inverse()
    if name == "MultiRZ":
        k = len(op.wires)
        qc = QuantumCircuit(k)
        for i in range(k - 1):
            qc.cx(i, i + 1)
        qc.rz(_num(op.parameters[0]), k - 1)
        for i in reversed(range(k - 1)):
            qc.cx(i, i + 1)
        return qc.to_gate(label="MultiRZ")
    if name.startswith("C(") or getattr(op, "control_wires", None) and hasattr(op, "base"):
        ctrl = list(op.control_wires)
        values = list(getattr(op, "control_values", [True] * len(ctrl)))
        state = "".join("1" if v else "0" for v in reversed(values))
        return base_gate(op.base).control(len(ctrl), ctrl_state=state)
    # fall back to PennyLane's own decomposition
    k = len(op.wires)
    qc = QuantumCircuit(k)
    index = {w: i for i, w in enumerate(op.wires)}
    for sub in op.decomposition():
        qc.append(base_gate(sub), [index[w] for w in sub.wires])
    return qc.to_gate(label=name)


def synthesize_isolated(gate):
    """Ancilla-free synthesis of one gate into the basis (cached by structure+params)."""
    from qiskit import QuantumCircuit, transpile
    key = (gate.name, gate.num_qubits, tuple(round(float(x), 10) for x in gate.params
                                              if isinstance(x, (int, float))),
           getattr(gate, "ctrl_state", None), repr(getattr(gate, "base_gate", None)))
    if key not in _CACHE:
        qc = QuantumCircuit(gate.num_qubits)
        qc.append(gate, range(gate.num_qubits))
        _CACHE[key] = transpile(qc, basis_gates=BASIS, optimization_level=0)
    return _CACHE[key]


def to_qiskit(ops, wires):
    from qiskit import QuantumCircuit, transpile
    index = {w: i for i, w in enumerate(wires)}
    qc = QuantumCircuit(len(wires))
    for op in ops:
        gate = base_gate(op)
        qubits = [index[w] for w in op.wires]
        if gate.num_qubits >= 3:
            qc.compose(synthesize_isolated(gate), qubits=qubits, inplace=True)
        else:
            qc.append(gate, qubits)
    # Only 1- and 2-qubit gates remain, so translation cannot introduce ancillas.
    return transpile(qc, basis_gates=BASIS, optimization_level=0)


def metrics(qc):
    ops = qc.count_ops()
    total = sum(v for k, v in ops.items() if k not in ("barrier", "measure"))
    cx = ops.get("cx", 0)
    return dict(total_gates=int(total), cnot=int(cx), one_qubit=int(total - cx),
                depth=int(qc.depth()), two_qubit_depth=int(qc.depth(lambda i: i.operation.num_qubits == 2)))
