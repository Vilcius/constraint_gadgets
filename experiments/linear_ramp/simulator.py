"""Selected generator times applied through the unchanged PC-QAOA gate circuit."""
import numpy as np
from core.dicke_state_prep import DickeStatePrep
from ..gate_budget.simulator import Simulator as CircuitSimulator
from .schedule import native_beta_factor


class Simulator(CircuitSimulator):
    """Change only deterministic angle assignment; retain the original operations."""

    def mixer(self, state, beta, tangent=False, reverse=False):
        derivative = np.zeros_like(state) if tangent else None
        operations = reversed(self.operations) if reverse else self.operations
        time = -beta if reverse else beta
        for operation in operations:
            factor = native_beta_factor(operation[0])
            native = time * factor
            if tangent:
                derivative = (self._operation(derivative, operation, native)
                              + factor * self._operation(state, operation, native, True))
            state = self._operation(state, operation, native)
        return (state, derivative) if tangent else state

    def native_angles(self, schedule):
        """Export ordered native mixer columns for reproducing the gate circuit."""
        kinds = ["xy" if isinstance(prep, DickeStatePrep) else "grover"
                 for prep in self.model.mixer_preps]
        kinds += ["rx"] * len(self.model.free_wires)
        factors = np.asarray([native_beta_factor(kind) for kind in kinds])
        return np.asarray(schedule)[:, 1, None] * factors[None, :], kinds
