"""Strict linear schedule selected on the original calibration/validation split."""
import numpy as np
from ..gate_budget_linear_ramp.schedule import linear_angles

ANGLE_SCHEME = 'calibrated_linear_ramp_v1'
MIXER_CONVENTION = 'positive_generator_grover_gap2_v1'


def native_beta_factor(kind):
    return {'grover': 2*np.pi, 'xy': 1., 'rx': -2.}[kind]


def cost_scale(simulator):
    p=abs(simulator.initial)**2
    e=simulator.phase_energy
    mean=float(p@e)
    value=float(np.sqrt(max(0.,p@((e-mean)**2))))
    if value > 1e-12 and np.isfinite(value):
        return value
    coefficients=[abs(float(np.real(c))) for word,c in simulator.model.problem_ham.pauli_rep.items() if word]
    return max(coefficients,default=1.) or 1.
