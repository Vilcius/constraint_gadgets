"""Strict linear schedule selected on the original calibration/validation split."""
import numpy as np

ANGLE_SCHEME = 'calibrated_linear_ramp_v1'
MIXER_CONVENTION = 'positive_generator_grover_gap2_v1'


def linear_angles(depth, delta_gamma, delta_beta, normalization):
    """Return [native cost gamma, generator time b] for each layer."""
    if int(depth) != depth or depth < 1:
        raise ValueError("Depth must be a positive integer")
    if not all(np.isfinite(x) for x in (delta_gamma, delta_beta, normalization)):
        raise ValueError("Schedule parameters must be finite")
    if min(delta_gamma, delta_beta, normalization) <= 0:
        raise ValueError("Schedule scales and normalization must be positive")
    layers = np.arange(1, int(depth) + 1, dtype=float)
    return np.column_stack((2 * delta_gamma * layers / (depth * normalization),
                            delta_beta * (depth - layers + 1) / depth))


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
