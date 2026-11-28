"""Fixed linear ramps in the existing PC-QAOA circuit's angle convention."""
import numpy as np

ANGLE_SCHEME = "linear_ramp_mixer_scaled"
MIXER_CONVENTION = "positive_generator_evolution_v1"


def native_beta_factor(kind):
    """Translate positive generator time to the repository's native mixer angle."""
    return {"grover": np.pi, "xy": 1., "rx": -2.}[kind]


def cost_scale(hamiltonian):
    """Use all nonidentity Pauli coefficients, including penalties and slacks."""
    weights = [abs(float(np.real(value)))
               for word, value in hamiltonian.pauli_rep.items() if word]
    scale = max(weights, default=0.0)
    if not np.isfinite(scale):
        raise ValueError("Nonfinite Hamiltonian coefficient")
    return scale if scale > 0 else 1.0


def linear_angles(depth, delta_gamma, delta_beta, normalization):
    """Return [native cost gamma, generator time b] for each layer.

    Cost gates implement exp(-i gamma H/2). Mixer time is converted separately
    for Grover, XY and RX; it is not a shared native gate angle.
    """
    if int(depth) != depth or depth < 1:
        raise ValueError("Depth must be a positive integer")
    if not all(np.isfinite(x) for x in (delta_gamma, delta_beta, normalization)):
        raise ValueError("Schedule parameters must be finite")
    if min(delta_gamma, delta_beta, normalization) <= 0:
        raise ValueError("Schedule scales and normalization must be positive")
    layers = np.arange(1, int(depth) + 1, dtype=float)
    return np.column_stack((2 * delta_gamma * layers / (depth * normalization),
                            delta_beta * (depth - layers + 1) / depth))
