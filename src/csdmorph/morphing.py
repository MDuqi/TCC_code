"""Aplicação direta da rotação e morphing gradual dos dados. Seções 3.6 e 3.9."""

from dataclasses import dataclass

import numpy as np

from csdmorph.csd import build_csd_input_matrix, csd
from csdmorph.rotation import rotation_at, rotation_matrix
from csdmorph.subspaces import full_basis, subspace_basis


@dataclass
class MorphSetup:
    """Tudo que o morphing precisa, calculado uma vez."""

    E: np.ndarray  # d×d, [E1 E2]
    U: np.ndarray  # d×d, diag(U1, U2)
    D: np.ndarray  # d×d, matriz CS
    theta: np.ndarray  # k ângulos principais
    k: int
    E1: np.ndarray  # d×k
    U1: np.ndarray  # k×k
    V1: np.ndarray  # k×k
    Cx: np.ndarray  # k×m, U1ᵀR1: X = (E1U1)·Cx
    Cy: np.ndarray  # k×m, V1ᵀR2: Y = (F1V1)·Cy


def prepare_morph(X: np.ndarray, Y: np.ndarray) -> MorphSetup:
    """Pipeline: subspace_basis → complemento → Q → csd → coeficientes Cx = U1ᵀR1, Cy = V1ᵀR2."""
    if X.shape != Y.shape:
        raise ValueError(f"X e Y precisam ter o mesmo shape (d, m): {X.shape} ≠ {Y.shape}")
    E1, R1 = subspace_basis(X)
    F1, R2 = subspace_basis(Y)
    _, E = full_basis(E1)
    _, F = full_basis(F1)
    k = X.shape[1]
    r = csd(build_csd_input_matrix(E, F), k)
    return MorphSetup(E, r.U, r.D, r.theta, k, E1, r.U1, r.V1, r.U1.T @ R1, r.V1.T @ R2)


def apply_rotation(setup: MorphSetup) -> np.ndarray:
    """Aplicação direta: W E1 U1 V1ᵀ R2, que deve reconstruir Y.

    Usa V1ᵀR2 = Cy (já guardado no setup).
    """
    s = setup
    return rotation_matrix(s.E, s.U, s.D) @ s.E1 @ s.U1 @ s.Cy


def morph_frame(t: float, setup: MorphSetup) -> np.ndarray:
    """quadro(t) = W(t) (E1 U1) ((1−t) Cx + t Cy), d×m."""
    s = setup
    W_t = rotation_at(t, s.E, s.U, s.D, s.theta, s.k)
    return W_t @ (s.E1 @ s.U1) @ ((1 - t) * s.Cx + t * s.Cy)


def morph_sequence(setup: MorphSetup, n_frames: int = 60) -> np.ndarray:
    """Quadros para t em linspace(0, 1, n_frames); shape (n_frames, d, m)."""
    return np.stack([morph_frame(t, setup) for t in np.linspace(0, 1, n_frames)])
