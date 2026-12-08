"""Subespaço de cada conjunto (QR fino) e complemento ortogonal determinístico. Seções 3.1 e 3.2."""

import numpy as np


def subspace_basis(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """QR fino: devolve (E1 d×k, R1 k×m) com X = E1 @ R1. Erro se posto < m."""
    d, m = X.shape
    rank = np.linalg.matrix_rank(X)
    if rank < m:
        raise ValueError(f"X precisa de posto completo: posto = {rank}, m = {m}, d = {d} (exige-se m ≤ d)")
    return np.linalg.qr(X, mode="reduced")


def orthogonal_complement(E1: np.ndarray) -> np.ndarray:
    """E2 d×(d−k) com E1ᵀE2 = 0, via QR completo (determinístico, ao contrário do randn do Julia)."""
    k = E1.shape[1]
    return np.linalg.qr(E1, mode="complete")[0][:, k:]


def full_basis(E1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Devolve (E2, E) com E = [E1 E2] d×d ortogonal."""
    E2 = orthogonal_complement(E1)
    return E2, np.hstack([E1, E2])
