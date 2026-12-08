"""Matrizes de rotação a partir da saída da CSD: completa (W) e parcial (W(t)). Seções 3.6 e 3.7."""

import warnings

import numpy as np

# Limiar para considerar uma entrada de D "não nula" (o ruído numérico fica em ~1e-14).
_NONZERO = 1e-8


def rotation_matrix(E: np.ndarray, U: np.ndarray, D: np.ndarray) -> np.ndarray:
    """W = E U D Uᵀ Eᵀ (rotação completa, d×d ortogonal)."""
    return E @ U @ D @ U.T @ E.T


def sine_positions(D: np.ndarray, k: int, theta: np.ndarray, tol: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Para cada plano i: linha jᵢ ≥ k do seno em D[:, i] e sinal σᵢ.

    Avisa se a estrutura esperada quebrar (caso degenerado): coluna com mais de um
    não nulo, ou dois planos usando a mesma linha jᵢ.
    """
    D21 = np.abs(D[k:, :k])
    j = k + D21.argmax(axis=0)
    sigma = np.sign(D[j, np.arange(k)])

    active = theta > tol  # com θ ≈ 0 não há seno, e jᵢ não é usado
    n_nonzero = (D21 > _NONZERO).sum(axis=0)
    bad = np.flatnonzero(active & (n_nonzero != 1))
    if bad.size:
        warnings.warn(f"D21 não tem exatamente um não nulo nas colunas {bad.tolist()}; use a Seção 3.8.")
    if len(set(j[active].tolist())) < active.sum():
        warnings.warn("Dois planos usam a mesma linha jᵢ: R(t) não seria ortogonal; use a Seção 3.8.")
    return j, sigma


def rotation_core(t, D: np.ndarray, theta: np.ndarray, k: int, tol: float = 1e-12) -> np.ndarray:
    """R(t) d×d: uma rotação de ângulo tᵢθᵢ em cada plano (i, jᵢ). t escalar ou vetor de tamanho k."""
    t = np.broadcast_to(np.asarray(t, dtype=np.float64), (k,))
    j, sigma = sine_positions(D, k, theta, tol)
    R = np.eye(D.shape[0])
    for i in np.flatnonzero(theta > tol):
        c, s = np.cos(t[i] * theta[i]), sigma[i] * np.sin(t[i] * theta[i])
        R[i, i] = R[j[i], j[i]] = c
        R[j[i], i] = s
        R[i, j[i]] = -s
    return R


def rotation_at(t, E: np.ndarray, U: np.ndarray, D: np.ndarray, theta: np.ndarray, k: int) -> np.ndarray:
    """W(t) = E U R(t) Uᵀ Eᵀ."""
    return E @ U @ rotation_core(t, D, theta, k) @ U.T @ E.T
