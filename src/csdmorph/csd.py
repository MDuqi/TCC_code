"""Decomposição seno-cosseno (CSD), porte da função Julia `csd`. Seções 3.3 e 3.4."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag


def build_csd_input_matrix(E: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Q = Eᵀ F (d×d). Ortogonal porque E e F são ortogonais."""
    return E.T @ F


def verify_Q(Q: np.ndarray) -> bool:
    """Qᵀ Q ≈ I."""
    return np.allclose(Q.T @ Q, np.eye(Q.shape[0]))


@dataclass
class CSDResult:
    U1: np.ndarray  # k×k
    U2: np.ndarray  # (d−k)×(d−k)
    V1: np.ndarray  # k×k
    V2: np.ndarray  # (d−k)×(d−k)
    U: np.ndarray  # d×d, diag(U1, U2)
    V: np.ndarray  # d×d, diag(V1, V2)
    D: np.ndarray  # d×d, Uᵀ Q V (matriz "CS")
    theta: np.ndarray  # k ângulos principais, crescentes, em [0, π/2]
    k: int


def csd(Q: np.ndarray, k: int) -> CSDResult:
    """SVDs completas de Q11 e Q22, monta U, V, D = Uᵀ Q V e θ = arctan2(‖D21[:, i]‖, σᵢ(Q11))."""
    U1, c, V1t = np.linalg.svd(Q[:k, :k])
    U2, _, V2t = np.linalg.svd(Q[k:, k:])
    V1, V2 = V1t.T, V2t.T  # numpy devolve Vᵀ; o Julia devolvia V
    U = block_diag(U1, U2)
    V = block_diag(V1, V2)
    D = U.T @ Q @ V
    # arctan2(sen, cos) em vez de arccos(c): perto de c = 1 o arccos só resolve θ ≳ 1,5e-8,
    # e ângulos que são 0 de verdade (subespaços que se intersectam) viravam rotações espúrias.
    # sen θᵢ = ‖coluna i de D21‖ (Seção 3.8). θ crescente, a menos de ruído ~1e-15 perto de 0.
    theta = np.arctan2(np.linalg.norm(D[k:, :k], axis=0), c)
    return CSDResult(U1, U2, V1, V2, U, V, D, theta, k)
