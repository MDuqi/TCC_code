"""Modo imagem única: CSD bilateral (espaço-coluna e espaço-linha) entre duas matrizes d×d.

Cada lado gira pela sua própria geodésica (uma CSD por lado), o núcleo k×k é interpolado
e o resíduo fora do posto k é misturado linearmente:

    quadro(t) = W_col(t) A_col [(1−t)Cx + t Cy] A_rowᵀ W_row(t)ᵀ + (1−t)Rx + t Ry
"""

from dataclasses import dataclass

import numpy as np

from csdmorph.csd import build_csd_input_matrix, csd
from csdmorph.rotation import rotation_at, rotation_matrix
from csdmorph.subspaces import full_basis


@dataclass
class SideSetup:
    """CSD de um lado (colunas ou linhas): tudo que W(t) precisa, mais os vetores principais."""

    E: np.ndarray  # d×d, [E1 E2]
    U: np.ndarray  # d×d, diag(U1, U2)
    D: np.ndarray  # d×d, matriz CS
    theta: np.ndarray  # k ângulos principais
    k: int
    A: np.ndarray  # d×k, E1 U1 (vetores principais da origem)
    B: np.ndarray  # d×k, F1 V1 (vetores principais do destino)

    def rotation(self, t) -> np.ndarray:
        """W(t) = E U R(t) Uᵀ Eᵀ."""
        return rotation_at(t, self.E, self.U, self.D, self.theta, self.k)


def side_csd(E1: np.ndarray, F1: np.ndarray, k: int) -> SideSetup:
    """Reutiliza o pipeline do modo dataset: complemento → Q → CSD → A = E1 U1, B = F1 V1."""
    _, E = full_basis(E1)
    _, F = full_basis(F1)
    r = csd(build_csd_input_matrix(E, F), k)
    return SideSetup(E, r.U, r.D, r.theta, k, E1 @ r.U1, F1 @ r.V1)


@dataclass
class BilateralSetup:
    col: SideSetup
    row: SideSetup
    k: int
    Cx: np.ndarray  # k×k, A_colᵀ X A_row
    Cy: np.ndarray  # k×k, B_colᵀ Y B_row
    Rx: np.ndarray  # d×d, X − (aproximação de posto k)
    Ry: np.ndarray  # d×d
    energy_x: float  # Σσ²(k primeiros) / Σσ² de X
    energy_y: float


def _choose_k(X: np.ndarray, Y: np.ndarray, k) -> int:
    """k ≤ d//2 (rotation.py precisa de d ≥ 2k) e k ≤ posto das duas imagens."""
    d = X.shape[0]
    rx, ry = np.linalg.matrix_rank(X), np.linalg.matrix_rank(Y)
    if k is None:
        k = min(d // 2, rx, ry)
    if not 1 <= k <= d // 2:
        raise ValueError(f"k = {k} inválido: precisa de 1 ≤ k ≤ d//2 = {d // 2}")
    if k > min(rx, ry):
        raise ValueError(f"k = {k} maior que o posto das imagens (posto X = {rx}, posto Y = {ry})")
    return k


def prepare_bilateral(X: np.ndarray, Y: np.ndarray, k=None) -> BilateralSetup:
    """SVD das duas imagens → bases de posto k de cada lado → uma CSD por lado → núcleos e resíduos."""
    if X.shape != Y.shape or X.shape[0] != X.shape[1]:
        raise ValueError(f"X e Y precisam ser quadradas e do mesmo tamanho: {X.shape}, {Y.shape}")
    k = _choose_k(X, Y, k)

    Ux, Sx, Vxt = np.linalg.svd(X)
    Uy, Sy, Vyt = np.linalg.svd(Y)
    col = side_csd(Ux[:, :k], Uy[:, :k], k)
    row = side_csd(Vxt[:k].T, Vyt[:k].T, k)

    Cx = col.A.T @ X @ row.A
    Cy = col.B.T @ Y @ row.B
    Rx = X - col.A @ Cx @ row.A.T
    Ry = Y - col.B @ Cy @ row.B.T
    return BilateralSetup(col, row, k, Cx, Cy, Rx, Ry, _energy(Sx, k), _energy(Sy, k))


def _energy(S: np.ndarray, k: int) -> float:
    """Fração da energia (Σσ²) capturada pelos k primeiros valores singulares."""
    return float((S[:k] ** 2).sum() / (S**2).sum())


def bilateral_frame(t: float, s: BilateralSetup) -> np.ndarray:
    """quadro(t), d×d."""
    core = (1 - t) * s.Cx + t * s.Cy
    rotated = s.col.rotation(t) @ s.col.A @ core @ s.row.A.T @ s.row.rotation(t).T
    return rotated + (1 - t) * s.Rx + t * s.Ry


def bilateral_sequence(s: BilateralSetup, n_frames: int = 60) -> np.ndarray:
    """Quadros para t em linspace(0, 1, n_frames); shape (n_frames, d, d)."""
    return np.stack([bilateral_frame(t, s) for t in np.linspace(0, 1, n_frames)])


def apply_bilateral(s: BilateralSetup) -> np.ndarray:
    """Aplicação direta: W_col A_col Cy A_rowᵀ W_rowᵀ, que deve dar Y_k = B_col Cy B_rowᵀ."""
    W_col = rotation_matrix(s.col.E, s.col.U, s.col.D)
    W_row = rotation_matrix(s.row.E, s.row.U, s.row.D)
    return W_col @ s.col.A @ s.Cy @ s.row.A.T @ W_row.T
