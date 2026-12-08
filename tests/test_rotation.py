import numpy as np
import pytest

from csdmorph.rotation import rotation_at, rotation_core, rotation_matrix, sine_positions


def W_at(t, c):
    r = c.r
    return rotation_at(t, c.E, r.U, r.D, r.theta, r.k)


def test_P1_identity_at_zero(csd_case):
    assert np.allclose(W_at(0.0, csd_case), np.eye(csd_case.E.shape[0]))


@pytest.mark.parametrize("t", [0.25, 0.5, 0.9])
def test_P2_orthogonal(csd_case, t):
    W = W_at(t, csd_case)
    assert np.allclose(W.T @ W, np.eye(W.shape[0]))


def test_P3_end_maps_principal_vectors(csd_case):
    c, r = csd_case, csd_case.r
    assert np.allclose(W_at(1.0, c) @ c.E1 @ r.U1, c.F1 @ r.V1)


def test_full_rotation(csd_case):
    c, r = csd_case, csd_case.r
    W = rotation_matrix(c.E, r.U, r.D)
    assert np.allclose(W.T @ W, np.eye(W.shape[0]))
    assert np.allclose(W @ c.E1 @ r.U1, c.F1 @ r.V1)


@pytest.mark.parametrize("t", [0.25, 0.5, 0.9])
def test_P4_geodesic_matches_section_3_8(csd_case, t):
    c, r = csd_case, csd_case.r
    A, B = c.E1 @ r.U1, c.F1 @ r.V1
    G = B - A @ (A.T @ B)  # (I − AAᵀ)B
    sin = np.linalg.norm(G, axis=0)
    assert np.allclose(np.arctan2(sin, np.diag(A.T @ B)), r.theta)
    A_perp = G / sin
    expected = A * np.cos(t * r.theta) + A_perp * np.sin(t * r.theta)
    assert np.allclose(W_at(t, c) @ A, expected)


def test_vector_t(csd_case):
    r = csd_case.r
    # t vetor constante = t escalar
    assert np.allclose(rotation_core(np.full(r.k, 0.3), r.D, r.theta, r.k), rotation_core(0.3, r.D, r.theta, r.k))
    # só o plano 0 no fim: a coluna 0 de R vira a coluna 0 de D, as outras ficam paradas
    t = np.zeros(r.k)
    t[0] = 1.0
    R = rotation_core(t, r.D, r.theta, r.k)
    assert np.allclose(R[:, 0], r.D[:, 0])
    assert np.allclose(R[:, 1 : r.k], np.eye(R.shape[0])[:, 1 : r.k])


def test_sine_positions_warns_on_broken_structure(csd_case):
    r = csd_case.r
    D = r.D.copy()
    j, _ = sine_positions(D, r.k, r.theta)
    D[j[0] - 1, 0] = 0.1  # segundo não nulo na coluna 0
    with pytest.warns(UserWarning, match="exatamente um"):
        sine_positions(D, r.k, r.theta)
