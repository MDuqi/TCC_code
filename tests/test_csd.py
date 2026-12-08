import numpy as np
import pytest

from csdmorph.csd import build_csd_input_matrix, csd, verify_Q
from csdmorph.subspaces import full_basis, subspace_basis


@pytest.fixture
def csd_case(synthetic_pair):
    X, Y = synthetic_pair
    E1, _ = subspace_basis(X)
    F1, _ = subspace_basis(Y)
    _, E = full_basis(E1)
    _, F = full_basis(F1)
    Q = build_csd_input_matrix(E, F)
    k = X.shape[1]
    return Q, csd(Q, k)


def test_Q_orthogonal(csd_case):
    Q, _ = csd_case
    assert verify_Q(Q)


def test_reconstruction(csd_case):
    Q, r = csd_case
    assert np.allclose(r.U @ r.D @ r.V.T, Q)


def test_U_V_orthogonal(csd_case):
    Q, r = csd_case
    d = Q.shape[0]
    assert np.allclose(r.U.T @ r.U, np.eye(d))
    assert np.allclose(r.V.T @ r.V, np.eye(d))


def test_D11_is_diag_cos(csd_case):
    _, r = csd_case
    assert np.allclose(r.D[: r.k, : r.k], np.diag(np.cos(r.theta)))


def test_D21_one_sine_per_column(csd_case):
    _, r = csd_case
    D21 = r.D[r.k :, : r.k]
    for i in range(r.k):
        nonzero = np.flatnonzero(np.abs(D21[:, i]) > 1e-8)
        assert len(nonzero) == 1
        assert np.isclose(abs(D21[nonzero[0], i]), np.sin(r.theta[i]))


def test_theta_sorted_in_range(csd_case):
    _, r = csd_case
    assert np.all(np.diff(r.theta) >= 0)
    assert np.all((r.theta >= 0) & (r.theta <= np.pi / 2))
