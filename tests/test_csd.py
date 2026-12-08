import numpy as np

from csdmorph.csd import verify_Q


def test_Q_orthogonal(csd_case):
    assert verify_Q(csd_case.Q)


def test_reconstruction(csd_case):
    r = csd_case.r
    assert np.allclose(r.U @ r.D @ r.V.T, csd_case.Q)


def test_U_V_orthogonal(csd_case):
    r = csd_case.r
    d = r.D.shape[0]
    assert np.allclose(r.U.T @ r.U, np.eye(d))
    assert np.allclose(r.V.T @ r.V, np.eye(d))


def test_D11_is_diag_cos(csd_case):
    r = csd_case.r
    assert np.allclose(r.D[: r.k, : r.k], np.diag(np.cos(r.theta)))


def test_D21_one_sine_per_column(csd_case):
    r = csd_case.r
    D21 = r.D[r.k :, : r.k]
    for i in range(r.k):
        nonzero = np.flatnonzero(np.abs(D21[:, i]) > 1e-8)
        assert len(nonzero) == 1
        assert np.isclose(abs(D21[nonzero[0], i]), np.sin(r.theta[i]))


def test_theta_sorted_in_range(csd_case):
    r = csd_case.r
    assert np.all(np.diff(r.theta) >= 0)
    assert np.all((r.theta >= 0) & (r.theta <= np.pi / 2))
