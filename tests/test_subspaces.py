import numpy as np
import pytest

from csdmorph.subspaces import full_basis, orthogonal_complement, subspace_basis


@pytest.fixture
def bases(synthetic_pair):
    X, _ = synthetic_pair
    E1, R1 = subspace_basis(X)
    E2, E = full_basis(E1)
    return X, E1, R1, E2, E


def test_shapes(bases):
    X, E1, R1, E2, E = bases
    d, m = X.shape
    assert E1.shape == (d, m) and R1.shape == (m, m)
    assert E2.shape == (d, d - m) and E.shape == (d, d)


def test_qr(bases):
    X, E1, R1, _, _ = bases
    assert np.allclose(E1.T @ E1, np.eye(E1.shape[1]))
    assert np.allclose(E1 @ R1, X)


def test_complement(bases):
    _, E1, _, E2, E = bases
    d = E.shape[0]
    assert np.allclose(E1.T @ E2, 0)
    assert np.allclose(E.T @ E, np.eye(d))
    assert np.allclose(E @ E.T, np.eye(d))  # só vale porque E é quadrada: E1E1ᵀ sozinha seria projeção


def test_complement_deterministic(bases):
    _, E1, _, E2, _ = bases
    assert np.array_equal(orthogonal_complement(E1), E2)


def test_rank_deficient_raises(synthetic_pair):
    X, _ = synthetic_pair
    X = X.copy()
    X[:, -1] = X[:, 0] + X[:, 1]  # última coluna dependente
    with pytest.raises(ValueError, match="posto"):
        subspace_basis(X)


def test_more_samples_than_features_raises():
    with pytest.raises(ValueError, match="posto"):
        subspace_basis(np.random.default_rng(0).standard_normal((3, 5)))
