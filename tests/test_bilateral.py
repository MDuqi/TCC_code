import warnings

import numpy as np
import pytest

from csdmorph.bilateral import apply_bilateral, bilateral_frame, bilateral_sequence, prepare_bilateral

D_SIZE, K = 20, 6


@pytest.fixture
def images():
    rng = np.random.default_rng(0)
    return rng.random((D_SIZE, D_SIZE)), rng.random((D_SIZE, D_SIZE))


@pytest.fixture
def setup(images):
    return prepare_bilateral(*images, k=K)


def test_endpoints(images, setup):
    X, Y = images
    assert np.allclose(bilateral_frame(0.0, setup), X)
    assert np.allclose(bilateral_frame(1.0, setup), Y)


def test_sequence_shape(images, setup):
    frames = bilateral_sequence(setup, n_frames=5)
    assert frames.shape == (5, D_SIZE, D_SIZE)
    assert np.allclose(frames[0], images[0]) and np.allclose(frames[-1], images[1])


@pytest.mark.parametrize("side", ["col", "row"])
def test_rotation_ends_on_target(setup, side):
    s = getattr(setup, side)
    assert np.allclose(s.rotation(1.0) @ s.A, s.B)
    assert np.allclose(s.rotation(0.0), np.eye(D_SIZE))


@pytest.mark.parametrize("side", ["col", "row"])
@pytest.mark.parametrize("t", [0.25, 0.5, 0.9])
def test_rotation_orthogonal(setup, side, t):
    W = getattr(setup, side).rotation(t)
    assert np.allclose(W.T @ W, np.eye(D_SIZE))


def test_apply_bilateral(setup):
    s = setup
    assert np.allclose(apply_bilateral(s), s.col.B @ s.Cy @ s.row.B.T)


def test_core_is_rank_k_approximation(images, setup):
    X, _ = images
    U, S, Vt = np.linalg.svd(X)
    X_k = U[:, :K] * S[:K] @ Vt[:K]
    assert np.allclose(X - setup.Rx, X_k)
    assert np.isclose(setup.energy_x, (S[:K] ** 2).sum() / (S**2).sum())


@pytest.mark.parametrize("t", [0.3, 0.5, 0.7])
def test_transpose_symmetry(images, setup, t):
    X, Y = images
    s_t = prepare_bilateral(X.T, Y.T, k=K)
    assert np.allclose(bilateral_frame(t, s_t), bilateral_frame(t, setup).T)


def test_default_k_uses_rank():
    rng = np.random.default_rng(1)
    X = rng.random((D_SIZE, 3)) @ rng.random((3, D_SIZE))  # posto 3
    Y = rng.random((D_SIZE, D_SIZE))
    s = prepare_bilateral(X, Y)
    assert s.k == 3
    assert np.isclose(s.energy_x, 1.0) and np.allclose(s.Rx, 0)
    assert prepare_bilateral(Y, Y.T).k == D_SIZE // 2


@pytest.mark.parametrize("k", [0, D_SIZE // 2 + 1])
def test_invalid_k_out_of_range(images, k):
    with pytest.raises(ValueError, match="d//2"):
        prepare_bilateral(*images, k=k)


def test_invalid_k_above_rank(images):
    rng = np.random.default_rng(1)
    X = rng.random((D_SIZE, 3)) @ rng.random((3, D_SIZE))
    with pytest.raises(ValueError, match="posto"):
        prepare_bilateral(X, images[1], k=4)


def test_shape_mismatch(images):
    with pytest.raises(ValueError, match="quadradas"):
        prepare_bilateral(images[0], images[1][:, :-1])


def test_shared_empty_columns_no_spurious_rotation():
    """Imagens com as mesmas colunas vazias: os espaços-linha se intersectam (θ = 0 exato).

    Com θ = arccos(c), esses ângulos saíam ~1,5e-8 (resolução do arccos perto de 1), o código
    tentava girar planos inexistentes, avisava e errava quadro(1) em ~1e-8.
    """
    rng = np.random.default_rng(2)
    X, Y = rng.random((D_SIZE, D_SIZE)), rng.random((D_SIZE, D_SIZE))
    X[:, :4] = Y[:, :4] = 0  # espaço-linha das duas dentro de ℝ¹⁶ → k = 10 força interseção de dimensão ≥ 4
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = prepare_bilateral(X, Y)
        assert np.sum(s.row.theta < 1e-12) >= 4
        assert np.allclose(bilateral_frame(1.0, s), Y, rtol=0, atol=1e-12)
