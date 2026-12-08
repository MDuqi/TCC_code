import numpy as np
import pytest

from csdmorph.morphing import apply_rotation, morph_frame, morph_sequence, prepare_morph


@pytest.fixture
def setup(synthetic_pair):
    return prepare_morph(*synthetic_pair)


def test_apply_rotation_reconstructs_Y(synthetic_pair, setup):
    assert np.allclose(apply_rotation(setup), synthetic_pair[1])


def test_frame_endpoints(synthetic_pair, setup):
    X, Y = synthetic_pair
    assert np.allclose(morph_frame(0.0, setup), X)
    assert np.allclose(morph_frame(1.0, setup), Y)


def test_sequence_shape_and_endpoints(synthetic_pair, setup):
    X, Y = synthetic_pair
    frames = morph_sequence(setup, n_frames=7)
    assert frames.shape == (7, *X.shape)
    assert np.allclose(frames[0], X) and np.allclose(frames[-1], Y)


def test_continuity(setup):
    def max_step(n):
        return np.abs(np.diff(morph_sequence(setup, n), axis=0)).max()

    assert max_step(40) < max_step(10)


def test_shape_mismatch_raises(synthetic_pair):
    X, Y = synthetic_pair
    with pytest.raises(ValueError, match="shape"):
        prepare_morph(X, Y[:, :-1])
