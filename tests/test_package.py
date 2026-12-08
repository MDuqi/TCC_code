import numpy as np

import csdmorph


def test_version():
    assert csdmorph.__version__ == "0.1.0"


def test_synthetic_pair(synthetic_pair):
    X, Y = synthetic_pair
    assert X.shape == Y.shape == (30, 5)
    assert np.linalg.matrix_rank(X) == np.linalg.matrix_rank(Y) == 5
