import numpy as np
import pytest


@pytest.fixture
def synthetic_pair():
    """Par (X, Y) aleatório d×m (uma amostra por coluna), com posto completo."""
    rng = np.random.default_rng(0)
    d, m = 30, 5
    return rng.standard_normal((d, m)), rng.standard_normal((d, m))
