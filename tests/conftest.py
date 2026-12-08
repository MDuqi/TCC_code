from types import SimpleNamespace

import numpy as np
import pytest

from csdmorph.csd import build_csd_input_matrix, csd
from csdmorph.subspaces import full_basis, subspace_basis


@pytest.fixture
def synthetic_pair():
    """Par (X, Y) aleatório d×m (uma amostra por coluna), com posto completo."""
    rng = np.random.default_rng(0)
    d, m = 30, 5
    return rng.standard_normal((d, m)), rng.standard_normal((d, m))


@pytest.fixture
def csd_case(synthetic_pair):
    """Pipeline até a CSD: bases E1, F1, E, F, a matriz Q e o resultado r da CSD."""
    X, Y = synthetic_pair
    E1, R1 = subspace_basis(X)
    F1, R2 = subspace_basis(Y)
    _, E = full_basis(E1)
    _, F = full_basis(F1)
    Q = build_csd_input_matrix(E, F)
    return SimpleNamespace(X=X, Y=Y, E1=E1, R1=R1, F1=F1, R2=R2, E=E, F=F, Q=Q, r=csd(Q, X.shape[1]))
