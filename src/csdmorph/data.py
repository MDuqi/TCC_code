"""Entrada de dados: converte amostras em matrizes d×m (uma amostra por coluna).

Junto com render.py, é o único módulo que sabe que os dados podem ser imagens.
"""

from pathlib import Path

import numpy as np
from PIL import Image


def as_data_matrix(samples: np.ndarray) -> np.ndarray:
    """(m, ...) → (d, m): achata cada amostra (row-major) numa coluna. Serve para qualquer tipo de dado."""
    samples = np.asarray(samples, dtype=np.float64)
    return samples.reshape(samples.shape[0], -1).T


def images_to_matrix(images: np.ndarray) -> np.ndarray:
    """(m, h, w) → (d, m), com d = h·w."""
    return as_data_matrix(images)


def matrix_to_images(X: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """(d, m) → (m, h, w). Inverso de images_to_matrix."""
    return X.T.reshape(-1, *shape)


def load_image_folder(folder, max_images=100, pattern="*.jpg") -> tuple[np.ndarray, tuple[int, int]]:
    """Lê até max_images imagens em tons de cinza, escala para [0, 1] e devolve (X d×m, (h, w)).

    Os arquivos são ordenados por nome (sorted), então o resultado é determinístico.
    """
    files = sorted(Path(folder).glob(pattern))[:max_images]
    if not files:
        raise FileNotFoundError(f"Nenhum arquivo '{pattern}' em {folder}")
    images = [np.asarray(Image.open(f).convert("L"), dtype=np.float64) / 255.0 for f in files]
    shape = images[0].shape
    if any(img.shape != shape for img in images):
        raise ValueError(f"Imagens com tamanhos diferentes em {folder}")
    return images_to_matrix(np.stack(images)), shape
