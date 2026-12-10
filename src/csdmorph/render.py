"""Visualização: grids de imagens, PNG e GIF. Só faz sentido quando as amostras são imagens."""

import math
from pathlib import Path

import numpy as np
from PIL import Image

from csdmorph.data import matrix_to_images


def image_grid(X: np.ndarray, shape: tuple[int, int], rows=None, cols=None) -> np.ndarray:
    """Monta um grid 2D com as colunas de X como imagens h×w (grid quase quadrado por padrão).

    Células sobrando ficam pretas (0).
    """
    h, w = shape
    m = X.shape[1]
    if cols is None:
        cols = math.ceil(m / rows) if rows else math.ceil(math.sqrt(m))
    if rows is None:
        rows = math.ceil(m / cols)
    if rows * cols < m:
        raise ValueError(f"Grid {rows}×{cols} não cabe {m} imagens")
    images = np.zeros((rows * cols, h, w))
    images[:m] = matrix_to_images(X, shape)
    return images.reshape(rows, cols, h, w).transpose(0, 2, 1, 3).reshape(rows * h, cols * w)


def _to_pil(image2d: np.ndarray, scale: int) -> Image.Image:
    """Clip em [0, 1] → uint8 → imagem em tons de cinza ampliada com NEAREST (pixels nítidos)."""
    img = Image.fromarray(np.round(np.clip(image2d, 0, 1) * 255).astype(np.uint8), mode="L")
    return img.resize((img.width * scale, img.height * scale), Image.NEAREST)


def save_png(image2d: np.ndarray, path, scale: int = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _to_pil(image2d, scale).save(path)


def save_gif(frames, shape, path, fps=15, scale=2, hold=10, rows=None, cols=None) -> None:
    """Salva frames (n, d, m) como GIF em vaivém (t = 0 → 1 → 0), segurando o 1º e o último `hold` vezes."""
    images = [_to_pil(image_grid(f, shape, rows, cols), scale) for f in frames]
    # Volta sem repetir as pontas: o loop do GIF emenda o fim de volta no começo.
    images = [images[0]] * hold + images + [images[-1]] * hold + images[-2:0:-1]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(path, save_all=True, append_images=images[1:], duration=round(1000 / fps), loop=0)
