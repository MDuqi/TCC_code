"""Entrada de dados: converte amostras em matrizes d×m (uma amostra por coluna).

Junto com render.py, é o único módulo que sabe que os dados podem ser imagens.
"""

import warnings
from pathlib import Path

import numpy as np
from PIL import Image

# Acima disso o custo (QR, SVD e W(t) em matrizes d×d, ~d³) fica alto.
_LARGE_D = 512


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


# --- Modo imagem única: duas imagens soltas, cada uma vira uma matriz d×d ---


def load_image(path) -> np.ndarray:
    """Lê uma imagem (qualquer formato do Pillow), converte para tons de cinza e escala para [0, 1]. Devolve (h, w)."""
    with Image.open(path) as img:
        return np.asarray(img.convert("L"), dtype=np.float64) / 255.0


def center_crop(img: np.ndarray, d: int) -> np.ndarray:
    """Recorte central d×d, com offsets (h−d)//2 e (w−d)//2."""
    h, w = img.shape
    if d > min(h, w):
        raise ValueError(f"Recorte {d}×{d} maior que a imagem {h}×{w}")
    top, left = (h - d) // 2, (w - d) // 2
    return img[top : top + d, left : left + d]


def load_image_pair(src, tgt, max_size: int | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Carrega origem e destino no mesmo formato d×d (a imagem é a própria matriz).

    1. d = min(h_src, w_src, h_tgt, w_tgt);
    2. recorte central das duas para d×d;
    3. se max_size for dado e d > max_size, redimensiona as duas para max_size×max_size (LANCZOS).
    """
    X, Y = load_image(src), load_image(tgt)
    info = {"src_shape": X.shape, "tgt_shape": Y.shape}
    d = min(*X.shape, *Y.shape)
    X, Y = center_crop(X, d), center_crop(Y, d)

    resized = max_size is not None and d > max_size
    if resized:
        d = max_size
        # LANCZOS pode passar um pouco de [0, 1]; o clip mantém a convenção de pixels.
        X, Y = (
            np.clip(np.asarray(Image.fromarray(img.astype(np.float32)).resize((d, d), Image.LANCZOS), dtype=np.float64), 0, 1)
            for img in (X, Y)
        )
    if d > _LARGE_D:
        warnings.warn(f"d = {d} > {_LARGE_D}: o custo cresce com d³; considere --max-size.")
    info.update(d=d, resized=resized)
    return X, Y, info
