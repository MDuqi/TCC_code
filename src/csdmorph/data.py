"""Entrada de dados: converte amostras em matrizes d×m (uma amostra por coluna).

Junto com render.py, é o único módulo que sabe que os dados podem ser imagens.
"""

import gzip
import math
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


# --- Datasets IDX (formato do MNIST/EMNIST): um arquivo de imagens e um de rótulos ---


def read_idx(path) -> np.ndarray:
    """Lê um arquivo IDX de uint8, compactado (.gz) ou não, e devolve o array com o shape do cabeçalho.

    Cabeçalho: 2 bytes zero, 1 byte de tipo (0x08 = uint8), 1 byte com o nº de dimensões e
    um inteiro big-endian de 4 bytes por dimensão.
    """
    raw = Path(path).read_bytes()
    if raw[:2] == b"\x1f\x8b":  # assinatura do gzip; um IDX puro sempre começa com 00 00
        raw = gzip.decompress(raw)
    if len(raw) < 4 or raw[:3] != b"\x00\x00\x08" or raw[3] == 0:
        raise ValueError(f"Cabeçalho IDX inválido em {path}: esperado 00 00 08 <nº de dimensões>, veio {raw[:4].hex(' ')}")
    start = 4 + 4 * raw[3]
    if len(raw) < start:
        raise ValueError(f"Cabeçalho IDX incompleto em {path}")
    shape = tuple(int.from_bytes(raw[i : i + 4], "big") for i in range(4, start, 4))
    if len(raw) - start != math.prod(shape):
        raise ValueError(f"Tamanho errado em {path}: o cabeçalho {shape} pede {math.prod(shape)} bytes, há {len(raw) - start}")
    return np.frombuffer(raw, dtype=np.uint8, offset=start).reshape(shape)


def load_idx_class(
    images_path, labels_path, label: int, max_images: int = 100, transpose: bool = True, seed: int | None = None
) -> tuple[np.ndarray, tuple[int, int]]:
    """Seleciona até max_images imagens com o rótulo dado e devolve (X d×m em [0, 1], (h, w)).

    transpose=True desfaz a transposição do arquivo (caso do EMNIST); (h, w) já é a forma final.
    seed=None pega as primeiras, na ordem do arquivo; seed=int sorteia sem reposição.
    """
    images, labels = read_idx(images_path), read_idx(labels_path)
    if images.ndim != 3 or labels.ndim != 1:
        raise ValueError(f"Esperado imagens (n, h, w) e rótulos (n,); veio {images.shape} e {labels.shape}")
    if len(images) != len(labels):
        raise ValueError(f"{len(images)} imagens, mas {len(labels)} rótulos")

    index = np.flatnonzero(labels == label)
    if index.size == 0:
        raise ValueError(f"Nenhuma imagem com o rótulo {label}; rótulos no arquivo: {np.unique(labels).tolist()}")
    if index.size < max_images:
        warnings.warn(f"Rótulo {label}: só há {index.size} imagens (pedidas {max_images}).")
    if seed is None:
        index = index[:max_images]
    else:
        index = np.random.default_rng(seed).choice(index, min(max_images, index.size), replace=False)

    selected = images[index]
    if transpose:
        selected = selected.transpose(0, 2, 1)
    return images_to_matrix(selected) / 255.0, selected.shape[1:]


def find_idx_files(data_root, split: str = "train") -> tuple[Path, Path]:
    """Acha em data_root exatamente um arquivo de imagens e um de rótulos do split, com ou sem .gz."""

    def find_one(pattern: str) -> Path:
        files = sorted(f for f in Path(data_root).glob(pattern) if f.is_file())
        if len(files) != 1:
            found = ", ".join(f.name for f in files) or "nenhum"
            raise ValueError(f"Esperado exatamente um arquivo '{pattern}' em {data_root}; encontrado: {found}")
        return files[0]

    return find_one(f"*{split}-images-idx3-ubyte*"), find_one(f"*{split}-labels-idx1-ubyte*")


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
