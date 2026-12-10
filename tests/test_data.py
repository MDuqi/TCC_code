import numpy as np
import pytest
from PIL import Image

from csdmorph.data import (
    as_data_matrix,
    center_crop,
    images_to_matrix,
    load_image,
    load_image_folder,
    load_image_pair,
    matrix_to_images,
)


def test_as_data_matrix_shape_and_order():
    samples = np.arange(2 * 3 * 4).reshape(2, 3, 4)
    X = as_data_matrix(samples)
    assert X.shape == (12, 2)
    # coluna j = amostra j achatada em ordem row-major
    assert np.array_equal(X[:, 1], samples[1].reshape(-1))


def test_images_roundtrip():
    images = np.random.default_rng(0).random((5, 4, 3))
    assert np.array_equal(matrix_to_images(images_to_matrix(images), (4, 3)), images)


def test_load_image_folder(tmp_path):
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 256, size=(3, 4, 5), dtype=np.uint8)
    for i, img in enumerate(imgs):
        Image.fromarray(img).save(tmp_path / f"img_{i}.png")  # PNG: sem perda, permite comparação exata

    X, shape = load_image_folder(tmp_path, max_images=2, pattern="*.png")
    assert shape == (4, 5)
    assert X.shape == (20, 2)
    assert X.min() >= 0 and X.max() <= 1
    assert np.allclose(matrix_to_images(X, shape), imgs[:2] / 255.0)


def test_load_image_folder_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image_folder(tmp_path)


# --- Modo imagem única ---


def _save(path, array):
    Image.fromarray(array).save(path)
    return path


def test_load_image_rgb_to_gray(tmp_path):
    rgb = np.zeros((4, 6, 3), dtype=np.uint8)
    rgb[..., 0] = 255  # vermelho puro: L ≈ 0,299·255
    img = load_image(_save(tmp_path / "r.png", rgb))
    assert img.shape == (4, 6)
    assert np.allclose(img, 0.299, atol=0.01)


def test_center_crop_is_central():
    img = np.arange(5 * 7, dtype=float).reshape(5, 7)
    assert np.array_equal(center_crop(img, 3), img[1:4, 2:5])
    with pytest.raises(ValueError):
        center_crop(img, 6)


def test_load_image_pair_min_size_and_crop(tmp_path):
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (10, 14), dtype=np.uint8)
    b = rng.integers(0, 256, (12, 8), dtype=np.uint8)
    X, Y, info = load_image_pair(_save(tmp_path / "a.png", a), _save(tmp_path / "b.png", b))
    assert info["d"] == 8 and not info["resized"]
    assert info["src_shape"] == (10, 14) and info["tgt_shape"] == (12, 8)
    assert X.shape == Y.shape == (8, 8)
    assert np.allclose(X, a[1:9, 3:11] / 255.0)
    assert np.allclose(Y, b[2:10, 0:8] / 255.0)


def test_load_image_pair_max_size(tmp_path):
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (20, 20), dtype=np.uint8)
    b = rng.integers(0, 256, (24, 20), dtype=np.uint8)
    X, Y, info = load_image_pair(_save(tmp_path / "a.png", a), _save(tmp_path / "b.png", b), max_size=10)
    assert info["d"] == 10 and info["resized"]
    assert X.shape == Y.shape == (10, 10)
    assert X.min() >= 0 and X.max() <= 1
    # max_size maior que d: nada muda
    _, _, info = load_image_pair(tmp_path / "a.png", tmp_path / "b.png", max_size=50)
    assert info["d"] == 20 and not info["resized"]


def test_load_image_pair_warns_large(tmp_path):
    big = np.zeros((520, 520), dtype=np.uint8)
    p = _save(tmp_path / "big.png", big)
    with pytest.warns(UserWarning, match="d³"):
        load_image_pair(p, p)
