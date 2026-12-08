import numpy as np
import pytest
from PIL import Image

from csdmorph.data import as_data_matrix, images_to_matrix, load_image_folder, matrix_to_images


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
