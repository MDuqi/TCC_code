import numpy as np
import pytest
from PIL import Image

from csdmorph.data import images_to_matrix
from csdmorph.render import image_grid, save_gif, save_png


@pytest.fixture
def images():
    return np.random.default_rng(0).random((5, 2, 3))  # 5 imagens 2×3


def test_grid_default_layout(images):
    grid = image_grid(images_to_matrix(images), (2, 3))
    assert grid.shape == (2 * 2, 3 * 3)  # 5 imagens → 3 colunas, 2 linhas
    assert np.array_equal(grid[0:2, 3:6], images[1])  # linha 0, coluna 1
    assert np.array_equal(grid[2:4, 0:3], images[3])  # linha 1, coluna 0
    assert np.all(grid[2:4, 6:9] == 0)  # célula vazia


def test_grid_explicit_rows(images):
    assert image_grid(images_to_matrix(images), (2, 3), rows=1).shape == (2, 15)


def test_grid_too_small_raises(images):
    with pytest.raises(ValueError):
        image_grid(images_to_matrix(images), (2, 3), rows=2, cols=2)


def test_save_png(tmp_path):
    img = np.array([[0.0, 1.0], [2.0, -1.0]])  # fora de [0, 1] é cortado
    save_png(img, tmp_path / "a.png", scale=3)
    out = np.asarray(Image.open(tmp_path / "a.png"))
    assert out.shape == (6, 6)
    assert out[0, 0] == 0 and out[0, 5] == 255 and out[5, 0] == 255 and out[5, 5] == 0


def test_save_gif(tmp_path, images):
    X = images_to_matrix(images)
    frames = np.stack([X, 1 - X, X])
    save_gif(frames, (2, 3), tmp_path / "sub" / "m.gif", scale=2, hold=2)
    gif = Image.open(tmp_path / "sub" / "m.gif")
    assert gif.is_animated
    assert gif.size == (9 * 2, 4 * 2)


def test_save_gif_ping_pong(tmp_path, images):
    X = images_to_matrix(images)
    frames = np.stack([X, 1 - X, 0.5 * X])
    save_gif(frames, (2, 3), tmp_path / "p.gif", hold=0)
    assert Image.open(tmp_path / "p.gif").n_frames == 4  # A, B, C, B → volta para A
