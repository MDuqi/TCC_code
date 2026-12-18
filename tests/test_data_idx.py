import gzip

import numpy as np
import pytest

from csdmorph.data import find_idx_files, load_idx_class, matrix_to_images, read_idx


def write_idx(path, array):
    """Escreve um array uint8 em IDX; comprime se o nome terminar em .gz."""
    raw = bytes([0, 0, 8, array.ndim]) + b"".join(n.to_bytes(4, "big") for n in array.shape) + array.tobytes()
    path.write_bytes(gzip.compress(raw) if path.suffix == ".gz" else raw)
    return path


@pytest.fixture
def dataset(tmp_path):
    """12 imagens 3×5 (não quadradas, para distinguir a transposição) com rótulos 0, 1, 2, 0, 1, 2, ..."""
    images = np.random.default_rng(0).integers(0, 256, (12, 3, 5), dtype=np.uint8)
    labels = np.arange(12, dtype=np.uint8) % 3
    return images, write_idx(tmp_path / "images.gz", images), write_idx(tmp_path / "labels", labels)


@pytest.mark.parametrize("name", ["a-ubyte", "a-ubyte.gz"])
def test_read_idx(tmp_path, name):
    array = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
    out = read_idx(write_idx(tmp_path / name, array))
    assert out.dtype == np.uint8 and np.array_equal(out, array)


def test_read_idx_big_endian_dimension(tmp_path):
    array = np.zeros(300, dtype=np.uint8)  # 300 > 255: só dá certo lendo os 4 bytes em big-endian
    assert read_idx(write_idx(tmp_path / "a", array)).shape == (300,)


@pytest.mark.parametrize(
    "raw, message",
    [
        (b"", "inválido"),
        (b"\x00\x01\x08\x01\x00\x00\x00\x01\x07", "inválido"),  # bytes 0-1 diferentes de zero
        (b"\x00\x00\x0d\x01\x00\x00\x00\x01\x07", "inválido"),  # tipo float32
        (b"\x00\x00\x08\x03\x00\x00", "incompleto"),
        (b"\x00\x00\x08\x01\x00\x00\x00\x05\x07", "Tamanho errado"),  # pede 5 bytes, há 1
    ],
)
def test_read_idx_invalid(tmp_path, raw, message):
    (tmp_path / "bad").write_bytes(raw)
    with pytest.raises(ValueError, match=message):
        read_idx(tmp_path / "bad")


@pytest.mark.parametrize("transpose, shape", [(True, (5, 3)), (False, (3, 5))])
def test_transpose(dataset, transpose, shape):
    images, images_path, labels_path = dataset
    X, out_shape = load_idx_class(images_path, labels_path, 1, max_images=4, transpose=transpose)
    expected = images[1::3].transpose(0, 2, 1) if transpose else images[1::3]
    assert out_shape == shape and X.shape == (15, 4)
    assert np.allclose(matrix_to_images(X, out_shape), expected / 255.0)


def test_max_images_takes_first(dataset):
    images, images_path, labels_path = dataset
    X, shape = load_idx_class(images_path, labels_path, 2, max_images=2, transpose=False)
    assert np.allclose(matrix_to_images(X, shape), images[[2, 5]] / 255.0)


def test_seed(dataset):
    images, images_path, labels_path = dataset

    def load(seed):
        return load_idx_class(images_path, labels_path, 0, max_images=3, transpose=False, seed=seed)[0]

    assert np.array_equal(load(7), load(7))
    assert any(not np.array_equal(load(7), load(s)) for s in range(5))
    # sorteadas sem reposição, só entre as imagens do rótulo 0
    allowed = [tuple(img.reshape(-1) / 255.0) for img in images[0::3]]
    chosen = [tuple(col) for col in load(7).T]
    assert len(set(chosen)) == 3 and set(chosen) <= set(allowed)


def test_fewer_images_than_requested_warns(dataset):
    _, images_path, labels_path = dataset
    with pytest.warns(UserWarning, match="só há 4"):
        X, _ = load_idx_class(images_path, labels_path, 0, max_images=10)
    assert X.shape[1] == 4


def test_unknown_label(dataset):
    with pytest.raises(ValueError, match="rótulo 9"):
        load_idx_class(*dataset[1:], 9)


def test_count_mismatch(tmp_path, dataset):
    labels = write_idx(tmp_path / "short", np.zeros(5, dtype=np.uint8))
    with pytest.raises(ValueError, match="12 imagens, mas 5 rótulos"):
        load_idx_class(dataset[1], labels, 0)


def test_find_idx_files(tmp_path):
    images = tmp_path / "emnist-train-images-idx3-ubyte.gz"
    labels = tmp_path / "emnist-train-labels-idx1-ubyte"
    (tmp_path / "emnist-test-images-idx3-ubyte").touch()  # outro split não atrapalha
    images.touch()
    with pytest.raises(ValueError, match="labels.*nenhum"):
        find_idx_files(tmp_path)
    labels.touch()
    assert find_idx_files(tmp_path) == (images, labels)
    (tmp_path / "train-images-idx3-ubyte").touch()
    with pytest.raises(ValueError, match="images.*encontrado: emnist.*, train"):
        find_idx_files(tmp_path)
