import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from test_data_idx import write_idx

SCRIPT = Path(__file__).parents[1] / "scripts" / "run_morph.py"


def test_run_morph_end_to_end(tmp_path):
    """Smoke test: o script roda com duas pastas pequenas e salva GIF e PNG."""
    rng = np.random.default_rng(0)
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        for i in range(3):
            Image.fromarray(rng.integers(0, 256, (8, 8), dtype=np.uint8)).save(tmp_path / name / f"img_{i}.png")

    out = tmp_path / "out"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "a", "b", "--data-root", str(tmp_path), "--pattern", "*.png",
         "--n-images", "3", "--n-frames", "4", "--out", str(out)],
        capture_output=True, text=True, encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr
    assert "FALHOU" not in result.stdout
    assert (out / "morph_a-b.gif").exists()
    assert (out / "morph_a-b_frames.png").exists()


def _load_script():
    spec = importlib.util.spec_from_file_location("run_morph", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_morph_single(tmp_path, capsys):
    """Modo single: duas imagens de tamanhos diferentes (recorte central) salvam GIF e PNG."""
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 256, (14, 12), dtype=np.uint8)).save(tmp_path / "src.png")
    Image.fromarray(rng.integers(0, 256, (12, 16, 3), dtype=np.uint8)).save(tmp_path / "tgt.png")  # RGB

    out = tmp_path / "out"
    _load_script().main([str(tmp_path / "src.png"), str(tmp_path / "tgt.png"), "--mode", "single",
                         "--rank", "4", "--n-frames", "4", "--out", str(out)])
    stdout = capsys.readouterr().out
    assert "FALHOU" not in stdout and "k = 4" in stdout
    assert (out / "morph_single_src-tgt.gif").exists()
    assert (out / "morph_single_src-tgt_frames.png").exists()


@pytest.fixture
def idx_root(tmp_path):
    """Dataset IDX com 4 imagens 6×8 de cada rótulo (0, 1, 2) e só 2 do rótulo 3."""
    labels = np.array([0, 1, 2] * 4 + [3, 3], dtype=np.uint8)
    images = np.random.default_rng(0).integers(0, 256, (len(labels), 6, 8), dtype=np.uint8)
    write_idx(tmp_path / "toy-train-images-idx3-ubyte.gz", images)
    write_idx(tmp_path / "toy-train-labels-idx1-ubyte.gz", labels)
    return tmp_path


@pytest.mark.parametrize("flag, size", [("--transpose", (48, 32)), ("--no-transpose", (64, 24))])
def test_run_morph_idx(idx_root, capsys, flag, size):
    out = idx_root / "out"
    _load_script().main(["0", "2", "--format", "idx", "--data-root", str(idx_root), flag,
                         "--n-images", "3", "--n-frames", "4", "--out", str(out)])
    stdout = capsys.readouterr().out
    assert "FALHOU" not in stdout and "Rótulo 2: 4 imagens, 3 selecionadas" in stdout
    name = "morph_toy-train-images-idx3-ubyte_0-2"
    assert (out / f"{name}.gif").exists() and (out / f"{name}_frames.png").exists()
    with Image.open(out / f"{name}_entrada.png") as img:
        assert img.size == size  # dois grids 2×2 lado a lado, ampliados 2×


def test_run_morph_idx_explicit_files(idx_root):
    files = ["--images-file", str(idx_root / "toy-train-images-idx3-ubyte.gz")]
    labels = ["--labels-file", str(idx_root / "toy-train-labels-idx1-ubyte.gz")]
    common = ["0", "1", "--format", "idx", "--n-images", "3", "--n-frames", "2", "--out", str(idx_root / "out")]
    _load_script().main(common + files + labels)
    assert (idx_root / "out" / "morph_toy-train-images-idx3-ubyte_0-1.gif").exists()
    with pytest.raises(SystemExit, match="juntos"):
        _load_script().main(common + files)


@pytest.mark.parametrize("target, message", [("a", "rótulos inteiros"), ("9", "rótulo 9")])
def test_run_morph_idx_bad_label(idx_root, target, message):
    with pytest.raises(SystemExit, match=message):
        _load_script().main(["0", target, "--format", "idx", "--data-root", str(idx_root), "--n-images", "3"])


def test_run_morph_idx_unequal_classes(idx_root):
    with pytest.warns(UserWarning, match="só há 2"), pytest.raises(SystemExit, match="--n-images 2"):
        _load_script().main(["0", "3", "--format", "idx", "--data-root", str(idx_root), "--n-images", "3"])


def test_run_morph_png(tmp_path, capsys):
    rng = np.random.default_rng(0)
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        for i in range(3):
            Image.fromarray(rng.integers(0, 256, (8, 8), dtype=np.uint8)).save(tmp_path / name / f"img_{i}.png")
    out = tmp_path / "out"
    _load_script().main([str(tmp_path / "a"), str(tmp_path / "b"), "--format", "png",
                         "--n-images", "3", "--n-frames", "4", "--out", str(out)])
    assert "FALHOU" not in capsys.readouterr().out
    assert (out / "morph_a-b.gif").exists() and (out / "morph_a-b_frames.png").exists()
