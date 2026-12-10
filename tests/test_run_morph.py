import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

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
