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
