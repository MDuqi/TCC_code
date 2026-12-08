"""Morphing ponta a ponta: carrega dois conjuntos de imagens, roda a CSD, verifica e salva GIF + PNG.

Exemplos:
    python scripts/run_morph.py 0 7 --data-root "<...>/MNIST/trainingSet/trainingSet"
    python scripts/run_morph.py pasta_origem pasta_alvo --n-images 50
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from csdmorph.data import load_image_folder
from csdmorph.morphing import apply_rotation, morph_frame, morph_sequence, prepare_morph
from csdmorph.render import image_grid, save_gif, save_png
from csdmorph.rotation import rotation_at


def resolve_folder(arg: str, data_root: Path) -> Path:
    """Aceita uma pasta existente ou um nome de subpasta de data_root (ex.: um dígito)."""
    folder = Path(arg)
    if folder.is_dir():
        return folder
    folder = data_root / arg
    if folder.is_dir():
        return folder
    raise SystemExit(f"Pasta não encontrada: '{arg}' (nem como caminho, nem dentro de {data_root})")


def rel_error(A: np.ndarray, B: np.ndarray) -> float:
    return np.linalg.norm(A - B) / np.linalg.norm(B)


def main(argv=None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows usa cp1252 ao redirecionar a saída, e "θ" quebraria
    p =argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="pasta de origem ou subpasta de --data-root (ex.: 0)")
    p.add_argument("target", help="pasta alvo ou subpasta de --data-root (ex.: 7)")
    p.add_argument("--data-root", type=Path, default=Path("data/MNIST/trainingSet"))
    p.add_argument("--pattern", default="*.jpg")
    p.add_argument("--n-images", type=int, default=100)
    p.add_argument("--n-frames", type=int, default=60)
    p.add_argument("--out", type=Path, default=Path("outputs"))
    args = p.parse_args(argv)

    src, tgt = (resolve_folder(a, args.data_root) for a in (args.source, args.target))
    X, shape = load_image_folder(src, args.n_images, args.pattern)
    Y, shape_y = load_image_folder(tgt, args.n_images, args.pattern)
    if shape != shape_y:
        raise SystemExit(f"Imagens com tamanhos diferentes: {shape} vs {shape_y}")
    print(f"X: {X.shape} de {src}\nY: {Y.shape} de {tgt}")

    s = prepare_morph(X, Y)
    deg = np.degrees(s.theta)
    print(f"θ (graus): min {deg.min():.2f}, mediana {np.median(deg):.2f}, max {deg.max():.2f}  (k = {s.k})")

    d = X.shape[0]
    W0 = rotation_at(0.0, s.E, s.U, s.D, s.theta, s.k)
    checks = {
        "reconstrução direta = Y": rel_error(apply_rotation(s), Y),
        "W(0) = I": np.linalg.norm(W0 - np.eye(d)) / np.sqrt(d),
        "quadro(0) = X": rel_error(morph_frame(0.0, s), X),
        "quadro(1) = Y": rel_error(morph_frame(1.0, s), Y),
    }
    for name, err in checks.items():
        print(f"  [{'ok' if err < 1e-8 else 'FALHOU'}] {name}  (erro relativo {err:.1e})")

    name = f"{src.name}-{tgt.name}"
    gif = args.out / f"morph_{name}.gif"
    save_gif(morph_sequence(s, args.n_frames), shape, gif)
    png = args.out / f"morph_{name}_frames.png"
    save_png(np.hstack([image_grid(morph_frame(t, s), shape) for t in (0, 0.25, 0.5, 0.75, 1)]), png)
    print(f"Salvo: {gif}\nSalvo: {png}  (t = 0; 0,25; 0,5; 0,75; 1)")


if __name__ == "__main__":
    main()
