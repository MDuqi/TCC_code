"""Morphing ponta a ponta: carrega os dados, roda a CSD, verifica e salva GIF + PNG.

Modos:
    dataset (padrão): origem e alvo são pastas de imagens; cada imagem é uma coluna de X e Y.
        Com --format idx, origem e alvo são rótulos inteiros de um dataset IDX (MNIST/EMNIST).
    single: origem e alvo são dois arquivos de imagem; cada imagem é uma matriz d×d (CSD bilateral).

Exemplos:
    python scripts/run_morph.py 0 7 --data-root "<...>/MNIST"
    python scripts/run_morph.py pasta_origem pasta_alvo --format png --n-images 50
    python scripts/run_morph.py 0 7 --format idx --data-root "<...>/Datasets/MNIST"
    python scripts/run_morph.py origem.png destino.png --mode single --rank 10 --max-size 128
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from csdmorph.bilateral import apply_bilateral, bilateral_frame, bilateral_sequence, prepare_bilateral
from csdmorph.data import find_idx_files, load_idx_class, load_image_folder, load_image_pair, read_idx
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


def identity_error(W: np.ndarray) -> float:
    d = W.shape[0]
    return np.linalg.norm(W - np.eye(d)) / np.sqrt(d)


def print_checks(checks: dict) -> None:
    for name, err in checks.items():
        print(f"  [{'ok' if err < 1e-8 else 'FALHOU'}] {name}  (erro relativo {err:.1e})")


def print_theta(label: str, theta: np.ndarray, k: int) -> None:
    deg = np.degrees(theta)
    print(f"θ {label}(graus): min {deg.min():.2f}, mediana {np.median(deg):.2f}, max {deg.max():.2f}  (k = {k})")


def main(argv=None) -> None:
    # Windows usa cp1252 ao redirecionar a saída: "θ" quebraria e os avisos (stderr) saíam com "n�o".
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="dataset: pasta ou subpasta de --data-root (ex.: 0), ou rótulo com --format idx; single: arquivo")
    p.add_argument("target", help="dataset: pasta ou subpasta de --data-root (ex.: 7), ou rótulo com --format idx; single: arquivo")
    p.add_argument("--mode", choices=["dataset", "single"], default="dataset")
    p.add_argument("--data-root", type=Path, default=Path("data/MNIST"))
    p.add_argument("--format", choices=["jpg", "png", "idx"], default="jpg", help="dataset: tipo dos arquivos")
    p.add_argument("--pattern", default=None, help="jpg/png: padrão de busca (padrão: *.jpg ou *.png, conforme --format)")
    p.add_argument("--split", choices=["train", "t10k", "test"], default="train", help="idx: parte do dataset")
    p.add_argument("--images-file", type=Path, default=None, help="idx: arquivo de imagens (padrão: busca em --data-root)")
    p.add_argument("--labels-file", type=Path, default=None, help="idx: arquivo de rótulos (padrão: busca em --data-root)")
    p.add_argument("--transpose", action=argparse.BooleanOptionalAction, default=True,
                   help="idx: transpõe cada imagem (necessário no EMNIST; no MNIST original use --no-transpose)")
    p.add_argument("--seed", type=int, default=None, help="idx: sorteia as imagens (padrão: as primeiras do arquivo)")
    p.add_argument("--n-images", type=int, default=100, help="dataset: imagens por classe")
    p.add_argument("--n-frames", type=int, default=60)
    p.add_argument("--rank", type=int, default=None, help="single: posto k (padrão: min(d//2, postos))")
    p.add_argument("--max-size", type=int, default=None, help="single: redimensiona para N×N se d > N")
    p.add_argument("--out", type=Path, default=Path("outputs"))
    args = p.parse_args(argv)
    (run_single if args.mode == "single" else run_dataset)(args)


def load_folder_pair(args):
    """jpg/png: devolve (X, Y, (h, w), nome da saída) a partir de duas pastas."""
    pattern = args.pattern or f"*.{args.format}"
    src, tgt = (resolve_folder(a, args.data_root) for a in (args.source, args.target))
    X, shape = load_image_folder(src, args.n_images, pattern)
    Y, shape_y = load_image_folder(tgt, args.n_images, pattern)
    if shape != shape_y:
        raise SystemExit(f"Imagens com tamanhos diferentes: {shape} vs {shape_y}")
    print(f"X: {X.shape} de {src}\nY: {Y.shape} de {tgt}")
    return X, Y, shape, f"{src.name}-{tgt.name}"


def load_idx_pair(args):
    """idx: devolve (X, Y, (h, w), nome da saída) a partir de dois rótulos e salva o PNG de entrada."""
    try:
        src, tgt = int(args.source), int(args.target)
    except ValueError:
        raise SystemExit(f"Com --format idx, origem e alvo são rótulos inteiros; veio '{args.source}' e '{args.target}'")
    if (args.images_file is None) != (args.labels_file is None):
        raise SystemExit("Passe --images-file e --labels-file juntos, ou nenhum dos dois")

    try:
        files = (args.images_file, args.labels_file) if args.images_file else find_idx_files(args.data_root, args.split)
        print(f"Imagens: {files[0]}\nRótulos: {files[1]}")
        labels = read_idx(files[1])
        (X, shape), (Y, _) = (
            load_idx_class(*files, label, args.n_images, args.transpose, args.seed) for label in (src, tgt)
        )
    except (ValueError, OSError) as e:
        raise SystemExit(str(e))
    for label, M in ((src, X), (tgt, Y)):
        print(f"Rótulo {label}: {np.count_nonzero(labels == label)} imagens, {M.shape[1]} selecionadas")
    print(f"Transposição: {'sim' if args.transpose else 'não'}; (h, w) = {shape}")
    if X.shape != Y.shape:
        raise SystemExit(f"As classes precisam do mesmo nº de imagens; use --n-images {min(X.shape[1], Y.shape[1])}")

    name = f"{files[0].stem}_{src}-{tgt}"
    png = args.out / f"morph_{name}_entrada.png"
    save_png(np.hstack([image_grid(M[:, :16], shape) for M in (X, Y)]), png)
    print(f"Salvo: {png}  (primeiras imagens de origem | alvo)")
    return X, Y, shape, name


def run_dataset(args) -> None:
    X, Y, shape, name = (load_idx_pair if args.format == "idx" else load_folder_pair)(args)

    s = prepare_morph(X, Y)
    print_theta("", s.theta, s.k)
    print_checks({
        "reconstrução direta = Y": rel_error(apply_rotation(s), Y),
        "W(0) = I": identity_error(rotation_at(0.0, s.E, s.U, s.D, s.theta, s.k)),
        "quadro(0) = X": rel_error(morph_frame(0.0, s), X),
        "quadro(1) = Y": rel_error(morph_frame(1.0, s), Y),
    })

    gif = args.out / f"morph_{name}.gif"
    save_gif(morph_sequence(s, args.n_frames), shape, gif)
    png = args.out / f"morph_{name}_frames.png"
    save_png(np.hstack([image_grid(morph_frame(t, s), shape) for t in (0, 0.25, 0.5, 0.75, 1)]), png)
    print(f"Salvo: {gif}\nSalvo: {png}  (t = 0; 0,25; 0,5; 0,75; 1)")


def run_single(args) -> None:
    src, tgt = Path(args.source), Path(args.target)
    for f in (src, tgt):
        if not f.is_file():
            raise SystemExit(f"Arquivo de imagem não encontrado: '{f}'")
    X, Y, info = load_image_pair(src, tgt, args.max_size)
    d = info["d"]
    print(f"Origem {info['src_shape']} de {src}\nDestino {info['tgt_shape']} de {tgt}")
    print(f"Recorte central → d = {d}" + (f" (redimensionado para {d}×{d})" if info["resized"] else ""))

    try:
        s = prepare_bilateral(X, Y, args.rank)
    except ValueError as e:
        raise SystemExit(str(e))
    print(f"k = {s.k}; energia capturada: X {s.energy_x:.1%}, Y {s.energy_y:.1%}")
    print_theta("colunas ", s.col.theta, s.k)
    print_theta("linhas  ", s.row.theta, s.k)
    print_checks({
        "quadro(0) = X": rel_error(bilateral_frame(0.0, s), X),
        "quadro(1) = Y": rel_error(bilateral_frame(1.0, s), Y),
        "W_col(0) = I": identity_error(s.col.rotation(0.0)),
        "W_row(0) = I": identity_error(s.row.rotation(0.0)),
        "aplicação direta = Y_k": rel_error(apply_bilateral(s), s.col.B @ s.Cy @ s.row.B.T),
    })

    # Cada imagem d×d vira uma coluna (row-major) para reutilizar image_grid/save_gif com shape (d, d).
    shape = (d, d)
    sequence = bilateral_sequence(s, args.n_frames)  # (n, d, d) → (n, d², 1): uma imagem por quadro
    name = f"single_{src.stem}-{tgt.stem}"
    gif = args.out / f"morph_{name}.gif"
    save_gif(sequence.reshape(len(sequence), -1, 1), shape, gif)
    png = args.out / f"morph_{name}_frames.png"
    frames = np.stack([bilateral_frame(t, s).reshape(-1) for t in (0, 0.25, 0.5, 0.75, 1)], axis=1)
    save_png(image_grid(frames, shape, rows=1), png)
    print(f"Salvo: {gif}\nSalvo: {png}  (t = 0; 0,25; 0,5; 0,75; 1)")


if __name__ == "__main__":
    main()
