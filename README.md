# csdmorph

Morphing completo e suave entre dois conjuntos de dados usando a **decomposição seno-cosseno (CSD)** e a **geodésica na variedade de Grassmann**.

A CSD decompõe a rotação entre os subespaços dos dois conjuntos em k rotações independentes, uma por par de vetores principais (aᵢ, bᵢ), em planos mutuamente ortogonais. Cada plano recebe um "relógio" tᵢ(t), e a escolha desses relógios define o tipo de morphing:

aᵢ(t) = aᵢ cos(tᵢ θᵢ) + aᵢ^⊥ sen(tᵢ θᵢ)

Parte do TCC de Matheus Duque Crespo da Costa e Matheus Silva Hack (DCC/UFRJ).

## Estrutura

```
TCC_code/
├── pyproject.toml        # dependências e configuração do pacote
├── src/csdmorph/         # código do pacote
│   ├── data.py           # dados → matriz d×m (uma amostra por coluna); leitura de JPG/PNG e IDX
│   ├── subspaces.py      # QR fino e complemento ortogonal
│   ├── csd.py            # decomposição seno-cosseno: U, V, D, θ
│   ├── rotation.py       # rotação completa W e parcial W(t)
│   ├── morphing.py       # aplicação direta e quadros do morphing
│   ├── bilateral.py      # modo imagem única: CSD de colunas e de linhas
│   └── render.py         # grids, PNG e GIF
├── tests/                # testes (pytest)
├── scripts/run_morph.py  # morphing ponta a ponta (CLI)
├── notebooks/            # exploração
├── data/                 # datasets (não versionado)
└── outputs/              # GIFs e figuras gerados (não versionado)
```

A especificação completa está em `docs/CONTEXTO_PROJETO.md`.

## Como rodar

**1. Instalar** (uma vez, na raiz do projeto):

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -e ".[dev]"
```

**2. Dados**, em um destes formatos:

- **pastas de JPG ou PNG:** uma pasta por conjunto, com imagens do mesmo tamanho. Para o MNIST em JPG, a raiz é a pasta que contém as subpastas `0/`, `1/`, …, `9/`;
- **IDX** (MNIST/EMNIST, `.gz` ou descompactado): um arquivo de imagens e um de rótulos.

**3. Rodar o morphing** (ex.: dígito 0 → dígito 7):

```bash
python scripts/run_morph.py 0 7 --data-root "<caminho>/MNIST/trainingSet/trainingSet"
```

Origem e alvo podem ser subpastas de `--data-root` (como `0` e `7`) ou caminhos completos de pastas. Para PNG, use `--format png`:

```bash
python scripts/run_morph.py pasta_a pasta_b --format png --n-images 50
```

Com `--format idx`, origem e alvo são **rótulos inteiros**:

```bash
# acha os arquivos *train-images-idx3-ubyte* e *train-labels-idx1-ubyte* dentro de --data-root
python scripts/run_morph.py 0 7 --format idx --data-root "<caminho>/Datasets/MNIST"

# ou indique os dois arquivos
python scripts/run_morph.py 1 2 --format idx --images-file data/X/train-images-idx3-ubyte.gz --labels-file data/X/train-labels-idx1-ubyte.gz --no-transpose
```

**Transposição:** os arquivos do EMNIST (`emnist-*`) guardam as imagens transpostas, então o padrão é transpor cada uma na leitura. O MNIST original (`train-images-idx3-ubyte.gz`) já vem em pé: use `--no-transpose`. Na dúvida, confira o PNG `_entrada`.

| Opção | Padrão | O que faz |
|---|---|---|
| `--data-root` | `data/MNIST/` | pasta onde procurar origem e alvo |
| `--format` | `jpg` | tipo dos dados: `jpg`, `png` ou `idx` |
| `--n-images` | `100` | imagens por conjunto (precisa ser ≤ nº de pixels) |
| `--n-frames` | `60` | quadros do GIF |
| `--pattern` | `*.jpg` ou `*.png`, conforme `--format` | padrão de busca nas pastas |
| `--split` | `train` | só `idx`: `train`, `test` (EMNIST) ou `t10k` (MNIST original) |
| `--images-file`, `--labels-file` | busca em `--data-root` | só `idx`: os dois arquivos, sempre juntos |
| `--transpose` / `--no-transpose` | transpõe | só `idx`: orientação das imagens |
| `--seed` | primeiras do arquivo | só `idx`: sorteia as imagens com essa semente |
| `--out` | `outputs` | pasta de saída |

**4. Saída:** o script imprime os ângulos θ e quatro verificações (todas devem dar `[ok]`) e salva:

- `outputs/morph_0-7.gif`: a animação;
- `outputs/morph_0-7_frames.png`: os quadros em t = 0; 0,25; 0,5; 0,75; 1, lado a lado.

Com `--format idx`, o nome inclui o arquivo de imagens (ex.: `morph_emnist-mnist-train-images-idx3-ubyte_0-7.gif`), e sai também um `..._entrada.png` com as 16 primeiras imagens de origem e de alvo, para conferir a orientação.

**5. Modo imagem única** (uma imagem → outra; cada imagem é uma matriz d×d):

```bash
python scripts/run_morph.py origem.png destino.png --mode single --rank 10 --max-size 128
```

Aqui origem e destino são **caminhos de arquivo** (ex.: `data/MNIST/0.jpg`); `--data-root` e `--pattern` não são usados. As duas imagens recebem um recorte central quadrado do tamanho da menor dimensão. `--max-size` reduz esse tamanho (o custo cresce com d³), e `--rank` escolhe o posto k ≤ d/2 (padrão automático). A saída vai para `outputs/morph_single_origem-destino.gif` (só a transição) e `outputs/morph_single_origem-destino_frames.png`. Detalhes na Seção 9 de `docs/CONTEXTO_PROJETO.md`.

**Testes:**

```bash
pytest
```

### Usar no Python

```python
from csdmorph.data import load_image_folder
from csdmorph.morphing import prepare_morph, morph_frame, morph_sequence
from csdmorph.render import save_gif

X, shape = load_image_folder("<pasta_origem>")   # d×m, uma imagem por coluna
Y, _ = load_image_folder("<pasta_alvo>")
setup = prepare_morph(X, Y)                      # QR → complemento → CSD (feito uma vez)
meio = morph_frame(0.5, setup)                   # quadro em t = 0,5 (d×m)
save_gif(morph_sequence(setup, 60), shape, "outputs/meu_morph.gif")
```

## Roteiro

- [x] `data.py` — dados em matriz d×m, leitura de JPG/PNG e IDX
- [x] `subspaces.py` — QR fino e complemento ortogonal determinístico
- [x] `csd.py` — decomposição seno-cosseno
- [x] `rotation.py` — rotação completa W e parcial W(t)
- [x] `morphing.py` — aplicação direta e morphing gradual
- [x] `render.py` — grids, PNG e GIF
- [x] `scripts/run_morph.py` — ponta a ponta
- [x] `bilateral.py` + `--mode single` — modo imagem única
- [ ] Futuro: centralização e PCA (k < m), correspondência ótima (húngaro), relógios por plano (`schedules.py`), métricas (`metrics.py`)

## Referências

- VAN LOAN, C.; SPEISER, J. Computation of the C-S decomposition, with application to signal processing. *Proc. SPIE* 0696, 1986. doi:10.1117/12.936877.
- EDELMAN, A.; ARIAS, T. A.; SMITH, S. T. The geometry of algorithms with orthogonality constraints. *SIAM J. Matrix Anal. Appl.*, v. 20, n. 2, p. 303–353, 1998. doi:10.1137/S0895479895290954.
