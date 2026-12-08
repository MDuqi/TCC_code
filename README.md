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
│   ├── data.py           # dados → matriz d×m (uma amostra por coluna); leitura de imagens
│   ├── subspaces.py      # QR fino e complemento ortogonal
│   ├── csd.py            # decomposição seno-cosseno: U, V, D, θ
│   ├── rotation.py       # rotação completa W e parcial W(t)
│   ├── morphing.py       # aplicação direta e quadros do morphing
│   └── render.py         # grids, PNG e GIF
├── tests/                # testes (pytest)
├── scripts/run_morph.py  # morphing ponta a ponta (CLI)
├── notebooks/            # exploração
├── data/                 # datasets (não versionado)
└── outputs/              # GIFs e figuras gerados (não versionado)
```

A especificação completa está em `docs/CONTEXTO_PROJETO.md`.

## Instalação

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -e ".[dev]"
```

## Testes

```bash
pytest
```

## Uso

```bash
python scripts/run_morph.py 0 7 --data-root "<caminho>/MNIST/trainingSet/trainingSet"
```

Imprime os ângulos θ e as verificações, e salva `outputs/morph_0-7.gif` e `outputs/morph_0-7_frames.png`.

## Roteiro

- [x] `data.py` — dados em matriz d×m, leitura de imagens
- [x] `subspaces.py` — QR fino e complemento ortogonal determinístico
- [x] `csd.py` — decomposição seno-cosseno
- [x] `rotation.py` — rotação completa W e parcial W(t)
- [x] `morphing.py` — aplicação direta e morphing gradual
- [x] `render.py` — grids, PNG e GIF
- [x] `scripts/run_morph.py` — ponta a ponta
- [ ] Futuro: centralização e PCA (k < m), correspondência ótima (húngaro), relógios por plano (`schedules.py`), métricas (`metrics.py`)

## Referências

- VAN LOAN, C.; SPEISER, J. Computation of the C-S decomposition, with application to signal processing. *Proc. SPIE* 0696, 1986. doi:10.1117/12.936877.
- EDELMAN, A.; ARIAS, T. A.; SMITH, S. T. The geometry of algorithms with orthogonality constraints. *SIAM J. Matrix Anal. Appl.*, v. 20, n. 2, p. 303–353, 1998. doi:10.1137/S0895479895290954.
