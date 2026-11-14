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
│   ├── data.py           # carregar dados (MNIST), montar X e Y
│   ├── subspaces.py      # bases ortonormais (QR / PCA), projeções
│   ├── csd.py            # ângulos e vetores principais (A, B, A⊥, θ)
│   ├── geodesic.py       # ponto da geodésica A(t), distância de Grassmann
│   ├── model.py          # decomposição μ + C·Aᵀ + R, correspondência
│   ├── schedules.py      # relógios tᵢ(t)
│   ├── metrics.py        # métricas de comparação
│   └── render.py         # GIFs e figuras
├── tests/                # testes (pytest)
├── scripts/              # scripts de experimento
├── notebooks/            # exploração
├── data/                 # datasets (não versionado)
└── outputs/              # GIFs e figuras gerados (não versionado)
```

Os módulos acima são o plano; serão implementados gradualmente.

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

## Roteiro

- [ ] `data.py` — carregar MNIST e desenhar grids
- [ ] `subspaces.py` — bases e projeções
- [ ] `csd.py` — ângulos e vetores principais
- [ ] `geodesic.py` — geodésica de Grassmann
- [ ] `model.py` — modelo completo dos dois conjuntos
- [ ] `schedules.py` — esquemas de relógio (geodésica, mesma velocidade, sequenciais, janelas)
- [ ] `metrics.py` — comprimento, suavidade, variância, distância à geodésica
- [ ] `render.py` — GIFs e figuras

## Referências

- VAN LOAN, C.; SPEISER, J. Computation of the C-S decomposition, with application to signal processing. *Proc. SPIE* 0696, 1986. doi:10.1117/12.936877.
- EDELMAN, A.; ARIAS, T. A.; SMITH, S. T. The geometry of algorithms with orthogonality constraints. *SIAM J. Matrix Anal. Appl.*, v. 20, n. 2, p. 303–353, 1998. doi:10.1137/S0895479895290954.
