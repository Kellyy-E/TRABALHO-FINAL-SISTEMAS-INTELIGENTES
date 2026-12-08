# Predição da Via de Parto no Piauí (SINASC 2025)

Trabalho final da disciplina de **Sistemas Inteligentes** com foco na comparação entre **Árvore de Decisão (Entropia)** e **K-Nearest Neighbors (KNN)**, combinados a técnicas de seleção de atributos e balanceamento de classes, na classificação retrospectiva da via de parto (**Cesáreo vs. Vaginal**) registrada no **SINASC/DATASUS** no Piauí em 2025.

## Estrutura do Repositório

```text
├── artigo/                   # Template LaTeX (SBC) e texto do artigo
├── data/
│   ├── raw/                  # Dados brutos originais do DATASUS (.dbc)
│   └── processed/            # Dados convertidos (.csv) e resumo exploratório (.txt)
├── docs/
│   ├── roteiro_trabalho_SI.md
│   └── referencias/          # Artigos científicos de referência (.pdf)
├── notebooks/
│   └── 01_eda_sinasc_pi.ipynb
├── results/                  # Tabelas (.csv) e figuras 300 dpi (.png) por etapa e para o artigo
│   ├── artigo/               # Pacote final consolidado pronto para o LaTeX
│   ├── eda/
│   ├── modelagem/
│   └── selecao_atributos/
├── src/                      # Pipeline completo em Python
│   ├── converter_dbc_para_csv.py
│   ├── preprocessing.py      # Limpeza, saneamento e prevenção de data leakage
│   ├── eda.py                # Análise exploratória e figuras descritivas
│   ├── pipeline_dados.py     # Split 80/20 estratificado, ColumnTransformer e 5-fold CV
│   ├── feature_selection.py  # Filtro, Wrapper (SFS) e Método Embutido (Entropia)
│   ├── train_evaluate.py     # GridSearchCV e avaliação no Teste (Dummy, KNN e Árvore)
│   └── experiments.py        # Balanceamento (SMOTE/Undersampling) e Ablação de atributos
├── .gitignore
├── README.md
└── requirements.txt
```

## Configuração do Ambiente

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Como Reproduzir Todo o Pipeline

```bash
# 0. (Opcional) Converter o .dbc bruto original do DATASUS para .csv
python src/converter_dbc_para_csv.py

# 1. Limpeza, saneamento e prevenção de data leakage
python src/preprocessing.py

# 2. Análise exploratória (tabelas e gráficos 300 dpi em results/eda/)
python src/eda.py

# 3. Validação do split estratificado 80/20 e pré-processamento
python src/pipeline_dados.py

# 4. Seleção de atributos: Filtro, Wrapper (SFS) e Embutido (Entropia)
python src/feature_selection.py

# 5. Treinamento, busca de hiperparâmetros e avaliação final no Teste
python src/train_evaluate.py

# 6. Experimentos complementares: Balanceamento e Ablação de grupos de atributos
python src/experiments.py
```

## Base de Dados

- **Fonte:** SINASC / DATASUS - Piauí, 2025 (`DNPI2025.dbc` / `DNPI2025.csv`).
- **Dimensões:** 40.676 registros e 61 colunas.
- **Variável alvo (`PARTO`):**
  - `1`: Parto Vaginal (14.042 registros - 34,52%)
  - `2`: Parto Cesáreo (26.630 registros - 65,47%)
  - *(4 registros sem preenchimento)*

## Como Reproduzir a Conversão dos Dados

```bash
python src/converter_dbc_para_csv.py data/raw/DNPI2025.dbc -o data/processed/DNPI2025.csv
```

Dependências principais para conversão: `pandas`, `datasus-dbc`, `dbfread`.
