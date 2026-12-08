"""
Split estratificado e pipeline de pré-processamento sem vazamento de dados.

Centraliza:
1. Leitura da base limpa (data/processed/dnpi2025_limpo.csv) e codificação binária
   padronizada do alvo:
     - 0 = Parto Vaginal (PARTO == 1, classe minoritária: 34,52%)
     - 1 = Parto Cesáreo (PARTO == 2, classe majoritária: 65,48%)
2. Divisão estratificada 80% Treino / 20% Teste (random_state=42), preservando os
   índices originais dos registros.
3. Construção dinâmica de ColumnTransformer (aceitando qualquer subconjunto de
   colunas para suportar Filtro, Wrapper e Ablação):
     - Numéricas/contagens/binárias: imputação pela mediana (+ StandardScaler opcional).
     - Ordinais: imputação pela moda (+ StandardScaler opcional).
     - Nominais: imputação pela moda + One-Hot Encoding (sem impor ordem artificial).
   Nota: `escalar=True` é utilizado para modelos baseados em distância (KNN), enquanto
   `escalar=False` preserva limiares clínicos/sociais na escala real para Árvore de
   Decisão.
4. Objeto único de Validação Cruzada Estratificada (5-fold CV, random_state=42) para
   comparação pareada justa entre todos os experimentos.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE_PADRAO = 42
TEST_SIZE_PADRAO = 0.20
N_SPLITS_CV_PADRAO = 5

ROTULOS_ALVO = {
    0: "Parto Vaginal",
    1: "Parto Cesáreo",
}

# Classificação semântica e estatística dos 22 atributos pré-parto presentes em dnpi2025_limpo.csv
COLUNAS_NUMERICAS: list[str] = [
    "IDADEMAE",
    "QTDGESTANT",
    "QTDPARTNOR",
    "QTDPARTCES",
    "QTDFILVIVO",
    "QTDFILMORT",
    "SEMAGESTAC",
    "CONSPRENAT",
    "MESPRENAT",
    "PARIDADE",
    "CAPITAL_PI",
]

# Variáveis cujos códigos no SINASC possuem ordenação monotônica real
COLUNAS_ORDINAIS: list[str] = [
    "ESCMAE2010",  # 0 (Sem escol.) -> 5 (Superior completo)
    "ESCMAE",      # 1 (Nenhuma) -> 5 (12 anos ou mais)
    "CONSULTAS",   # 1 (Nenhuma) -> 4 (7 ou mais consultas)
    "GESTACAO",    # 1 (<22 sem.) -> 6 (42 sem. ou mais)
    "KOTELCHUCK",  # 1 (Não fez pré-natal) -> 5 (Mais que adequado)
]

# Variáveis categóricas sem relação de ordem entre os códigos numéricos
COLUNAS_NOMINAIS: list[str] = [
    "ESTCIVMAE",   # 1=Solteira, 2=Casada, 3=Viúva, 4=Sep./Div., 5=União consensual
    "RACACORMAE",  # 1=Branca, 2=Preta, 3=Amarela, 4=Parda, 5=Indígena
    "TPAPRESENT",  # 1=Cefálica, 2=Pélvica/Podálica, 3=Transversa
    "GRAVIDEZ",    # 1=Única, 2=Dupla, 3=Tripla ou mais
    "SEXO",        # 1=Masculino, 2=Feminino
    "ESCMAEAGR1",  # Códigos 0..12 não monotônicos (10..12 = inespecíficos)
]

# Agrupamento temático para o Estudo de Ablação (Clínico vs. Socioeconômico)
GRUPO_CLINICO_OBSTETRICO: list[str] = [
    "QTDGESTANT",
    "QTDPARTNOR",
    "QTDPARTCES",
    "QTDFILVIVO",
    "QTDFILMORT",
    "PARIDADE",
    "GRAVIDEZ",
    "TPAPRESENT",
    "SEMAGESTAC",
    "GESTACAO",
    "SEXO",
]

GRUPO_SOCIOECONOMICO_ACESSO: list[str] = [
    "IDADEMAE",
    "ESTCIVMAE",
    "ESCMAE2010",
    "ESCMAE",
    "ESCMAEAGR1",
    "RACACORMAE",
    "CONSULTAS",
    "CONSPRENAT",
    "MESPRENAT",
    "KOTELCHUCK",
    "CAPITAL_PI",
]


def caminho_base_limpa_padrao() -> Path:
    raiz = Path(__file__).resolve().parent.parent
    return raiz / "data" / "processed" / "dnpi2025_limpo.csv"


def carregar_dados_limpos(caminho_csv: Path | str | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """
    Carrega `dnpi2025_limpo.csv` e separa matriz de atributos `X` e vetor alvo binário `y`.

    Codificação do alvo `y`:
        0 = Parto Vaginal (PARTO == 1)
        1 = Parto Cesáreo (PARTO == 2)
    """
    caminho = Path(caminho_csv) if caminho_csv is not None else caminho_base_limpa_padrao()
    if not caminho.exists():
        raise FileNotFoundError(
            f"Base limpa não encontrada em {caminho}. Execute `python src/preprocessing.py` primeiro."
        )

    df = pd.read_csv(caminho)
    if "PARTO" not in df.columns:
        raise KeyError("Coluna alvo 'PARTO' não encontrada na base limpa.")

    X = df.drop(columns=["PARTO"]).copy()
    y = (df["PARTO"] == 2).astype(int).rename("ALVO_CESAREA")
    return X, y


def dividir_treino_teste(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE_PADRAO,
    random_state: int = RANDOM_STATE_PADRAO,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Realiza split estratificado 80% Treino / 20% Teste preservando índices originais.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    return X_train, X_test, y_train, y_test


def obter_cv_estratificado(
    n_splits: int = N_SPLITS_CV_PADRAO,
    random_state: int = RANDOM_STATE_PADRAO,
) -> StratifiedKFold:
    """
    Retorna o objeto StratifiedKFold padrão (5 folds) para uso consistente no treino.
    """
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def construir_preprocessador(
    colunas_presentes: list[str] | pd.Index | None = None,
    escalar: bool = True,
) -> ColumnTransformer:
    """
    Constrói um ColumnTransformer sem vazamento de dados adaptado às colunas informadas.

    Parâmetros:
        colunas_presentes: lista de colunas de entrada (se None, usa todas as 22 colunas).
        escalar: se True, aplica StandardScaler nas colunas numéricas e ordinais
                 (obrigatório para KNN). Se False, mantém unidades originais para
                 facilitar leitura direta dos limiares em Árvore de Decisão.
    """
    if colunas_presentes is None:
        conjunto = set(COLUNAS_NUMERICAS + COLUNAS_ORDINAIS + COLUNAS_NOMINAIS)
    else:
        conjunto = set(colunas_presentes)

    cols_num = [c for c in COLUNAS_NUMERICAS if c in conjunto]
    cols_ord = [c for c in COLUNAS_ORDINAIS if c in conjunto]
    cols_nom = [c for c in COLUNAS_NOMINAIS if c in conjunto]

    desconhecidas = conjunto - set(cols_num) - set(cols_ord) - set(cols_nom)
    if desconhecidas:
        raise ValueError(f"Colunas não mapeadas no pipeline: {sorted(desconhecidas)}")

    transformadores: list[tuple[str, Pipeline, list[str]]] = []

    if cols_num:
        passos_num: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
        if escalar:
            passos_num.append(("scaler", StandardScaler()))
        transformadores.append(("num", Pipeline(passos_num), cols_num))

    if cols_ord:
        passos_ord: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="most_frequent"))]
        if escalar:
            passos_ord.append(("scaler", StandardScaler()))
        transformadores.append(("ord", Pipeline(passos_ord), cols_ord))

    if cols_nom:
        passos_nom: list[tuple[str, object]] = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    drop="if_binary",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
        transformadores.append(("nom", Pipeline(passos_nom), cols_nom))

    preprocessador = ColumnTransformer(
        transformers=transformadores,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessador.set_output(transform="pandas")
    return preprocessador


def montar_pipeline_classificacao(
    estimador: object,
    colunas_presentes: list[str] | pd.Index | None = None,
    escalar: bool = True,
) -> Pipeline:
    """
    Encapsula o pré-processador e o classificador em um único sklearn.pipeline.Pipeline,
    garantindo ajuste exclusivo dentro de cada fold de treino na validação cruzada.
    """
    preprocessador = construir_preprocessador(colunas_presentes=colunas_presentes, escalar=escalar)
    return Pipeline(
        steps=[
            ("preprocessamento", preprocessador),
            ("classificador", estimador),
        ]
    )


def _executar_validacao_modulo() -> None:
    X, y = carregar_dados_limpos()
    X_train, X_test, y_train, y_test = dividir_treino_teste(X, y)
    cv = obter_cv_estratificado()

    prep_knn = construir_preprocessador(X_train.columns, escalar=True)
    X_train_knn = prep_knn.fit_transform(X_train)
    X_test_knn = prep_knn.transform(X_test)

    prep_arvore = construir_preprocessador(X_train.columns, escalar=False)
    X_train_arv = prep_arvore.fit_transform(X_train)

    assert int(X_train_knn.isna().sum().sum()) == 0, "Há NaNs após transformação do treino!"
    assert int(X_test_knn.isna().sum().sum()) == 0, "Há NaNs após transformação do teste!"
    assert list(X_train_knn.columns) == list(X_test_knn.columns), "Colunas divergentes treino vs teste!"

    print("=" * 68)
    print("VALIDAÇÃO DO PIPELINE DE DADOS")
    print("=" * 68)
    print(f"Total da base limpa          : {len(X)} registros x {X.shape[1]} colunas brutas")
    print(
        f"Conjunto de Treino (80%)     : {len(X_train)} registros | "
        f"Cesárea = {y_train.mean() * 100:.2f}% | Vaginal = {(1 - y_train.mean()) * 100:.2f}%"
    )
    print(
        f"Conjunto de Teste  (20%)     : {len(X_test)} registros  | "
        f"Cesárea = {y_test.mean() * 100:.2f}% | Vaginal = {(1 - y_test.mean()) * 100:.2f}%"
    )
    print(f"Validação Cruzada no Treino  : StratifiedKFold ({cv.get_n_splits()} folds, random_state={RANDOM_STATE_PADRAO})")
    print(f"Colunas após One-Hot Encoding: {X_train_knn.shape[1]} features (zero valores ausentes)")
    print(
        f"Verificação escala KNN       : média IDADEMAE treino = {X_train_knn['IDADEMAE'].mean():.4f}, "
        f"desvio = {X_train_knn['IDADEMAE'].std(ddof=0):.4f}"
    )
    print(
        f"Verificação escala Árvore    : min..max IDADEMAE treino = "
        f"{X_train_arv['IDADEMAE'].min():.0f}..{X_train_arv['IDADEMAE'].max():.0f} anos"
    )
    print("\nFeatures geradas pelo ColumnTransformer:")
    for idx, nome in enumerate(X_train_knn.columns, start=1):
        print(f"  {idx:02d}. {nome}")


if __name__ == "__main__":
    _executar_validacao_modulo()
