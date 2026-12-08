"""
Seleção de Atributos: Método Filtro, Wrapper (SFS) e Método Embutido.

Todo o processo de seleção é executado EXCLUSIVAMENTE sobre o conjunto de Treino
(80% = 32.537 registros), mantendo o conjunto de Teste (20% = 8.135 registros)
completamente intocado para a avaliação final.

Etapas implementadas:
1. Método Filtro (Correlação de Spearman + Informação Mútua + duplicatas estruturais DNV):
   - Remove variáveis estruturalmente duplicadas do SINASC e pares com alta
     colinearidade (|r_Spearman| >= 0.75), preservando o atributo de maior
     Informação Mútua / interpretabilidade ordinal (reduz de 22 para 16 atributos).
2. Método Wrapper (Sequential Forward Selection - SFS, 5-fold CV no treino):
   - Avalia passo a passo k = 1..16 atributos completos (mantendo dummies de
     uma mesma variável nominal agrupadas) maximizando F1-Macro nos 5 folds.
   - Seleciona o menor subconjunto parcimonioso k* dentro de 0,0005 (0,05 p.p.)
     do F1-Macro máximo da curva.
3. Método Embutido (Embedded - Árvore de Decisão por Gini e Entropia):
   - Extrai a importância média dos atributos nos 5 folds de treino (somando as
     importâncias das colunas One-Hot de volta ao atributo nominal original para
     comparação direta 1-para-1 com Filtro e Wrapper).
4. Benchmark Comparativo (Antes vs. Pós-Filtro vs. Pós-Wrapper):
   - Mede F1-Macro, Acurácia, ROC-AUC e tempo de execução (treino + predição CV)
     no KNN e na Árvore de Decisão.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from pipeline_dados import (
    GRUPO_CLINICO_OBSTETRICO,
    RANDOM_STATE_PADRAO,
    carregar_dados_limpos,
    construir_preprocessador,
    dividir_treino_teste,
    obter_cv_estratificado,
)

warnings.filterwarnings("ignore", message="Found unknown categories in columns")

LIMIAR_CORRELACAO_FILTRO = 0.75
TOLERANCIA_PARCIMONIA_SFS = 0.0005


def calcular_filtro_treino(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple[list[str], pd.DataFrame, pd.DataFrame, list[dict[str, object]]]:
    """
    Executa o Método Filtro exclusivamente em X_train:
      1. Calcula matriz de correlação de Spearman e Informação Mútua (MI) com y_train.
      2. Remove duplicatas estruturais da DNV/SINASC e pares com |r| >= 0.75.
    """
    # Imputação simples apenas no treino para cálculo de Spearman e MI ao nível de variável
    X_imp = X_train.copy()
    for col in X_imp.columns:
        if X_imp[col].isna().any():
            moda_ou_med = X_imp[col].median()
            X_imp[col] = X_imp[col].fillna(moda_ou_med)

    matriz_corr = X_imp.corr(method="spearman")

    # Para MI ao nível de variável bruta, discretizamos/convertemos inteiros
    X_mi = X_imp.round().astype(int)
    mi_vals = mutual_info_classif(
        X_mi,
        y_train,
        discrete_features=True,
        random_state=RANDOM_STATE_PADRAO,
    )
    mapa_mi = dict(zip(X_train.columns, mi_vals))

    # Regras explícitas de remoção de duplicatas estruturais da ficha DNV/SINASC
    # + desempate por Informação Mútua em blocos com |r| >= 0.75
    remocoes: list[dict[str, object]] = []
    remover_set: set[str] = set()

    duplicatas_estruturais = [
        (
            "ESCMAE",
            "ESCMAE2010",
            "Duplicata estrutural de escolaridade (padrão antigo em faixas de anos) colinear com ESCMAE2010",
        ),
        (
            "ESCMAEAGR1",
            "ESCMAE2010",
            "Duplicata estrutural de escolaridade (12 códigos não-monotônicos) colinear com ESCMAE2010",
        ),
        (
            "GESTACAO",
            "SEMAGESTAC",
            "Versão agrupada em faixas de SEMAGESTAC com menor Informação Mútua",
        ),
        (
            "CONSULTAS",
            "CONSPRENAT",
            "Versão agrupada em faixas de CONSPRENAT com menor Informação Mútua",
        ),
    ]

    for col_rem, col_mantida, motivo in duplicatas_estruturais:
        r_val = float(matriz_corr.loc[col_rem, col_mantida])
        remover_set.add(col_rem)
        remocoes.append(
            {
                "removida": col_rem,
                "mantida": col_mantida,
                "spearman_r": round(r_val, 4),
                "mi_removida": round(float(mapa_mi[col_rem]), 5),
                "mi_mantida": round(float(mapa_mi[col_mantida]), 5),
                "motivo": motivo,
            }
        )

    # Filtro automático para demais pares com |r_Spearman| >= LIMIAR_CORRELACAO_FILTRO
    restantes = [c for c in X_train.columns if c not in remover_set]
    ordenadas_por_mi = sorted(restantes, key=lambda c: mapa_mi[c], reverse=True)
    mantidas: list[str] = []
    for col in ordenadas_por_mi:
        conflito = None
        for ja_mantida in mantidas:
            r_abs = abs(float(matriz_corr.loc[col, ja_mantida]))
            if r_abs >= LIMIAR_CORRELACAO_FILTRO:
                conflito = (ja_mantida, r_abs)
                break
        if conflito is not None:
            ja_mantida, r_abs = conflito
            remover_set.add(col)
            remocoes.append(
                {
                    "removida": col,
                    "mantida": ja_mantida,
                    "spearman_r": round(float(matriz_corr.loc[col, ja_mantida]), 4),
                    "mi_removida": round(float(mapa_mi[col]), 5),
                    "mi_mantida": round(float(mapa_mi[ja_mantida]), 5),
                    "motivo": f"Alta colinearidade (|r| >= {LIMIAR_CORRELACAO_FILTRO}) e menor MI",
                }
            )
        else:
            mantidas.append(col)

    # Preservar ordem original das colunas
    colunas_pos_filtro = [c for c in X_train.columns if c not in remover_set]

    df_mi = pd.DataFrame(
        [
            {
                "atributo": c,
                "grupo": "Clínico/Obstétrico" if c in GRUPO_CLINICO_OBSTETRICO else "Socioeconômico/Acesso",
                "mutual_info": round(float(mapa_mi[c]), 6),
                "mantido_pos_filtro": c not in remover_set,
            }
            for c in X_train.columns
        ]
    ).sort_values("mutual_info", ascending=False)

    return colunas_pos_filtro, matriz_corr, df_mi, remocoes


def _preparar_folds_transformados(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    colunas_candidatas: list[str],
    escalar: bool,
) -> tuple[list[tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]], dict[str, list[str]]]:
    """
    Ajusta o ColumnTransformer separadamente dentro de cada um dos 5 folds de treino
    (zero vazamento) e mapeia cada atributo original para suas colunas transformadas.
    Como SimpleImputer, StandardScaler e OneHotEncoder operam coluna a coluna de forma
    independente, fatiar as colunas transformadas por atributo produz exatamente a
    mesma matriz de um Pipeline ajustado do zero a cada subconjunto, acelerando o SFS.
    """
    cv = obter_cv_estratificado()
    X_sub = X_train[colunas_candidatas]
    folds_dados: list[tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]] = []
    colunas_referencia: list[str] | None = None

    for idx_tr, idx_val in cv.split(X_sub, y_train):
        prep = construir_preprocessador(colunas_candidatas, escalar=escalar)
        X_f_tr = prep.fit_transform(X_sub.iloc[idx_tr])
        X_f_val = prep.transform(X_sub.iloc[idx_val])

        if colunas_referencia is None:
            colunas_referencia = list(X_f_tr.columns)
        else:
            # Alinhar caso alguma categoria raríssima (ex.: trigêmeos) falte em um fold
            X_f_tr = X_f_tr.reindex(columns=colunas_referencia, fill_value=0.0)
            X_f_val = X_f_val.reindex(columns=colunas_referencia, fill_value=0.0)

        y_f_tr = y_train.iloc[idx_tr].to_numpy()
        y_f_val = y_train.iloc[idx_val].to_numpy()
        folds_dados.append((X_f_tr, X_f_val, y_f_tr, y_f_val))

    assert colunas_referencia is not None
    mapa_colunas: dict[str, list[str]] = {}
    for atr in colunas_candidatas:
        cols_atr = [c for c in colunas_referencia if c == atr or c.startswith(f"{atr}_")]
        if not cols_atr:
            raise KeyError(f"Nenhuma coluna transformada encontrada para '{atr}'.")
        mapa_colunas[atr] = cols_atr

    return folds_dados, mapa_colunas


def _avaliar_subconjunto_nos_folds(
    folds_dados: list[tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]],
    mapa_colunas: dict[str, list[str]],
    subconjunto: list[str],
    construtor_modelo,
) -> tuple[float, float]:
    cols_ativas = [col for atr in subconjunto for col in mapa_colunas[atr]]
    scores_f1: list[float] = []
    for X_f_tr, X_f_val, y_f_tr, y_f_val in folds_dados:
        modelo = construtor_modelo()
        modelo.fit(X_f_tr[cols_ativas], y_f_tr)
        preds = modelo.predict(X_f_val[cols_ativas])
        scores_f1.append(float(f1_score(y_f_val, preds, average="macro")))
    return float(np.mean(scores_f1)), float(np.std(scores_f1, ddof=1))


def executar_wrapper_sfs(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    colunas_pos_filtro: list[str],
) -> tuple[list[str], pd.DataFrame]:
    """
    Executa Sequential Forward Selection (SFS) ao nível de atributo completo
    com 5-fold CV em X_train maximizando F1-Macro.
    """
    folds_arvore, mapa_cols = _preparar_folds_transformados(
        X_train, y_train, colunas_pos_filtro, escalar=False
    )

    def criar_arvore_sfs() -> DecisionTreeClassifier:
        return DecisionTreeClassifier(
            max_depth=7,
            min_samples_leaf=50,
            criterion="entropy",
            random_state=RANDOM_STATE_PADRAO,
        )

    selecionadas: list[str] = []
    restantes = list(colunas_pos_filtro)
    historico: list[dict[str, object]] = []

    for passo in range(1, len(colunas_pos_filtro) + 1):
        melhor_atr = None
        melhor_media = -1.0
        melhor_dp = 0.0

        for cand in restantes:
            tentativa = selecionadas + [cand]
            media_f1, dp_f1 = _avaliar_subconjunto_nos_folds(
                folds_arvore, mapa_cols, tentativa, criar_arvore_sfs
            )
            if media_f1 > melhor_media:
                melhor_media = media_f1
                melhor_dp = dp_f1
                melhor_atr = cand

        assert melhor_atr is not None
        selecionadas.append(melhor_atr)
        restantes.remove(melhor_atr)
        historico.append(
            {
                "passo_k": passo,
                "atributo_adicionado": melhor_atr,
                "f1_macro_cv_media": round(melhor_media, 5),
                "f1_macro_cv_dp": round(melhor_dp, 5),
                "subconjunto_acumulado": list(selecionadas),
            }
        )

    df_hist = pd.DataFrame(historico)
    f1_max = float(df_hist["f1_macro_cv_media"].max())
    elegiveis = df_hist[df_hist["f1_macro_cv_media"] >= (f1_max - TOLERANCIA_PARCIMONIA_SFS)]
    passo_otimo = int(elegiveis.iloc[0]["passo_k"])
    df_hist["selecionado_otimo"] = df_hist["passo_k"] <= passo_otimo

    subconjunto_otimo = list(df_hist.loc[df_hist["passo_k"] == passo_otimo, "subconjunto_acumulado"].iloc[0])
    return subconjunto_otimo, df_hist


def calcular_importancia_embutida(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    colunas_pos_filtro: list[str],
) -> pd.DataFrame:
    """
    Extrai o ranking de importância Embutido (Embedded) da Árvore de Decisão
    (média nos 5 folds de treino para Gini e Entropia), agregando dummies ao atributo pai.
    """
    folds_arvore, mapa_cols = _preparar_folds_transformados(
        X_train, y_train, colunas_pos_filtro, escalar=False
    )
    todas_cols = [col for atr in colunas_pos_filtro for col in mapa_cols[atr]]

    imp_por_criterio: dict[str, dict[str, list[float]]] = {
        "gini": {atr: [] for atr in colunas_pos_filtro},
        "entropy": {atr: [] for atr in colunas_pos_filtro},
    }

    for criterio in ["gini", "entropy"]:
        for X_f_tr, _, y_f_tr, _ in folds_arvore:
            arvore = DecisionTreeClassifier(
                max_depth=7,
                min_samples_leaf=50,
                criterion=criterio,
                random_state=RANDOM_STATE_PADRAO,
            )
            arvore.fit(X_f_tr[todas_cols], y_f_tr)
            serie_imp = pd.Series(arvore.feature_importances_, index=todas_cols)
            for atr in colunas_pos_filtro:
                imp_por_criterio[criterio][atr].append(float(serie_imp[mapa_cols[atr]].sum()))

    linhas = []
    for atr in colunas_pos_filtro:
        linhas.append(
            {
                "atributo": atr,
                "grupo": "Clínico/Obstétrico" if atr in GRUPO_CLINICO_OBSTETRICO else "Socioeconômico/Acesso",
                "importancia_entropia_media": round(float(np.mean(imp_por_criterio["entropy"][atr])), 5),
                "importancia_entropia_dp": round(float(np.std(imp_por_criterio["entropy"][atr], ddof=1)), 5),
                "importancia_gini_media": round(float(np.mean(imp_por_criterio["gini"][atr])), 5),
            }
        )

    return pd.DataFrame(linhas).sort_values("importancia_entropia_media", ascending=False).reset_index(drop=True)


def comparar_desempenho_e_tempo_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    conjuntos_atributos: list[tuple[str, list[str]]],
) -> pd.DataFrame:
    """
    Compara KNN e Árvore de Decisão em 5-fold CV no treino antes e depois da seleção,
    registrando F1-Macro, Acurácia, ROC-AUC, nº de colunas pós-OneHot e tempo total.
    """
    cv = obter_cv_estratificado()
    modelos_cfg = [
        (
            "KNN (k=21, padronizado)",
            True,
            lambda: KNeighborsClassifier(n_neighbors=21, weights="uniform", metric="euclidean", n_jobs=-1),
        ),
        (
            "Árvore de Decisão (Entropia, max_depth=7)",
            False,
            lambda: DecisionTreeClassifier(
                max_depth=7, min_samples_leaf=50, criterion="entropy", random_state=RANDOM_STATE_PADRAO
            ),
        ),
    ]

    resultados: list[dict[str, object]] = []

    for nome_modelo, escalar, construtor in modelos_cfg:
        for nome_etapa, cols in conjuntos_atributos:
            X_sub = X_train[cols]
            f1_lista: list[float] = []
            acc_lista: list[float] = []
            auc_lista: list[float] = []
            n_features_onehot = 0

            t_inicio = time.perf_counter()
            for idx_tr, idx_val in cv.split(X_sub, y_train):
                prep = construir_preprocessador(cols, escalar=escalar)
                X_f_tr = prep.fit_transform(X_sub.iloc[idx_tr])
                X_f_val = prep.transform(X_sub.iloc[idx_val])
                n_features_onehot = X_f_tr.shape[1]

                y_f_tr = y_train.iloc[idx_tr].to_numpy()
                y_f_val = y_train.iloc[idx_val].to_numpy()

                clf = construtor()
                clf.fit(X_f_tr, y_f_tr)
                y_pred = clf.predict(X_f_val)
                y_prob = clf.predict_proba(X_f_val)[:, 1]

                f1_lista.append(float(f1_score(y_f_val, y_pred, average="macro")))
                acc_lista.append(float(accuracy_score(y_f_val, y_pred)))
                auc_lista.append(float(roc_auc_score(y_f_val, y_prob)))

            tempo_total = time.perf_counter() - t_inicio
            resultados.append(
                {
                    "modelo": nome_modelo,
                    "etapa_selecao": nome_etapa,
                    "qtd_atributos": len(cols),
                    "qtd_colunas_onehot": n_features_onehot,
                    "f1_macro_cv": round(float(np.mean(f1_lista)), 4),
                    "f1_macro_dp": round(float(np.std(f1_lista, ddof=1)), 4),
                    "acuracia_cv": round(float(np.mean(acc_lista)), 4),
                    "roc_auc_cv": round(float(np.mean(auc_lista)), 4),
                    "tempo_5folds_seg": round(tempo_total, 2),
                }
            )

    return pd.DataFrame(resultados)


def gerar_figuras_selecao(
    matriz_corr: pd.DataFrame,
    df_hist_sfs: pd.DataFrame,
    df_embutido: pd.DataFrame,
    subconjunto_sfs: list[str],
    df_bench: pd.DataFrame,
    pasta_saida: Path,
) -> list[Path]:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "savefig.dpi": 300,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
        }
    )
    arquivos: list[Path] = []

    # Figura 1: Matriz de Correlação de Spearman (Método Filtro)
    fig, ax = plt.subplots(figsize=(11.5, 9.2))
    mascara = np.triu(np.ones_like(matriz_corr, dtype=bool), k=1)
    sns.heatmap(
        matriz_corr,
        mask=mascara,
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7.2},
        linewidths=0.4,
        cbar_kws={"shrink": 0.8, "label": "Correlação de Spearman (r)"},
        ax=ax,
    )
    ax.set_title("Método Filtro: Matriz de Correlação de Spearman entre os 22 Atributos Pré-Parto (Treino)")
    fig.tight_layout()
    p1 = pasta_saida / "01_matriz_correlacao_filtro.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    arquivos.append(p1)

    # Figura 2: Curva Wrapper SFS (a) + Ranking Embutido da Árvore (b)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5), gridspec_kw={"width_ratios": [1.05, 1.15]})

    ks = df_hist_sfs["passo_k"].to_numpy()
    medias = df_hist_sfs["f1_macro_cv_media"].to_numpy()
    dps = df_hist_sfs["f1_macro_cv_dp"].to_numpy()
    k_otimo = len(subconjunto_sfs)
    f1_otimo = float(df_hist_sfs.loc[df_hist_sfs["passo_k"] == k_otimo, "f1_macro_cv_media"].iloc[0])

    ax1.plot(ks, medias, marker="o", color="#2b6cb0", linewidth=2, label="F1-Macro médio (5-fold CV)")
    ax1.fill_between(ks, medias - dps, medias + dps, color="#2b6cb0", alpha=0.15, label="±1 desvio-padrão")
    ax1.axvline(k_otimo, color="#c53030", linestyle="--", linewidth=1.4, label=f"Subconjunto ótimo (k* = {k_otimo})")
    ax1.scatter([k_otimo], [f1_otimo], color="#c53030", s=85, zorder=5)
    ax1.set_xticks(ks)
    ax1.set_xlabel("Nº de Atributos Selecionados (k)")
    ax1.set_ylabel("F1-Macro (Validação Cruzada 5-fold)")
    ax1.set_title("(a) Método Wrapper: Curva Sequential Forward Selection")
    ax1.legend(loc="lower right", fontsize=8.8)

    df_emb_plot = df_embutido.iloc[::-1].copy()
    cores_emb = ["#c53030" if atr in subconjunto_sfs else "#a0aec0" for atr in df_emb_plot["atributo"]]
    barras = ax2.barh(
        df_emb_plot["atributo"],
        df_emb_plot["importancia_entropia_media"] * 100,
        color=cores_emb,
        edgecolor="#1f2937",
        linewidth=0.6,
    )
    ax2.set_xlabel("Importância por Ganho de Informação / Entropia (%)")
    ax2.set_title("(b) Método Embutido (Árvore - Entropia) vs. Wrapper")
    max_imp = float(df_emb_plot["importancia_entropia_media"].max() * 100)
    ax2.set_xlim(0, max_imp * 1.22)
    for b in barras:
        w = b.get_width()
        ax2.text(w + 0.4, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8)

    from matplotlib.patches import Patch
    legenda_emb = [
        Patch(facecolor="#c53030", edgecolor="#1f2937", label=f"Selecionado pelo Wrapper (k*={k_otimo})"),
        Patch(facecolor="#a0aec0", edgecolor="#1f2937", label="Descartado pelo Wrapper"),
    ]
    ax2.legend(handles=legenda_emb, loc="lower right", fontsize=8.5)

    fig.tight_layout()
    p2 = pasta_saida / "02_wrapper_sfs_e_importancia_embutida.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    arquivos.append(p2)

    # Figura 3: Impacto Antes vs. Pós-Filtro vs. Pós-Wrapper em F1-Macro e Tempo (KNN vs Árvore)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    sns.barplot(
        data=df_bench,
        x="etapa_selecao",
        y="f1_macro_cv",
        hue="modelo",
        palette=["#2b6cb0", "#2f855a"],
        edgecolor="#1f2937",
        ax=ax1,
    )
    ax1.set_ylim(0.60, 0.75)
    ax1.set_xlabel("")
    ax1.set_ylabel("F1-Macro Médio (5-fold CV)")
    ax1.set_title("(a) Desempenho Preditivo por Etapa de Seleção")
    ax1.legend(loc="upper left", fontsize=8.5)
    for container in ax1.containers:
        ax1.bar_label(container, fmt="%.4f", padding=3, fontsize=8.2)

    sns.barplot(
        data=df_bench,
        x="etapa_selecao",
        y="tempo_5folds_seg",
        hue="modelo",
        palette=["#2b6cb0", "#2f855a"],
        edgecolor="#1f2937",
        ax=ax2,
    )
    ax2.set_xlabel("")
    ax2.set_ylabel("Tempo Total nos 5 Folds (segundos)")
    ax2.set_title("(b) Custo Computacional (Treino + Inferência CV)")
    ax2.legend(loc="upper right", fontsize=8.5)
    max_t = float(df_bench["tempo_5folds_seg"].max())
    ax2.set_ylim(0, max_t * 1.18)
    for container in ax2.containers:
        ax2.bar_label(container, fmt="%.2fs", padding=3, fontsize=8.2)

    fig.tight_layout()
    p3 = pasta_saida / "03_comparacao_desempenho_e_tempo.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    arquivos.append(p3)

    return arquivos


def main() -> None:
    raiz = Path(__file__).resolve().parent.parent
    pasta_saida = raiz / "results" / "selecao_atributos"
    pasta_saida.mkdir(parents=True, exist_ok=True)

    X, y = carregar_dados_limpos()
    X_train, _, y_train, _ = dividir_treino_teste(X, y)

    # 1. Método Filtro
    colunas_pos_filtro, matriz_corr, df_mi, remocoes = calcular_filtro_treino(X_train, y_train)
    pd.DataFrame(remocoes).to_csv(pasta_saida / "filtro_atributos_removidos.csv", index=False, encoding="utf-8")

    # 2. Método Wrapper (SFS)
    subconjunto_sfs, df_hist_sfs = executar_wrapper_sfs(X_train, y_train, colunas_pos_filtro)
    df_hist_sfs_csv = df_hist_sfs.copy()
    df_hist_sfs_csv["subconjunto_acumulado"] = df_hist_sfs_csv["subconjunto_acumulado"].apply(", ".join)
    df_hist_sfs_csv.to_csv(pasta_saida / "wrapper_sfs_historico.csv", index=False, encoding="utf-8")

    # 3. Método Embutido (Árvore de Decisão)
    df_embutido = calcular_importancia_embutida(X_train, y_train, colunas_pos_filtro)

    # Tabela unificada comparando Filtro (MI) + Embutido (Gini/Entropia) + Wrapper (Ordem SFS)
    ordem_sfs = {
        row["atributo_adicionado"]: int(row["passo_k"])
        for _, row in df_hist_sfs.iterrows()
    }
    df_consolidado = df_embutido.merge(
        df_mi[["atributo", "mutual_info"]], on="atributo", how="left"
    )
    df_consolidado["ordem_entrada_sfs"] = df_consolidado["atributo"].map(ordem_sfs)
    df_consolidado["selecionado_wrapper"] = df_consolidado["atributo"].isin(subconjunto_sfs)
    df_consolidado = df_consolidado[
        [
            "atributo",
            "grupo",
            "mutual_info",
            "importancia_entropia_media",
            "importancia_gini_media",
            "ordem_entrada_sfs",
            "selecionado_wrapper",
        ]
    ]
    df_consolidado.to_csv(
        pasta_saida / "comparacao_3_metodos_selecao.csv", index=False, encoding="utf-8"
    )

    # 4. Benchmark Antes vs. Pós-Filtro vs. Pós-Wrapper
    conjuntos = [
        (f"1. Todas ({X_train.shape[1]} atrib.)", list(X_train.columns)),
        (f"2. Pós-Filtro ({len(colunas_pos_filtro)} atrib.)", colunas_pos_filtro),
        (f"3. Pós-Wrapper ({len(subconjunto_sfs)} atrib.)", subconjunto_sfs),
    ]
    df_bench = comparar_desempenho_e_tempo_cv(X_train, y_train, conjuntos)
    df_bench.to_csv(pasta_saida / "benchmark_impacto_selecao.csv", index=False, encoding="utf-8")

    # Salvar listas de atributos para uso nas etapas de modelagem e experimentos
    metadados_selecao = {
        "todos_atributos": list(X_train.columns),
        "pos_filtro": colunas_pos_filtro,
        "pos_wrapper_sfs": subconjunto_sfs,
        "tolerancia_parcimonia_sfs": TOLERANCIA_PARCIMONIA_SFS,
    }
    (pasta_saida / "atributos_selecionados.json").write_text(
        json.dumps(metadados_selecao, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 5. Gerar figuras 300 dpi
    arquivos_fig = gerar_figuras_selecao(
        matriz_corr, df_hist_sfs, df_embutido, subconjunto_sfs, df_bench, pasta_saida
    )

    print("=" * 72)
    print("RESULTADOS DA SELEÇÃO DE ATRIBUTOS (TREINO 80%)")
    print("=" * 72)
    print(f"Atributos iniciais           : {X_train.shape[1]}")
    print(f"Atributos após Filtro        : {len(colunas_pos_filtro)} -> {colunas_pos_filtro}")
    print(f"Atributos após Wrapper (SFS) : {len(subconjunto_sfs)} -> {subconjunto_sfs}")
    print("\n--- Atributos Removidos pelo Método Filtro ---")
    print(pd.DataFrame(remocoes)[["removida", "mantida", "spearman_r", "motivo"]].to_string(index=False))
    print("\n--- Comparação dos 3 Paradigmas nos 16 Atributos Pós-Filtro ---")
    print(df_consolidado.to_string(index=False))
    print("\n--- Impacto em Desempenho e Tempo (5-fold CV no Treino) ---")
    print(df_bench.to_string(index=False))
    print("\nFiguras geradas em results/selecao_atributos/:")
    for arq in arquivos_fig:
        print(f"  - {arq.name}")


if __name__ == "__main__":
    main()
