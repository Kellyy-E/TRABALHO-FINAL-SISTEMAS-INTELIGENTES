"""
Experimentos Complementares:
Comparação entre KNN e Árvore de Decisão por Entropia:

1. Avaliação de Balanceamento de Classes (Original vs. SMOTE vs. Random Undersampling):
   - Reamostragem encapsulada em imblearn.pipeline.Pipeline e aplicada EXCLUSIVAMENTE
     dentro de cada fold de treino na validação cruzada e no ajuste final sobre X_train.
   - Avalia o comportamento de KNN e Árvore de Decisão quanto ao Recall da classe
     minoritária (Parto Vaginal), Recall Cesáreo, F1-Macro, Acurácia e ROC-AUC no Teste.
2. Estudo de Ablação por Grupos de Atributos (16 atributos não-redundantes Pós-Filtro):
   - Compara o poder classificatório retrospectivo de KNN e Árvore de Decisão em 4 cenários:
       (i)   Apenas atributos Demográficos / Pré-natal (8 atrib.)
       (ii)  Apenas atributos Obstétricos (8 atrib.)
       (iii) Combinado Pós-Filtro (16 atrib.)
       (iv)  Combinado Pós-Wrapper SFS (8 atrib. ótimos)

Consolida as tabelas CSV e figuras finais (300 dpi) em results/artigo/.
"""

from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from pipeline_dados import (
    GRUPO_CLINICO_OBSTETRICO,
    GRUPO_SOCIOECONOMICO_ACESSO,
    RANDOM_STATE_PADRAO,
    carregar_dados_limpos,
    construir_preprocessador,
    dividir_treino_teste,
    obter_cv_estratificado,
)

warnings.filterwarnings("ignore", message="Found unknown categories in columns")
warnings.filterwarnings("ignore", message="`sklearn.utils.parallel.delayed`")


def carregar_artefatos_anteriores(raiz: Path) -> tuple[list[str], list[str], dict[str, object]]:
    cam_sel = raiz / "results" / "selecao_atributos" / "atributos_selecionados.json"
    cam_hip = raiz / "results" / "modelagem" / "melhores_hiperparametros.json"
    sel = json.loads(cam_sel.read_text(encoding="utf-8"))
    hip = json.loads(cam_hip.read_text(encoding="utf-8"))
    return list(sel["pos_wrapper_sfs"]), list(sel["pos_filtro"]), hip


def _avaliar_pipeline_cv_e_teste(
    construtor_pipe,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    cv = obter_cv_estratificado()
    y_tr_np = y_train.to_numpy()
    y_te_np = y_test.to_numpy()

    f1_cv: list[float] = []
    rec_vag_cv: list[float] = []
    for idx_tr, idx_val in cv.split(X_train, y_train):
        p = construtor_pipe()
        p.fit(X_train.iloc[idx_tr], y_tr_np[idx_tr])
        pred_v = p.predict(X_train.iloc[idx_val])
        f1_cv.append(float(f1_score(y_tr_np[idx_val], pred_v, average="macro")))
        rec_vag_cv.append(float(recall_score(y_tr_np[idx_val], pred_v, pos_label=0)))

    pipe_final = construtor_pipe()
    pipe_final.fit(X_train, y_tr_np)
    y_pred = pipe_final.predict(X_test)
    y_prob = pipe_final.predict_proba(X_test)[:, 1]

    metricas = {
        "f1_macro_cv_media": round(float(np.mean(f1_cv)), 4),
        "f1_macro_cv_dp": round(float(np.std(f1_cv, ddof=1)), 4),
        "recall_vaginal_cv_media": round(float(np.mean(rec_vag_cv)), 4),
        "acuracia_teste": round(float(accuracy_score(y_te_np, y_pred)), 4),
        "f1_macro_teste": round(float(f1_score(y_te_np, y_pred, average="macro")), 4),
        "roc_auc_teste": round(float(roc_auc_score(y_te_np, y_prob)), 4),
        "recall_vaginal_teste": round(float(recall_score(y_te_np, y_pred, pos_label=0)), 4),
        "precisao_vaginal_teste": round(float(precision_score(y_te_np, y_pred, pos_label=0, zero_division=0)), 4),
        "f1_vaginal_teste": round(float(f1_score(y_te_np, y_pred, pos_label=0)), 4),
        "recall_cesareo_teste": round(float(recall_score(y_te_np, y_pred, pos_label=1)), 4),
        "precisao_cesareo_teste": round(float(precision_score(y_te_np, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_cesareo_teste": round(float(f1_score(y_te_np, y_pred, pos_label=1)), 4),
    }
    return metricas, y_pred, y_prob


def experimento_balanceamento(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cols_wrapper: list[str],
    melhores_hip: dict[str, object],
) -> pd.DataFrame:
    """
    Compara Original vs. SMOTE vs. Random Undersampling em KNN e Árvore de Decisão (Entropia).
    """
    X_tr = X_train[cols_wrapper]
    X_te = X_test[cols_wrapper]

    p_knn = melhores_hip["KNN"]["melhores_hiperparametros"]
    p_arv = melhores_hip["Arvore_Decisao"]["melhores_hiperparametros"]

    modelos = [
        (
            "KNN",
            True,
            lambda: KNeighborsClassifier(metric="euclidean", **p_knn, n_jobs=-1),
        ),
        (
            "Árvore de Decisão (Entropia)",
            False,
            lambda: DecisionTreeClassifier(
                criterion="entropy", random_state=RANDOM_STATE_PADRAO, **p_arv
            ),
        ),
    ]

    tecnicas = [
        ("Original (65,5% / 34,5%)", None),
        ("SMOTE (Oversampling)", lambda: SMOTE(random_state=RANDOM_STATE_PADRAO)),
        ("Random Undersampling", lambda: RandomUnderSampler(random_state=RANDOM_STATE_PADRAO)),
    ]

    registros: list[dict[str, object]] = []
    for nome_mod, escalar_base, construtor_clf in modelos:
        for nome_tec, construtor_sampler in tecnicas:
            usar_escala = True if nome_tec.startswith("SMOTE") else escalar_base

            def criar_pipe(
                esc=usar_escala,
                c_samp=construtor_sampler,
                c_clf=construtor_clf,
            ) -> ImbPipeline:
                etapas: list[tuple[str, object]] = [
                    ("prep", construir_preprocessador(cols_wrapper, escalar=esc)),
                ]
                if c_samp is not None:
                    etapas.append(("sampler", c_samp()))
                etapas.append(("clf", c_clf()))
                return ImbPipeline(etapas)

            met, _, _ = _avaliar_pipeline_cv_e_teste(criar_pipe, X_tr, X_te, y_train, y_test)
            registros.append(
                {
                    "modelo": nome_mod,
                    "tecnica_balanceamento": nome_tec,
                    **met,
                }
            )

    return pd.DataFrame(registros)


def experimento_ablacao(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cols_filtro: list[str],
    cols_wrapper: list[str],
    melhores_hip: dict[str, object],
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """
    Estudo de Ablação comparando KNN e Árvore de Decisão (Entropia) nos subconjuntos:
      - Só Demográficos / Pré-natal (8 atributos)
      - Só Obstétricos (8 atributos)
      - Combinado Pós-Filtro (16 atributos)
      - Combinado Pós-Wrapper SFS (8 atributos)
    """
    cols_demog_pn = [c for c in cols_filtro if c in GRUPO_SOCIOECONOMICO_ACESSO]
    cols_obst = [c for c in cols_filtro if c in GRUPO_CLINICO_OBSTETRICO]

    cenarios = [
        (f"1. Demográficos/Pré-natal ({len(cols_demog_pn)} atrib.)", cols_demog_pn),
        (f"2. Obstétricos ({len(cols_obst)} atrib.)", cols_obst),
        (f"3. Combinado Pós-Filtro ({len(cols_filtro)} atrib.)", cols_filtro),
        (f"4. Combinado Pós-Wrapper ({len(cols_wrapper)} atrib.)", cols_wrapper),
    ]

    p_knn = melhores_hip["KNN"]["melhores_hiperparametros"]
    p_arv = melhores_hip["Arvore_Decisao"]["melhores_hiperparametros"]

    modelos_ablacao = [
        (
            "KNN",
            True,
            lambda: KNeighborsClassifier(metric="euclidean", **p_knn, n_jobs=-1),
        ),
        (
            "Árvore de Decisão (Entropia)",
            False,
            lambda: DecisionTreeClassifier(
                criterion="entropy", random_state=RANDOM_STATE_PADRAO, **p_arv
            ),
        ),
    ]

    registros: list[dict[str, object]] = []
    probs_roc_arvore: dict[str, np.ndarray] = {}

    for nome_mod, escalar, construtor_clf in modelos_ablacao:
        for nome_cen, cols_cen in cenarios:
            def criar_pipe(cols=cols_cen, esc=escalar, c_clf=construtor_clf) -> ImbPipeline:
                return ImbPipeline(
                    [
                        ("prep", construir_preprocessador(cols, escalar=esc)),
                        ("clf", c_clf()),
                    ]
                )

            met, _, y_prob = _avaliar_pipeline_cv_e_teste(
                criar_pipe, X_train[cols_cen], X_test[cols_cen], y_train, y_test
            )
            registros.append(
                {
                    "modelo": nome_mod,
                    "cenario_atributos": nome_cen,
                    "qtd_atributos": len(cols_cen),
                    "lista_atributos": ", ".join(cols_cen),
                    **met,
                }
            )
            if nome_mod == "Árvore de Decisão (Entropia)":
                probs_roc_arvore[nome_cen] = y_prob

    return pd.DataFrame(registros), probs_roc_arvore


def gerar_figuras_artigo(
    df_bal: pd.DataFrame,
    df_abl: pd.DataFrame,
    probs_roc_arvore: dict[str, np.ndarray],
    y_test: pd.Series,
    pasta_artigo: Path,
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
    y_te_np = y_test.to_numpy()

    # Figura 1: Impacto do Balanceamento em KNN e Árvore de Decisão
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))
    paleta_bal = ["#2b6cb0", "#d69e2e", "#2f855a"]

    sns.barplot(
        data=df_bal,
        x="modelo",
        y="recall_vaginal_teste",
        hue="tecnica_balanceamento",
        palette=paleta_bal,
        edgecolor="#1f2937",
        ax=ax1,
    )
    ax1.set_ylim(0, 1.04)
    ax1.set_xlabel("")
    ax1.set_ylabel("Recall da Classe Minoritária - Parto Vaginal")
    ax1.set_title("(a) Impacto do Balanceamento no Recall Vaginal")
    ax1.legend(loc="upper left", fontsize=8.5, title="")
    for c in ax1.containers:
        ax1.bar_label(c, fmt="%.2f", padding=3, fontsize=8.5)

    sns.barplot(
        data=df_bal,
        x="modelo",
        y="f1_macro_teste",
        hue="tecnica_balanceamento",
        palette=paleta_bal,
        edgecolor="#1f2937",
        ax=ax2,
    )
    ax2.set_ylim(0.60, 0.775)
    ax2.set_xlabel("")
    ax2.set_ylabel("F1-Macro no Conjunto de Teste")
    ax2.set_title("(b) Comportamento do F1-Macro por Técnica")
    ax2.legend(loc="upper right", fontsize=8.5, title="")
    for c in ax2.containers:
        ax2.bar_label(c, fmt="%.4f", padding=3, fontsize=8.0)

    fig.tight_layout()
    p1 = pasta_artigo / "fig1_impacto_balanceamento.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    arquivos.append(p1)

    # Figura 2: Estudo de Ablação por Grupos de Atributos (KNN vs. Árvore de Decisão)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.0), gridspec_kw={"width_ratios": [1.18, 1.0]})

    df_abl_plot = df_abl.copy()
    mapa_curto = {
        s: s.split(" (")[0].replace("1. ", "").replace("2. ", "").replace("3. ", "").replace("4. ", "")
        for s in df_abl_plot["cenario_atributos"].unique()
    }
    df_abl_plot["Cenario_Curto"] = df_abl_plot["cenario_atributos"].map(mapa_curto)

    sns.barplot(
        data=df_abl_plot,
        x="Cenario_Curto",
        y="f1_macro_teste",
        hue="modelo",
        palette=["#2b6cb0", "#2f855a"],
        edgecolor="#1f2937",
        ax=ax1,
    )
    ax1.axhline(0.3957, color="#718096", linestyle="--", linewidth=1.1, label="Baseline Dummy (0.3957)")
    ax1.set_ylim(0.35, 0.845)
    ax1.set_xlabel("")
    ax1.set_ylabel("F1-Macro no Conjunto de Teste")
    ax1.set_title("(a) Ablação de Atributos: KNN vs. Árvore (Entropia)")
    ax1.tick_params(axis="x", rotation=11)
    ax1.legend(loc="upper left", fontsize=8.4)
    for c in ax1.containers:
        ax1.bar_label(c, fmt="%.4f", padding=2, fontsize=7.8)

    cores_abl_roc = ["#d69e2e", "#2b6cb0", "#6b46c1", "#2f855a"]
    ax2.plot([0, 1], [0, 1], linestyle="--", color="#718096", linewidth=1.1, label="Aleatório (0.5000)")
    for (nome_cen, y_prob), cor in zip(probs_roc_arvore.items(), cores_abl_roc):
        fpr, tpr, _ = roc_curve(y_te_np, y_prob)
        auc_v = roc_auc_score(y_te_np, y_prob)
        rot_curto = mapa_curto[nome_cen]
        ax2.plot(fpr, tpr, color=cor, linewidth=2.0, label=f"{rot_curto} (AUC={auc_v:.4f})")

    ax2.set_xlabel("1 - Especificidade (Falsos Positivos)")
    ax2.set_ylabel("Sensibilidade (Cesáreo)")
    ax2.set_title("(b) Curvas ROC por Grupo (Árvore de Decisão)")
    ax2.legend(loc="lower right", fontsize=8.1)

    fig.tight_layout()
    p2 = pasta_artigo / "fig2_estudo_ablacao_atributos.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    arquivos.append(p2)

    return arquivos


def copiar_figuras_chave_para_pacote_artigo(raiz: Path, pasta_artigo: Path) -> None:
    """
    Copia as figuras-chave das etapas de Seleção de Atributos e Modelagem para
    results/artigo/ formando um pacote limpo e único para artigo/main.tex.
    """
    copias = [
        (
            raiz / "results" / "eda" / "01_alvo_e_valores_ausentes.png",
            pasta_artigo / "fig_eda_alvo_e_ausentes.png",
        ),
        (
            raiz / "results" / "selecao_atributos" / "02_wrapper_sfs_e_importancia_embutida.png",
            pasta_artigo / "fig_selecao_wrapper_e_entropia.png",
        ),
        (
            raiz / "results" / "selecao_atributos" / "03_comparacao_desempenho_e_tempo.png",
            pasta_artigo / "fig_selecao_tempo_e_f1_knn_arvore.png",
        ),
        (
            raiz / "results" / "modelagem" / "01_matrizes_confusao_teste.png",
            pasta_artigo / "fig_modelagem_matrizes_confusao.png",
        ),
        (
            raiz / "results" / "modelagem" / "02_curvas_roc_e_metricas_teste.png",
            pasta_artigo / "fig_modelagem_roc_e_metricas.png",
        ),
        (
            raiz / "results" / "modelagem" / "03_arvore_decisao_entropia_nivel3.png",
            pasta_artigo / "fig_modelagem_arvore_entropia_nivel3.png",
        ),
    ]
    for origem, destino in copias:
        if origem.exists():
            shutil.copy2(origem, destino)


def main() -> None:
    raiz = Path(__file__).resolve().parent.parent
    pasta_artigo = raiz / "results" / "artigo"
    pasta_artigo.mkdir(parents=True, exist_ok=True)

    cols_wrapper, cols_filtro, melhores_hip = carregar_artefatos_anteriores(raiz)
    X, y = carregar_dados_limpos()
    X_train, X_test, y_train, y_test = dividir_treino_teste(X, y)

    # 1. Balanceamento (KNN vs. Árvore de Decisão)
    df_bal = experimento_balanceamento(X_train, X_test, y_train, y_test, cols_wrapper, melhores_hip)
    df_bal.to_csv(pasta_artigo / "tabela1_balanceamento_modelos.csv", index=False, encoding="utf-8")

    # 2. Estudo de Ablação por Grupos de Atributos (KNN vs. Árvore de Decisão)
    df_abl, probs_roc_arvore = experimento_ablacao(
        X_train, X_test, y_train, y_test, cols_filtro, cols_wrapper, melhores_hip
    )
    df_abl.to_csv(pasta_artigo / "tabela2_ablacao_grupos_atributos.csv", index=False, encoding="utf-8")

    # 3. Figuras finais em 300 dpi + consolidação do pacote do artigo
    gerar_figuras_artigo(df_bal, df_abl, probs_roc_arvore, y_test, pasta_artigo)
    copiar_figuras_chave_para_pacote_artigo(raiz, pasta_artigo)

    print("=" * 78)
    print("EXPERIMENTOS COMPLEMENTARES (KNN vs. ÁRVORE DE DECISÃO)")
    print("=" * 78)

    print("\n=== 1. IMPACTO DO BALANCEAMENTO NO CONJUNTO DE TESTE (n = 8.135) ===")
    cols_b = [
        "modelo",
        "tecnica_balanceamento",
        "acuracia_teste",
        "f1_macro_teste",
        "roc_auc_teste",
        "recall_vaginal_teste",
        "recall_cesareo_teste",
    ]
    print(df_bal[cols_b].to_string(index=False))

    print("\n=== 2. ABLAÇÃO POR GRUPOS DE ATRIBUTOS NO TESTE (KNN vs. ÁRVORE) ===")
    cols_a = [
        "modelo",
        "cenario_atributos",
        "acuracia_teste",
        "f1_macro_teste",
        "roc_auc_teste",
        "recall_vaginal_teste",
        "recall_cesareo_teste",
    ]
    print(df_abl[cols_a].to_string(index=False))

    print(f"\nPacote limpo consolidado em: {pasta_artigo}")
    for arq in sorted(pasta_artigo.iterdir()):
        print(f"  - {arq.name}")


if __name__ == "__main__":
    main()
