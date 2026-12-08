"""
Treinamento, ajuste de hiperparâmetros e avaliação final dos classificadores:
- DummyClassifier (linha de referência ingênua: classe majoritária)
- KNN (aprendizado baseado em instâncias/distância, com StandardScaler)
- Árvore de Decisão (aprendizado simbólico por Ganho de Informação / Entropia)

Protocolo rigoroso:
1. Utiliza o subconjunto ótimo de 8 atributos selecionado pelo Wrapper SFS
   (carregado de results/selecao_atributos/atributos_selecionados.json).
2. Ajusta hiperparâmetros via GridSearchCV (5-fold StratifiedKFold) EXCLUSIVAMENTE
   no conjunto de Treino (80% = 32.537 partos), otimizando F1-Macro.
3. Avalia os modelos finais uma única vez no conjunto de Teste Holdout intocado
   (20% = 8.135 partos) com Acurácia, F1-Macro, Precisão/Recall/F1 por classe
   (Parto Vaginal = 0 e Parto Cesáreo = 1), ROC-AUC, PR-AUC e Matriz de Confusão.
4. Gera visualização legível em 300 dpi dos 3 primeiros níveis da Árvore de Decisão
   (criterion='entropy', escala real sem padronização) para interpretação no artigo.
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
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree

from pipeline_dados import (
    RANDOM_STATE_PADRAO,
    carregar_dados_limpos,
    construir_preprocessador,
    dividir_treino_teste,
    montar_pipeline_classificacao,
    obter_cv_estratificado,
)

warnings.filterwarnings("ignore", message="Found unknown categories in columns")
warnings.filterwarnings("ignore", message="`sklearn.utils.parallel.delayed`")


MAPA_NOMES_LEGIVEIS_ARVORE = {
    "QTDPARTCES": "Cesáreas Anteriores",
    "QTDPARTNOR": "Partos Normais Anteriores",
    "QTDFILVIVO": "Filhos Vivos Anteriores",
    "IDADEMAE": "Idade da Mãe (anos)",
    "CONSPRENAT": "Consultas de Pré-Natal",
    "CAPITAL_PI": "Reside em Teresina",
    "TPAPRESENT_1.0": "Apresentação Cefálica",
    "TPAPRESENT_2.0": "Apresentação Pélvica",
    "TPAPRESENT_3.0": "Apresentação Transversa",
    "GRAVIDEZ_1.0": "Gravidez Única",
    "GRAVIDEZ_2.0": "Gravidez Dupla",
    "GRAVIDEZ_3.0": "Gravidez Tripla+",
}


def carregar_subconjunto_wrapper(raiz: Path) -> list[str]:
    caminho_json = raiz / "results" / "selecao_atributos" / "atributos_selecionados.json"
    if not caminho_json.exists():
        raise FileNotFoundError(
            f"Arquivo {caminho_json} não encontrado. Execute `python src/feature_selection.py` antes."
        )
    dados = json.loads(caminho_json.read_text(encoding="utf-8"))
    return list(dados["pos_wrapper_sfs"])


def calcular_metricas_teste(
    nome_modelo: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    f1_cv_media: float,
    f1_cv_dp: float,
    tempo_treino_seg: float,
) -> dict[str, object]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "modelo": nome_modelo,
        "f1_macro_cv_media": round(f1_cv_media, 4),
        "f1_macro_cv_dp": round(f1_cv_dp, 4),
        "acuracia_teste": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_macro_teste": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "roc_auc_teste": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc_cesareo_teste": round(float(average_precision_score(y_true, y_prob)), 4),
        "precisao_vaginal": round(float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "recall_vaginal": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "f1_vaginal": round(float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "precisao_cesareo": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall_cesareo": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_cesareo": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "tn_vaginal_correto": int(tn),
        "fp_vaginal_prev_cesareo": int(fp),
        "fn_cesareo_prev_vaginal": int(fn),
        "tp_cesareo_correto": int(tp),
        "tempo_ajuste_seg": round(tempo_treino_seg, 2),
    }


def treinar_e_avaliar_modelos(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cols_wrapper: list[str],
) -> tuple[
    pd.DataFrame,
    dict[str, object],
    dict[str, tuple[np.ndarray, np.ndarray]],
    dict[str, pd.DataFrame],
]:
    cv = obter_cv_estratificado()
    y_tr_np = y_train.to_numpy()
    y_te_np = y_test.to_numpy()

    X_tr_w = X_train[cols_wrapper]
    X_te_w = X_test[cols_wrapper]

    linhas_metricas: list[dict[str, object]] = []
    melhores_params: dict[str, object] = {}
    predicoes_teste: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    tabelas_grid: dict[str, pd.DataFrame] = {}

    # 1. Baseline Ingênuo: DummyClassifier (sempre prevê a classe majoritária = Cesáreo)
    t0 = time.perf_counter()
    pipe_dummy = montar_pipeline_classificacao(
        DummyClassifier(strategy="most_frequent"),
        colunas_presentes=cols_wrapper,
        escalar=False,
    )
    scores_dummy_cv = []
    for idx_tr, idx_val in cv.split(X_tr_w, y_train):
        pipe_dummy.fit(X_tr_w.iloc[idx_tr], y_tr_np[idx_tr])
        p_val = pipe_dummy.predict(X_tr_w.iloc[idx_val])
        scores_dummy_cv.append(float(f1_score(y_tr_np[idx_val], p_val, average="macro")))
    pipe_dummy.fit(X_tr_w, y_tr_np)
    t_dummy = time.perf_counter() - t0
    pred_dummy = pipe_dummy.predict(X_te_w)
    prob_dummy = pipe_dummy.predict_proba(X_te_w)[:, 1]

    linhas_metricas.append(
        calcular_metricas_teste(
            "Baseline (Dummy - Majoritária)",
            y_te_np,
            pred_dummy,
            prob_dummy,
            float(np.mean(scores_dummy_cv)),
            float(np.std(scores_dummy_cv, ddof=1)),
            t_dummy,
        )
    )
    predicoes_teste["Baseline (Dummy)"] = (pred_dummy, prob_dummy)

    # 2. GridSearchCV para KNN e Árvore de Decisão (Entropia)
    configuracoes = [
        (
            "KNN",
            "KNN (Pós-Wrapper, 8 atrib.)",
            cols_wrapper,
            True,
            KNeighborsClassifier(metric="euclidean", n_jobs=-1),
            {
                "classificador__n_neighbors": [15, 25, 35, 45],
                "classificador__weights": ["uniform", "distance"],
            },
        ),
        (
            "Arvore_Decisao",
            "Árvore de Decisão (Entropia, 8 atrib.)",
            cols_wrapper,
            False,
            DecisionTreeClassifier(criterion="entropy", random_state=RANDOM_STATE_PADRAO),
            {
                "classificador__max_depth": [4, 5, 6, 7, 8, 10],
                "classificador__min_samples_leaf": [20, 50, 100, 150],
            },
        ),
    ]

    for chave, rotulo, cols_uso, escalar, estimador, grade in configuracoes:
        X_tr_u = X_train[cols_uso]
        X_te_u = X_test[cols_uso]
        pipe = montar_pipeline_classificacao(estimador, colunas_presentes=cols_uso, escalar=escalar)

        t0 = time.perf_counter()
        grid = GridSearchCV(
            estimator=pipe,
            param_grid=grade,
            scoring="f1_macro",
            cv=cv,
            n_jobs=1,
            refit=True,
        )
        grid.fit(X_tr_u, y_tr_np)
        tempo = time.perf_counter() - t0

        idx_best = int(grid.best_index_)
        f1_cv_m = float(grid.cv_results_["mean_test_score"][idx_best])
        f1_cv_s = float(grid.cv_results_["std_test_score"][idx_best])

        melhor_modelo = grid.best_estimator_
        y_pred = melhor_modelo.predict(X_te_u)
        y_prob = melhor_modelo.predict_proba(X_te_u)[:, 1]

        params_limpos = {
            k.replace("classificador__", ""): v for k, v in grid.best_params_.items()
        }
        melhores_params[chave] = {
            "rotulo": rotulo,
            "qtd_atributos": len(cols_uso),
            "atributos": cols_uso,
            "melhores_hiperparametros": params_limpos,
            "f1_macro_cv_media": round(f1_cv_m, 5),
            "f1_macro_cv_dp": round(f1_cv_s, 5),
        }

        df_cv = pd.DataFrame(grid.cv_results_)
        cols_resumo = [c for c in df_cv.columns if c.startswith("param_")] + [
            "mean_test_score",
            "std_test_score",
            "rank_test_score",
        ]
        tabelas_grid[chave] = df_cv[cols_resumo].sort_values("rank_test_score")

        linhas_metricas.append(
            calcular_metricas_teste(
                rotulo,
                y_te_np,
                y_pred,
                y_prob,
                f1_cv_m,
                f1_cv_s,
                tempo,
            )
        )
        predicoes_teste[rotulo] = (y_pred, y_prob)

    return pd.DataFrame(linhas_metricas), melhores_params, predicoes_teste, tabelas_grid


def gerar_figuras_modelagem(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cols_wrapper: list[str],
    df_metricas: pd.DataFrame,
    predicoes_teste: dict[str, tuple[np.ndarray, np.ndarray]],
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
    y_te_np = y_test.to_numpy()

    # Figura 1: Matrizes de Confusão lado a lado (KNN vs. Árvore de Decisão por Entropia)
    modelos_cm = [
        ("KNN (Pós-Wrapper, 8 atrib.)", "Blues"),
        ("Árvore de Decisão (Entropia, 8 atrib.)", "Greens"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6))
    rotulos_classes = ["Vaginal (0)", "Cesáreo (1)"]

    for ax, (nome_m, cmap) in zip(axes, modelos_cm):
        y_pred, _ = predicoes_teste[nome_m]
        cm = confusion_matrix(y_te_np, y_pred, labels=[0, 1])
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100

        anotacoes = np.empty_like(cm, dtype=object)
        for i in range(2):
            for j in range(2):
                anotacoes[i, j] = f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)".replace(",", ".")

        sns.heatmap(
            cm_pct,
            annot=anotacoes,
            fmt="",
            cmap=cmap,
            vmin=0,
            vmax=100,
            cbar=False,
            xticklabels=rotulos_classes,
            yticklabels=rotulos_classes,
            annot_kws={"size": 10.5, "weight": "bold"},
            linewidths=1.0,
            linecolor="#1f2937",
            ax=ax,
        )
        titulo_curto = "KNN (Distância Euclidiana)" if "KNN" in nome_m else "Árvore de Decisão (Entropia)"
        f1_m = float(df_metricas.loc[df_metricas["modelo"] == nome_m, "f1_macro_teste"].iloc[0])
        acc_m = float(df_metricas.loc[df_metricas["modelo"] == nome_m, "acuracia_teste"].iloc[0])
        ax.set_title(f"{titulo_curto}\n(Acc={acc_m*100:.2f}% | F1-Macro={f1_m:.4f})")
        ax.set_xlabel("Classe Prevista")
        ax.set_ylabel("Classe Real" if ax is axes[0] else "")

    fig.suptitle(
        "Matrizes de Confusão no Conjunto de Teste Holdout (n = 8.135 partos)",
        fontsize=12.5,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    p1 = pasta_saida / "01_matrizes_confusao_teste.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    arquivos.append(p1)

    # Figura 2: Curvas ROC no Teste + Comparativo de Métricas (Baseline, KNN e Árvore)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0), gridspec_kw={"width_ratios": [1.0, 1.2]})

    cores_roc = {
        "KNN (Pós-Wrapper, 8 atrib.)": ("#2b6cb0", "KNN (8 atrib.)"),
        "Árvore de Decisão (Entropia, 8 atrib.)": ("#2f855a", "Árvore de Decisão - Entropia (8 atrib.)"),
    }
    ax1.plot([0, 1], [0, 1], linestyle="--", color="#718096", linewidth=1.2, label="Baseline / Aleatório (AUC = 0.5000)")
    for nome_m, (cor, apelido) in cores_roc.items():
        _, y_prob = predicoes_teste[nome_m]
        fpr, tpr, _ = roc_curve(y_te_np, y_prob)
        auc_val = roc_auc_score(y_te_np, y_prob)
        ax1.plot(fpr, tpr, color=cor, linewidth=2.1, label=f"{apelido} (AUC = {auc_val:.4f})")

    ax1.set_xlabel("Taxa de Falsos Positivos (1 - Especificidade)")
    ax1.set_ylabel("Taxa de Verdadeiros Positivos (Sensibilidade Cesáreo)")
    ax1.set_title("(a) Curvas ROC no Conjunto de Teste")
    ax1.legend(loc="lower right", fontsize=8.6)

    modelos_barras = [
        "Baseline (Dummy - Majoritária)",
        "KNN (Pós-Wrapper, 8 atrib.)",
        "Árvore de Decisão (Entropia, 8 atrib.)",
    ]
    apelidos_barras = {
        "Baseline (Dummy - Majoritária)": "Dummy (Baseline)",
        "KNN (Pós-Wrapper, 8 atrib.)": "KNN",
        "Árvore de Decisão (Entropia, 8 atrib.)": "Árvore (Entropia)",
    }
    sub_m = df_metricas[df_metricas["modelo"].isin(modelos_barras)].copy()
    sub_m["Modelo_Curto"] = sub_m["modelo"].map(apelidos_barras)
    df_long = sub_m.melt(
        id_vars="Modelo_Curto",
        value_vars=["acuracia_teste", "f1_macro_teste", "recall_vaginal", "recall_cesareo"],
        var_name="Métrica",
        value_name="Valor",
    )
    mapa_metrica = {
        "acuracia_teste": "Acurácia",
        "f1_macro_teste": "F1-Macro",
        "recall_vaginal": "Recall Vaginal",
        "recall_cesareo": "Recall Cesáreo",
    }
    df_long["Métrica"] = df_long["Métrica"].map(mapa_metrica)

    sns.barplot(
        data=df_long,
        x="Métrica",
        y="Valor",
        hue="Modelo_Curto",
        palette=["#a0aec0", "#2b6cb0", "#2f855a"],
        edgecolor="#1f2937",
        ax=ax2,
    )
    ax2.set_ylim(0, 1.15)
    ax2.set_xlabel("")
    ax2.set_ylabel("Pontuação no Teste (0 a 1)")
    ax2.set_title("(b) Desempenho por Métrica no Conjunto de Teste")
    ax2.legend(loc="upper left", ncol=3, fontsize=8.3)
    for container in ax2.containers:
        ax2.bar_label(container, fmt="%.2f", padding=2, fontsize=8.0)

    fig.tight_layout()
    p2 = pasta_saida / "02_curvas_roc_e_metricas_teste.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    arquivos.append(p2)

    # Figura 3: Visualização Interpretável dos 3 Primeiros Níveis da Árvore de Decisão (Entropia)
    prep_arv = construir_preprocessador(cols_wrapper, escalar=False)
    X_tr_arv = prep_arv.fit_transform(X_train[cols_wrapper])
    nomes_cols = [MAPA_NOMES_LEGIVEIS_ARVORE.get(c, c) for c in X_tr_arv.columns]

    arvore_vis = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=3,
        min_samples_leaf=100,
        random_state=RANDOM_STATE_PADRAO,
    )
    arvore_vis.fit(X_tr_arv, y_train.to_numpy())

    fig, ax = plt.subplots(figsize=(20.5, 9.4))
    anotacoes_arvore = plot_tree(
        arvore_vis,
        feature_names=nomes_cols,
        class_names=["Vaginal", "Cesáreo"],
        filled=True,
        rounded=True,
        proportion=True,
        impurity=True,
        precision=2,
        fontsize=10,
        ax=ax,
    )
    traducoes = [
        ("entropy =", "entropia ="),
        ("samples =", "amostras ="),
        ("value =", "prop. [Vag, Ces] ="),
        ("class =", "classe ="),
    ]
    for texto_obj in anotacoes_arvore:
        t = texto_obj.get_text()
        if t.strip() == "True":
            t = "Sim"
        elif t.strip() == "False":
            t = "Não"
        else:
            for orig, trad in traducoes:
                t = t.replace(orig, trad)
        texto_obj.set_text(t)

    ax.set_title(
        "Regras Superiores da Árvore de Decisão (Critério: Entropia | Profundidade = 3 | Unidades Reais)",
        fontsize=13.5,
        fontweight="bold",
        pad=14,
    )
    fig.tight_layout()
    p3 = pasta_saida / "03_arvore_decisao_entropia_nivel3.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    arquivos.append(p3)

    return arquivos


def main() -> None:
    raiz = Path(__file__).resolve().parent.parent
    pasta_modelagem = raiz / "results" / "modelagem"
    pasta_modelagem.mkdir(parents=True, exist_ok=True)

    cols_wrapper = carregar_subconjunto_wrapper(raiz)
    X, y = carregar_dados_limpos()
    X_train, X_test, y_train, y_test = dividir_treino_teste(X, y)

    df_metricas, melhores_params, predicoes_teste, tabelas_grid = treinar_e_avaliar_modelos(
        X_train, X_test, y_train, y_test, cols_wrapper
    )

    caminho_csv_raiz = raiz / "results" / "metricas_modelos.csv"
    df_metricas.to_csv(caminho_csv_raiz, index=False, encoding="utf-8")
    df_metricas.to_csv(pasta_modelagem / "metricas_modelos_teste.csv", index=False, encoding="utf-8")

    (pasta_modelagem / "melhores_hiperparametros.json").write_text(
        json.dumps(melhores_params, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for chave, df_g in tabelas_grid.items():
        df_g.to_csv(pasta_modelagem / f"gridsearch_{chave.lower()}.csv", index=False, encoding="utf-8")

    arquivos_fig = gerar_figuras_modelagem(
        X_train, y_train, y_test, cols_wrapper, df_metricas, predicoes_teste, pasta_modelagem
    )

    print("=" * 76)
    print("RESULTADOS DA MODELAGEM E AVALIAÇÃO NO TESTE HOLDOUT (20%) - KNN vs. ÁRVORE")
    print("=" * 76)
    print("\n--- Melhores Hiperparâmetros (GridSearchCV 5-fold no Treino) ---")
    for _, info in melhores_params.items():
        print(
            f"  - {info['rotulo']}: {info['melhores_hiperparametros']} "
            f"| F1-Macro CV = {info['f1_macro_cv_media']:.4f} ± {info['f1_macro_cv_dp']:.4f}"
        )

    cols_exibicao = [
        "modelo",
        "f1_macro_cv_media",
        "acuracia_teste",
        "f1_macro_teste",
        "roc_auc_teste",
        "recall_vaginal",
        "recall_cesareo",
        "precisao_vaginal",
        "precisao_cesareo",
    ]
    print("\n--- Desempenho Final no Conjunto de Teste (n = 8.135) ---")
    print(df_metricas[cols_exibicao].to_string(index=False))
    print(f"\nTabela principal salva em: {caminho_csv_raiz}")
    print("Figuras 300 dpi geradas em results/modelagem/:")
    for arq in arquivos_fig:
        print(f"  - {arq.name}")


if __name__ == "__main__":
    main()
