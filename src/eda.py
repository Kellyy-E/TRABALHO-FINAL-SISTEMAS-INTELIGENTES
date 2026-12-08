"""
Análise Exploratória dos Determinantes Clínicos e Socioeconômicos (DNPI2025).

Gera em results/eda/:
- tabela_ausentes_pos_saneamento.csv
- tabela_determinantes_via_parto.csv
- 01_alvo_e_valores_ausentes.png       (300 dpi)
- 02_determinantes_socioeconomicos.png (300 dpi)
- 03_historico_acesso_e_regiao.png     (300 dpi)
- 04_escolaridade_baixo_risco_clinico.png (300 dpi)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


MAPA_ESCMAE2010 = {
    0.0: "Sem escol.",
    1.0: "Fund. I",
    2.0: "Fund. II",
    3.0: "Ens. Médio",
    4.0: "Sup. Incomp.",
    5.0: "Sup. Comp.",
}

MAPA_RACACORMAE = {
    1.0: "Branca",
    2.0: "Preta",
    3.0: "Amarela",
    4.0: "Parda",
    5.0: "Indígena",
}

MAPA_ESTCIVMAE = {
    1.0: "Solteira",
    2.0: "Casada",
    3.0: "Viúva",
    4.0: "Sep./Divorc.",
    5.0: "União Consens.",
}

MAPA_KOTELCHUCK = {
    1.0: "Não fez PN",
    2.0: "Inadequado",
    3.0: "Intermediário",
    4.0: "Adequado",
    5.0: "Mais que adeq.",
}

MAPA_CAPITAL = {
    0.0: "Interior (PI)",
    1.0: "Teresina (Capital)",
}

MAPA_TPAPRESENT = {
    1.0: "Cefálica",
    2.0: "Pélvica/Podálica",
    3.0: "Transversa",
}

MAPA_GRAVIDEZ = {
    1.0: "Única",
    2.0: "Dupla",
    3.0: "Tripla ou +",
}


def configurar_estilo() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )


def enriquecer_categorias_eda(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["CESAREA"] = (d["PARTO"] == 2).astype(int)
    d["FAIXA_ETARIA"] = pd.cut(
        d["IDADEMAE"],
        bins=[10, 19, 24, 29, 34, 60],
        labels=["11-19", "20-24", "25-29", "30-34", "35+"],
    )
    d["CES_ANT_CAT"] = pd.cut(
        d["QTDPARTCES"],
        bins=[-0.5, 0.5, 1.5, 20.0],
        labels=["0 (Nenhuma)", "1 cesárea", "2+ cesáreas"],
    )
    d["NOR_ANT_CAT"] = pd.cut(
        d["QTDPARTNOR"],
        bins=[-0.5, 0.5, 1.5, 20.0],
        labels=["0 (Nenhum)", "1 normal", "2+ normais"],
    )
    d["ESC_LABEL"] = pd.Categorical(
        d["ESCMAE2010"].map(MAPA_ESCMAE2010),
        categories=list(MAPA_ESCMAE2010.values()),
        ordered=True,
    )
    d["RACA_LABEL"] = pd.Categorical(
        d["RACACORMAE"].map(MAPA_RACACORMAE),
        categories=["Branca", "Parda", "Preta", "Amarela", "Indígena"],
        ordered=True,
    )
    d["ESTCIV_LABEL"] = pd.Categorical(
        d["ESTCIVMAE"].map(MAPA_ESTCIVMAE),
        categories=["Casada", "Sep./Divorc.", "Solteira", "Viúva", "União Consens."],
        ordered=True,
    )
    d["KOTEL_LABEL"] = pd.Categorical(
        d["KOTELCHUCK"].map(MAPA_KOTELCHUCK),
        categories=list(MAPA_KOTELCHUCK.values()),
        ordered=True,
    )
    d["CAPITAL_LABEL"] = pd.Categorical(
        d["CAPITAL_PI"].map(MAPA_CAPITAL),
        categories=["Interior (PI)", "Teresina (Capital)"],
        ordered=True,
    )
    d["APRESENT_LABEL"] = pd.Categorical(
        d["TPAPRESENT"].map(MAPA_TPAPRESENT),
        categories=list(MAPA_TPAPRESENT.values()),
        ordered=True,
    )
    d["GRAVIDEZ_LABEL"] = pd.Categorical(
        d["GRAVIDEZ"].map(MAPA_GRAVIDEZ),
        categories=list(MAPA_GRAVIDEZ.values()),
        ordered=True,
    )
    return d


def gerar_tabelas_eda(df_eda: pd.DataFrame, pasta_saida: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    total = len(df_eda)

    # 1. Tabela de valores ausentes nas 22 variáveis preditoras + alvo
    colunas_originais = [
        c for c in df_eda.columns
        if c not in {
            "CESAREA", "FAIXA_ETARIA", "CES_ANT_CAT", "NOR_ANT_CAT",
            "ESC_LABEL", "RACA_LABEL", "ESTCIV_LABEL", "KOTEL_LABEL",
            "CAPITAL_LABEL", "APRESENT_LABEL", "GRAVIDEZ_LABEL",
        }
    ]
    nulos = df_eda[colunas_originais].isna().sum()
    df_ausentes = (
        pd.DataFrame(
            {
                "variavel": nulos.index,
                "qtd_ausentes": nulos.values,
                "pct_ausentes": (nulos.values / total * 100).round(2),
            }
        )
        .sort_values("pct_ausentes", ascending=False)
        .reset_index(drop=True)
    )
    df_ausentes.to_csv(pasta_saida / "tabela_ausentes_pos_saneamento.csv", index=False, encoding="utf-8")

    # 2. Tabela descritiva consolidada por determinante
    especificacoes = [
        ("Cesáreas anteriores (QTDPARTCES)", "CES_ANT_CAT"),
        ("Partos normais anteriores (QTDPARTNOR)", "NOR_ANT_CAT"),
        ("Escolaridade materna (ESCMAE2010)", "ESC_LABEL"),
        ("Faixa etária materna (IDADEMAE)", "FAIXA_ETARIA"),
        ("Raça/cor materna (RACACORMAE)", "RACA_LABEL"),
        ("Estado civil materno (ESTCIVMAE)", "ESTCIV_LABEL"),
        ("Adequação pré-natal (KOTELCHUCK)", "KOTEL_LABEL"),
        ("Região de residência (CAPITAL_PI)", "CAPITAL_LABEL"),
        ("Apresentação fetal (TPAPRESENT)", "APRESENT_LABEL"),
        ("Tipo de gravidez (GRAVIDEZ)", "GRAVIDEZ_LABEL"),
    ]

    registros: list[dict[str, object]] = []
    for nome_var, col in especificacoes:
        grp = df_eda.groupby(col, observed=False, dropna=False)["CESAREA"].agg(["count", "sum", "mean"])
        for cat, row in grp.iterrows():
            n_cat = int(row["count"])
            if n_cat == 0:
                continue
            rotulo_cat = "Ausente (NaN)" if pd.isna(cat) else str(cat)
            n_ces = int(row["sum"])
            n_vag = n_cat - n_ces
            registros.append(
                {
                    "determinante": nome_var,
                    "categoria": rotulo_cat,
                    "n_total": n_cat,
                    "pct_amostra": round(n_cat / total * 100, 2),
                    "n_cesareo": n_ces,
                    "pct_cesareo": round(float(row["mean"]) * 100, 2),
                    "n_vaginal": n_vag,
                    "pct_vaginal": round((1.0 - float(row["mean"])) * 100, 2),
                }
            )

    df_det = pd.DataFrame(registros)
    df_det.to_csv(pasta_saida / "tabela_determinantes_via_parto.csv", index=False, encoding="utf-8")
    return df_ausentes, df_det


def _plotar_barras_taxa(
    ax: plt.Axes,
    df_eda: pd.DataFrame,
    coluna: str,
    titulo: str,
    cor: str,
    media_geral: float,
    rotacao: int = 0,
) -> None:
    resumo = (
        df_eda.dropna(subset=[coluna])
        .groupby(coluna, observed=True)["CESAREA"]
        .agg(["count", "mean"])
        .reset_index()
    )
    resumo["pct"] = resumo["mean"] * 100

    barras = ax.bar(
        resumo[coluna].astype(str),
        resumo["pct"],
        color=cor,
        edgecolor="#1f2937",
        linewidth=0.6,
        alpha=0.9,
    )
    ax.axhline(media_geral, color="#b91c1c", linestyle="--", linewidth=1.1, label=f"Média PI ({media_geral:.1f}%)")
    ax.set_title(titulo)
    ax.set_ylabel("Taxa de Cesárea (%)")
    ax.set_ylim(0, 108)
    if rotacao:
        ax.tick_params(axis="x", rotation=rotacao)

    for barra, (_, linha) in zip(barras, resumo.iterrows()):
        altura = barra.get_height()
        ax.text(
            barra.get_x() + barra.get_width() / 2,
            altura + 1.8,
            f"{altura:.1f}%\n(n={int(linha['count'])})",
            ha="center",
            va="bottom",
            fontsize=7.8,
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.8},
        )


def gerar_figuras_eda(df_eda: pd.DataFrame, df_ausentes: pd.DataFrame, pasta_saida: Path) -> list[Path]:
    configurar_estilo()
    arquivos: list[Path] = []
    media_cesarea = float(df_eda["CESAREA"].mean() * 100)

    # Figura 1: Distribuição do Alvo vs Meta OMS + Valores Ausentes
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1, 1.35]})

    cont_parto = df_eda["PARTO"].value_counts().reindex([1, 2])
    pct_parto = cont_parto / len(df_eda) * 100
    rotulos_parto = ["Parto Vaginal\n(PARTO = 1)", "Parto Cesáreo\n(PARTO = 2)"]
    cores_parto = ["#2b6cb0", "#c53030"]
    barras1 = ax1.bar(rotulos_parto, pct_parto.values, color=cores_parto, width=0.52, edgecolor="#1f2937")
    ax1.axhspan(10, 15, color="#2f855a", alpha=0.18, label="Faixa recomendada OMS (10%–15%)")
    ax1.axhline(15, color="#2f855a", linestyle=":", linewidth=1.2)
    ax1.set_ylim(0, 80)
    ax1.set_ylabel("Proporção de Nascimentos (%)")
    ax1.set_title("(a) Distribuição da Via de Parto no Piauí (2025)")
    ax1.legend(loc="upper left", fontsize=8.5)
    for b, qtd, pct in zip(barras1, cont_parto.values, pct_parto.values):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 1.5,
            f"{pct:.2f}%\n({int(qtd):,} partos)".replace(",", "."),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    aus_plot = df_ausentes[df_ausentes["variavel"] != "PARTO"].head(14).iloc[::-1]
    barras2 = ax2.barh(aus_plot["variavel"], aus_plot["pct_ausentes"], color="#4a5568", edgecolor="#1f2937")
    ax2.axvline(5.0, color="#b91c1c", linestyle="--", linewidth=1.1, label="Limiar de 5% de ausência")
    ax2.set_xlim(0, 6.2)
    ax2.set_xlabel("Valores Ausentes após Saneamento (%)")
    ax2.set_title("(b) Top 14 Atributos com Valores Ausentes (NaN)")
    ax2.legend(loc="lower right", fontsize=8.5)
    for b, qtd in zip(barras2, aus_plot["qtd_ausentes"]):
        w = b.get_width()
        ax2.text(
            w + 0.08,
            b.get_y() + b.get_height() / 2,
            f"{w:.2f}% ({int(qtd)})",
            va="center",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )

    fig.tight_layout()
    p1 = pasta_saida / "01_alvo_e_valores_ausentes.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    arquivos.append(p1)

    # Figura 2: Determinantes Socioeconômicos e Demográficos (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8))
    _plotar_barras_taxa(
        axes[0, 0], df_eda, "ESC_LABEL", "(a) Escolaridade Materna (ESCMAE2010)", "#2b6cb0", media_cesarea, rotacao=15
    )
    _plotar_barras_taxa(
        axes[0, 1], df_eda, "FAIXA_ETARIA", "(b) Faixa Etária Materna (IDADEMAE, anos)", "#3182ce", media_cesarea
    )
    _plotar_barras_taxa(
        axes[1, 0], df_eda, "RACA_LABEL", "(c) Raça/Cor Materna (RACACORMAE)", "#4c51bf", media_cesarea
    )
    _plotar_barras_taxa(
        axes[1, 1], df_eda, "ESTCIV_LABEL", "(d) Estado Civil Materno (ESTCIVMAE)", "#6b46c1", media_cesarea, rotacao=12
    )
    axes[0, 0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Determinantes Socioeconômicos e Demográficos da Taxa de Cesárea - Piauí, 2025", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    p2 = pasta_saida / "02_determinantes_socioeconomicos.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    arquivos.append(p2)

    # Figura 3: Histórico Obstétrico, Adequação do Pré-natal e Região (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8))
    _plotar_barras_taxa(
        axes[0, 0], df_eda, "CES_ANT_CAT", "(a) Nº de Cesáreas Anteriores (QTDPARTCES)", "#c53030", media_cesarea
    )
    _plotar_barras_taxa(
        axes[0, 1], df_eda, "NOR_ANT_CAT", "(b) Nº de Partos Normais Anteriores (QTDPARTNOR)", "#2f855a", media_cesarea
    )
    _plotar_barras_taxa(
        axes[1, 0], df_eda, "KOTEL_LABEL", "(c) Adequação do Pré-natal (Índice de Kotelchuck)", "#d69e2e", media_cesarea, rotacao=12
    )
    _plotar_barras_taxa(
        axes[1, 1], df_eda, "CAPITAL_LABEL", "(d) Região de Residência (CAPITAL_PI)", "#dd6b20", media_cesarea
    )
    axes[0, 0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Histórico Obstétrico, Acesso ao Pré-Natal e Disparidade Regional - Piauí, 2025", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    p3 = pasta_saida / "03_historico_acesso_e_regiao.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    arquivos.append(p3)

    # Figura 4: Efeito da Escolaridade mesmo em Gestantes de Baixo Risco Clínico Aparente
    # Baixo risco aparente no SINASC pré-parto: gestação única (GRAVIDEZ==1), cefálica (TPAPRESENT==1),
    # a termo (SEMAGESTAC entre 37 e 41) e sem cesárea prévia (QTDPARTCES==0).
    sub = df_eda.dropna(subset=["ESC_LABEL", "QTDPARTCES", "GRAVIDEZ", "TPAPRESENT", "SEMAGESTAC"]).copy()
    cond_baixo_risco = (
        (sub["QTDPARTCES"] == 0)
        & (sub["GRAVIDEZ"] == 1)
        & (sub["TPAPRESENT"] == 1)
        & (sub["SEMAGESTAC"].between(37, 41))
    )
    sub["PERFIL_CLINICO"] = np.where(
        cond_baixo_risco,
        "Sem cesárea prévia (única, cefálica, 37–41 sem.)",
        "Com cesárea prévia ou fator clínico (pélvica/múltipla/pré-termo)",
    )

    cruzado = (
        sub.groupby(["ESC_LABEL", "PERFIL_CLINICO"], observed=True)["CESAREA"]
        .agg(["count", "mean"])
        .reset_index()
    )
    cruzado["pct_cesarea"] = cruzado["mean"] * 100

    ordem_hue = [
        "Sem cesárea prévia (única, cefálica, 37–41 sem.)",
        "Com cesárea prévia ou fator clínico (pélvica/múltipla/pré-termo)",
    ]
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    sns.barplot(
        data=cruzado,
        x="ESC_LABEL",
        y="pct_cesarea",
        hue="PERFIL_CLINICO",
        hue_order=ordem_hue,
        palette=["#2b6cb0", "#c53030"],
        edgecolor="#1f2937",
        ax=ax,
    )
    ax.axhline(15, color="#2f855a", linestyle=":", linewidth=1.3, label="Teto recomendado OMS (15%)")
    ax.set_ylim(0, 114)
    ax.set_xlabel("Escolaridade Materna (ESCMAE2010)")
    ax.set_ylabel("Taxa de Cesárea (%)")
    ax.set_title("Paradoxo Socioeconômico: Taxa de Cesárea por Escolaridade e Perfil Clínico Pré-Parto")
    ax.legend(loc="upper left", fontsize=8.8)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3, fontsize=8.3)

    fig.tight_layout()
    p4 = pasta_saida / "04_escolaridade_baixo_risco_clinico.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    arquivos.append(p4)

    return arquivos


def main() -> None:
    raiz = Path(__file__).resolve().parent.parent
    caminho_limpo = raiz / "data" / "processed" / "dnpi2025_limpo.csv"
    pasta_saida = raiz / "results" / "eda"
    pasta_saida.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(caminho_limpo)
    df_eda = enriquecer_categorias_eda(df)
    df_ausentes, df_det = gerar_tabelas_eda(df_eda, pasta_saida)
    arquivos_fig = gerar_figuras_eda(df_eda, df_ausentes, pasta_saida)

    print("=" * 68)
    print("RESUMO DA ANÁLISE EXPLORATÓRIA (EDA) - DNPI2025")
    print("=" * 68)
    print(f"Total de registros analisados: {len(df_eda)}")
    print(f"Tabelas geradas em           : {pasta_saida}")
    for arq in arquivos_fig:
        print(f"Figura 300 dpi gerada        : {arq.name}")
    print("\nAmostra dos principais gradientes na taxa de cesárea:")
    print(
        df_det[
            df_det["determinante"].isin(
                [
                    "Cesáreas anteriores (QTDPARTCES)",
                    "Escolaridade materna (ESCMAE2010)",
                    "Região de residência (CAPITAL_PI)",
                ]
            )
        ][["determinante", "categoria", "n_total", "pct_cesareo"]].to_string(index=False)
    )


if __name__ == "__main__":
    main()
