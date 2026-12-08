"""
Limpeza, saneamento e prevenção de data leakage na base DNPI2025.

Gera:
- data/processed/dnpi2025_limpo.csv
  Base contendo exclusivamente a variável alvo (PARTO em {1, 2}) e atributos
  conhecidos antes do parto (pré-natais, obstétricos prévios e sociodemográficos),
  com códigos de "ignorado" e outliers biologicamente implausíveis convertidos
  para NaN (sem imputar antes do split treino/teste para evitar vazamento).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


CODIGO_IBGE_TERESINA = 221100

# Atributos candidatos conhecidos antes da decisão/ocorrência da via de parto.
# Nota: pares estruturalmente redundantes do SINASC (ex.: ESCMAE vs ESCMAE2010 vs ESCMAEAGR1;
# GESTACAO vs SEMAGESTAC; CONSULTAS vs CONSPRENAT; QTDGESTANT vs PARIDADE) são mantidos
# aqui já saneados para avaliação posterior pelo Método Filtro.
COLUNAS_PRE_PARTO: list[str] = [
    # Histórico obstétrico
    "QTDGESTANT",
    "QTDPARTNOR",
    "QTDPARTCES",
    "QTDFILVIVO",
    "QTDFILMORT",
    "PARIDADE",
    # Gestação atual (clínicas pré-parto)
    "GRAVIDEZ",
    "TPAPRESENT",
    "SEMAGESTAC",
    "GESTACAO",
    "SEXO",
    # Assistência pré-natal / acesso
    "CONSULTAS",
    "CONSPRENAT",
    "MESPRENAT",
    "KOTELCHUCK",
    # Socioeconômicas e demográficas maternas
    "IDADEMAE",
    "ESTCIVMAE",
    "ESCMAE2010",
    "ESCMAE",
    "ESCMAEAGR1",
    "RACACORMAE",
]

# Códigos de "Ignorado" segundo o dicionário oficial do SINASC (DNV).
# Observação importante verificada por tabulação cruzada na base:
# Em ESCMAE2010 e ESCMAEAGR1, o valor 0 significa "Sem escolaridade" (corresponde
# 100% a ESCMAE == 1), portanto apenas o código 9 representa "Ignorado".
# Já em SEXO, 0 (e 9) representa "Ignorado" (1 = Masculino, 2 = Feminino).
CODIGOS_IGNORADO: dict[str, list[int | float]] = {
    "ESTCIVMAE": [9],
    "ESCMAE": [9],
    "ESCMAE2010": [9],
    "ESCMAEAGR1": [9],
    "RACACORMAE": [9],
    "GESTACAO": [9],
    "GRAVIDEZ": [9],
    "CONSULTAS": [9],
    "TPAPRESENT": [9],
    "KOTELCHUCK": [9],
    "CONSPRENAT": [99],
    "MESPRENAT": [99],
    "SEXO": [0, 9],
}

# Faixas plausíveis (mínimo, máximo) para variáveis quantitativas pré-natais
LIMITES_PLAUSIVEIS: dict[str, tuple[float, float]] = {
    "IDADEMAE": (10.0, 60.0),
    "SEMAGESTAC": (19.0, 45.0),
    "QTDGESTANT": (0.0, 20.0),
    "QTDPARTNOR": (0.0, 15.0),
    "QTDPARTCES": (0.0, 10.0),
    "QTDFILVIVO": (0.0, 15.0),
    "QTDFILMORT": (0.0, 15.0),
    "CONSPRENAT": (0.0, 40.0),
    "MESPRENAT": (1.0, 9.0),
}


def limpar_dnpi2025(df_bruto: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """
    Executa a filtragem, prevenção de data leakage e saneamento da base DNPI2025.

    Retorna:
        df_limpo: DataFrame apenas com atributos pré-parto saneados + CAPITAL_PI + PARTO.
        relatorio: Dicionário com contagens de auditoria para documentação metodológica.
    """
    n_inicial = len(df_bruto)

    # 1. Filtrar variável alvo válida: PARTO em {1 (Vaginal), 2 (Cesáreo)}
    parto_num = pd.to_numeric(df_bruto["PARTO"], errors="coerce")
    mascara_alvo_valido = parto_num.isin([1, 2])
    df_valido = df_bruto.loc[mascara_alvo_valido].copy().reset_index(drop=True)
    df_valido["PARTO"] = parto_num.loc[mascara_alvo_valido].astype(int).reset_index(drop=True)
    n_apos_filtro_alvo = len(df_valido)

    # 2. Construir variável regional CAPITAL_PI (Teresina 221100 = 1, Interior = 0)
    codmunres_num = pd.to_numeric(df_valido["CODMUNRES"], errors="coerce")
    capital_pi = np.where(
        codmunres_num.isna(),
        np.nan,
        (codmunres_num == CODIGO_IBGE_TERESINA).astype(float),
    )

    # 3. Selecionar exclusivamente atributos candidatos pré-parto (prevenção de data leakage)
    faltantes = [c for c in COLUNAS_PRE_PARTO if c not in df_valido.columns]
    if faltantes:
        raise KeyError(f"Colunas esperadas ausentes na base: {faltantes}")

    df_limpo = df_valido[COLUNAS_PRE_PARTO].apply(pd.to_numeric, errors="coerce")
    df_limpo["CAPITAL_PI"] = capital_pi

    # 4. Converter códigos de "Ignorado" para NaN
    contagem_ignorados: dict[str, int] = {}
    for col, codigos in CODIGOS_IGNORADO.items():
        if col in df_limpo.columns:
            mascara_ig = df_limpo[col].isin(codigos)
            qtd = int(mascara_ig.sum())
            if qtd > 0:
                df_limpo.loc[mascara_ig, col] = np.nan
            contagem_ignorados[col] = qtd

    # 5. Tratar outliers fora dos limites biologicamente plausíveis
    contagem_outliers: dict[str, int] = {}
    for col, (v_min, v_max) in LIMITES_PLAUSIVEIS.items():
        if col in df_limpo.columns:
            serie = df_limpo[col]
            mascara_out = serie.notna() & ((serie < v_min) | (serie > v_max))
            qtd = int(mascara_out.sum())
            if qtd > 0:
                df_limpo.loc[mascara_out, col] = np.nan
            contagem_outliers[col] = qtd

    # 6. Tratar inconsistências obstétricas diretas de digitação
    # (nº de partos cesáreos ou normais anteriores maior que o total de gestações anteriores)
    inconsist_ces = (
        df_limpo["QTDPARTCES"].notna()
        & df_limpo["QTDGESTANT"].notna()
        & (df_limpo["QTDPARTCES"] > df_limpo["QTDGESTANT"])
    )
    n_inconsist_ces = int(inconsist_ces.sum())
    if n_inconsist_ces > 0:
        df_limpo.loc[inconsist_ces, "QTDPARTCES"] = np.nan

    inconsist_nor = (
        df_limpo["QTDPARTNOR"].notna()
        & df_limpo["QTDGESTANT"].notna()
        & (df_limpo["QTDPARTNOR"] > df_limpo["QTDGESTANT"])
    )
    n_inconsist_nor = int(inconsist_nor.sum())
    if n_inconsist_nor > 0:
        df_limpo.loc[inconsist_nor, "QTDPARTNOR"] = np.nan

    # Adicionar alvo ao final
    df_limpo["PARTO"] = df_valido["PARTO"]

    colunas_removidas = [c for c in df_bruto.columns if c not in COLUNAS_PRE_PARTO and c != "PARTO"]

    relatorio: dict[str, object] = {
        "linhas_iniciais": n_inicial,
        "linhas_removidas_alvo_invalido": n_inicial - n_apos_filtro_alvo,
        "linhas_finais": n_apos_filtro_alvo,
        "colunas_iniciais": len(df_bruto.columns),
        "colunas_removidas_qtd": len(colunas_removidas),
        "colunas_finais": len(df_limpo.columns),
        "distribuicao_parto": df_limpo["PARTO"].value_counts().to_dict(),
        "distribuicao_capital_pi": df_limpo["CAPITAL_PI"].value_counts(dropna=False).to_dict(),
        "ignorados_convertidos_nan": contagem_ignorados,
        "outliers_convertidos_nan": contagem_outliers,
        "inconsistencias_qtdpartces_maior_qtdgestant": n_inconsist_ces,
        "inconsistencias_qtdpartnor_maior_qtdgestant": n_inconsist_nor,
        "nulos_finais_por_coluna": df_limpo.isna().sum().to_dict(),
    }

    return df_limpo, relatorio


def formatar_relatorio(relatorio: dict[str, object]) -> str:
    linhas: list[str] = [
        "=" * 68,
        "RELATÓRIO DE LIMPEZA E PREVENÇÃO DE DATA LEAKAGE - DNPI2025",
        "=" * 68,
        f"Registros brutos                 : {relatorio['linhas_iniciais']}",
        f"Removidos (PARTO ausente/invál.) : {relatorio['linhas_removidas_alvo_invalido']}",
        f"Registros válidos finais         : {relatorio['linhas_finais']}",
        f"Colunas brutas -> finais         : {relatorio['colunas_iniciais']} -> {relatorio['colunas_finais']} "
        f"(22 preditores pré-parto + alvo PARTO)",
        "",
        "Distribuição da variável alvo (PARTO):",
    ]
    dist_parto: dict[int, int] = relatorio["distribuicao_parto"]
    total = int(relatorio["linhas_finais"])
    for cod, rotulo in [(1, "Parto Vaginal"), (2, "Parto Cesáreo")]:
        qtd = dist_parto.get(cod, 0)
        linhas.append(f"  - {cod} ({rotulo}): {qtd} ({qtd / total * 100:.2f}%)")

    dist_cap: dict[float, int] = relatorio["distribuicao_capital_pi"]
    qtd_cap = dist_cap.get(1.0, 0)
    qtd_int = dist_cap.get(0.0, 0)
    linhas.extend([
        "",
        "Variável regional criada (CAPITAL_PI):",
        f"  - 1 (Teresina - 221100): {qtd_cap} ({qtd_cap / total * 100:.2f}%)",
        f"  - 0 (Interior)         : {qtd_int} ({qtd_int / total * 100:.2f}%)",
        "",
        "Códigos 'Ignorado' convertidos para NaN:",
    ])
    for col, qtd in relatorio["ignorados_convertidos_nan"].items():
        if qtd > 0:
            linhas.append(f"  - {col:12s}: {qtd}")

    linhas.append("")
    linhas.append("Outliers e inconsistências obstétricas convertidos para NaN:")
    for col, qtd in relatorio["outliers_convertidos_nan"].items():
        if qtd > 0:
            linhas.append(f"  - {col:12s} (fora da faixa plausível): {qtd}")
    linhas.append(
        f"  - QTDPARTCES > QTDGESTANT               : "
        f"{relatorio['inconsistencias_qtdpartces_maior_qtdgestant']}"
    )
    linhas.append(
        f"  - QTDPARTNOR > QTDGESTANT               : "
        f"{relatorio['inconsistencias_qtdpartnor_maior_qtdgestant']}"
    )

    linhas.append("")
    linhas.append("Valores ausentes (NaN) por coluna na base limpa (antes da imputação no treino):")
    for col, qtd in relatorio["nulos_finais_por_coluna"].items():
        pct = qtd / total * 100
        linhas.append(f"  - {col:12s}: {qtd:5d} ({pct:5.2f}%)")

    return "\n".join(linhas)


def main() -> None:
    raiz_projeto = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Limpeza, saneamento e prevenção de data leakage da base DNPI2025."
    )
    parser.add_argument(
        "-i",
        "--entrada",
        default=str(raiz_projeto / "data" / "processed" / "DNPI2025.csv"),
        help="Caminho do CSV bruto convertido (padrão: data/processed/DNPI2025.csv).",
    )
    parser.add_argument(
        "-o",
        "--saida",
        default=str(raiz_projeto / "data" / "processed" / "dnpi2025_limpo.csv"),
        help="Caminho do CSV limpo de saída (padrão: data/processed/dnpi2025_limpo.csv).",
    )
    args = parser.parse_args()

    caminho_entrada = Path(args.entrada)
    caminho_saida = Path(args.saida)

    df_bruto = pd.read_csv(caminho_entrada, low_memory=False)
    df_limpo, relatorio = limpar_dnpi2025(df_bruto)

    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    df_limpo.to_csv(caminho_saida, index=False, encoding="utf-8")

    texto_relatorio = formatar_relatorio(relatorio)
    print(texto_relatorio)
    print(f"\nBase limpa salva em: {caminho_saida}")


if __name__ == "__main__":
    main()
