import argparse
import os
import tempfile
from pathlib import Path

import datasus_dbc
import dbfread
import pandas as pd


def _normalizar_serie(serie: pd.Series) -> pd.Series:
    """Converte strings vazias ou apenas espaços em NA para contagem real de categorias."""
    if pd.api.types.is_object_dtype(serie) or pd.api.types.is_string_dtype(serie):
        return serie.astype("string").str.strip().replace("", pd.NA)
    return serie


def analisar_tabela(df: pd.DataFrame, max_categorias: int = 20) -> str:
    linhas_relatorio: list[str] = []
    total_linhas = len(df)
    total_colunas = len(df.columns)

    linhas_relatorio.append("=" * 60)
    linhas_relatorio.append("RESUMO DA TABELA")
    linhas_relatorio.append("=" * 60)
    linhas_relatorio.append(f"Total de linhas : {total_linhas}")
    linhas_relatorio.append(f"Total de colunas: {total_colunas}")
    linhas_relatorio.append("")
    linhas_relatorio.append("Nomes das colunas:")
    for idx, col in enumerate(df.columns, start=1):
        linhas_relatorio.append(f"  {idx:02d}. {col}")

    colunas_categoricas: list[tuple[str, pd.Series, int]] = []
    colunas_constantes: list[tuple[str, object, int]] = []
    colunas_vazias: list[str] = []
    colunas_alta_cardinalidade: list[tuple[str, int]] = []

    for col in df.columns:
        serie = _normalizar_serie(df[col])
        nulos = int(serie.isna().sum())
        contagem = serie.dropna().value_counts()
        n_unicos = len(contagem)

        if n_unicos == 0:
            colunas_vazias.append(col)
        elif n_unicos == 1:
            colunas_constantes.append((col, contagem.index[0], nulos))
        elif n_unicos <= max_categorias:
            colunas_categoricas.append((col, contagem, nulos))
        else:
            colunas_alta_cardinalidade.append((col, n_unicos))

    linhas_relatorio.append("")
    linhas_relatorio.append("=" * 60)
    linhas_relatorio.append(
        f"CATEGORIZAÇÃO DAS LINHAS (colunas com 2 a {max_categorias} categorias distintas)"
    )
    linhas_relatorio.append("=" * 60)

    if colunas_categoricas:
        linhas_relatorio.append(
            f"Foram encontradas {len(colunas_categoricas)} coluna(s) que "
            "categorizam as linhas em múltiplos grupos:"
        )
        for col, contagem, nulos in colunas_categoricas:
            linhas_relatorio.append("")
            linhas_relatorio.append(
                f"- {col} ({len(contagem)} categorias"
                + (f", {nulos} vazios/nulos" if nulos else "")
                + "):"
            )
            for valor, qtd in contagem.items():
                pct = (qtd / total_linhas * 100) if total_linhas else 0.0
                linhas_relatorio.append(f"    - {valor}: {qtd} ({pct:.2f}%)")
    else:
        linhas_relatorio.append(
            f"Nenhuma coluna categoriza as linhas entre 2 e {max_categorias} grupos."
        )

    if colunas_constantes:
        linhas_relatorio.append("")
        linhas_relatorio.append(
            "Colunas com apenas 1 categoria (valor constante nas linhas preenchidas):"
        )
        for col, valor, nulos in colunas_constantes:
            extra = f" ({nulos} vazios/nulos)" if nulos else ""
            linhas_relatorio.append(f"  - {col}: {valor}{extra}")

    if colunas_alta_cardinalidade:
        linhas_relatorio.append("")
        linhas_relatorio.append(
            f"Colunas com mais de {max_categorias} valores distintos "
            "(identificadores, datas, códigos ou medidas):"
        )
        for col, n_unicos in colunas_alta_cardinalidade:
            linhas_relatorio.append(f"  - {col}: {n_unicos} valores distintos")

    if colunas_vazias:
        linhas_relatorio.append("")
        linhas_relatorio.append(
            "Colunas totalmente vazias: " + ", ".join(colunas_vazias)
        )

    return "\n".join(linhas_relatorio)


def converter_dbc_para_csv(
    entrada: Path,
    saida: Path | None = None,
    separador: str = ",",
    max_categorias: int = 20,
    salvar_resumo: bool = True,
) -> Path:
    if not entrada.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {entrada}")

    if saida is None:
        pasta_processed = entrada.parent.parent / "processed"
        if entrada.parent.name == "raw" and pasta_processed.exists():
            saida = pasta_processed / f"{entrada.stem}.csv"
        else:
            saida = entrada.with_suffix(".csv")

    with tempfile.TemporaryDirectory() as tmpdir:
        dbf_path = os.path.join(tmpdir, f"{entrada.stem}.dbf")
        datasus_dbc.decompress(str(entrada), dbf_path)
        table = dbfread.DBF(dbf_path, encoding="latin-1")
        df = pd.DataFrame(iter(table))

    df.to_csv(saida, index=False, sep=separador, encoding="utf-8-sig")
    print(f"Conversão concluída: {saida}")

    relatorio = analisar_tabela(df, max_categorias=max_categorias)
    print("\n" + relatorio)

    if salvar_resumo:
        resumo_path = saida.with_name(f"{saida.stem}_resumo.txt")
        resumo_path.write_text(relatorio, encoding="utf-8")
        print(f"\nResumo salvo em: {resumo_path}")

    return saida


def main() -> None:
    raiz_projeto = Path(__file__).resolve().parent.parent
    entrada_padrao = raiz_projeto / "data" / "raw" / "DNPI2025.dbc"
    parser = argparse.ArgumentParser(
        description="Converte arquivo .dbc (DATASUS) para .csv."
    )
    parser.add_argument(
        "entrada",
        nargs="?",
        default=str(entrada_padrao),
        help="Caminho do arquivo .dbc (padrão: data/raw/DNPI2025.dbc).",
    )
    parser.add_argument(
        "-o",
        "--saida",
        default=None,
        help=(
            "Caminho do arquivo .csv de saída "
            "(padrão: data/processed/<nome>.csv se a entrada estiver em data/raw/)."
        ),
    )
    parser.add_argument(
        "-s",
        "--sep",
        default=",",
        help="Separador do CSV (padrão: ','). Use ';' se preferir formato Excel PT-BR.",
    )
    parser.add_argument(
        "--max-categorias",
        type=int,
        default=20,
        help="Máximo de valores distintos para considerar uma coluna categórica (padrão: 20).",
    )
    parser.add_argument(
        "--sem-resumo",
        action="store_true",
        help="Não salva o arquivo *_resumo.txt (apenas exibe no terminal).",
    )
    args = parser.parse_args()

    entrada = Path(args.entrada)
    saida = Path(args.saida) if args.saida else None
    converter_dbc_para_csv(
        entrada,
        saida,
        separador=args.sep,
        max_categorias=args.max_categorias,
        salvar_resumo=not args.sem_resumo,
    )


if __name__ == "__main__":
    main()
