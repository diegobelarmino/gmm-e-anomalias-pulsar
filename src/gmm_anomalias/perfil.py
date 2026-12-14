"""Análise exploratória: qualidade, estatísticas descritivas e correlações."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def resumo_qualidade(df: pd.DataFrame) -> dict[str, int]:
    """Shape, valores ausentes, duplicatas e memória de um ``DataFrame``."""
    if df.empty:
        raise ValueError("DataFrame vazio.")
    return {
        "linhas": int(df.shape[0]),
        "colunas": int(df.shape[1]),
        "valores_ausentes": int(df.isna().sum().sum()),
        "duplicatas": int(df.duplicated().sum()),
        "memoria_kb": int(round(df.memory_usage(deep=True).sum() / 1024)),
    }


def tipos_colunas(df: pd.DataFrame) -> pd.DataFrame:
    """Tipo, não nulos e ausentes de cada coluna, na ordem original."""
    linhas = []
    for coluna in df.columns:
        linhas.append(
            {
                "coluna": str(coluna),
                "tipo": str(df[coluna].dtype),
                "nao_nulos": int(df[coluna].notna().sum()),
                "ausentes": int(df[coluna].isna().sum()),
            }
        )
    return pd.DataFrame(linhas)


def descritivas(df: pd.DataFrame, colunas: Sequence[str]) -> pd.DataFrame:
    """Estatísticas descritivas das colunas numéricas informadas."""
    faltando = [coluna for coluna in colunas if coluna not in df.columns]
    if faltando:
        raise ValueError(f"Colunas ausentes: {', '.join(faltando)}.")
    linhas = []
    for coluna in colunas:
        serie = pd.to_numeric(df[coluna], errors="raise").astype(float)
        linhas.append(
            {
                "variavel": coluna,
                "n": int(serie.count()),
                "media": float(serie.mean()),
                "desvio_padrao": float(serie.std()),
                "minimo": float(serie.min()),
                "q1": float(serie.quantile(0.25)),
                "mediana": float(serie.median()),
                "q3": float(serie.quantile(0.75)),
                "maximo": float(serie.max()),
                "assimetria": float(serie.skew()),
                "curtose": float(serie.kurt()),
            }
        )
    return pd.DataFrame(linhas)


def correlacoes(df: pd.DataFrame, colunas: Sequence[str]) -> pd.DataFrame:
    """Matriz de correlação de Pearson para as colunas informadas."""
    faltando = [coluna for coluna in colunas if coluna not in df.columns]
    if faltando:
        raise ValueError(f"Colunas ausentes: {', '.join(faltando)}.")
    dados = df[list(colunas)].apply(pd.to_numeric, errors="raise").astype(float)
    return dados.corr(method="pearson")


def pares_correlacao(matriz_corr: pd.DataFrame, top: int = 6) -> pd.DataFrame:
    """Os ``top`` pares com maior correlação absoluta, sem a diagonal."""
    if top < 1:
        raise ValueError("top precisa ser >= 1.")
    nomes = list(matriz_corr.columns)
    linhas = []
    for i, primeiro in enumerate(nomes):
        for segundo in nomes[i + 1 :]:
            valor = float(matriz_corr.loc[primeiro, segundo])
            linhas.append(
                {
                    "variavel_1": primeiro,
                    "variavel_2": segundo,
                    "correlacao": valor,
                    "absoluta": abs(valor),
                }
            )
    if not linhas:
        return pd.DataFrame(columns=["variavel_1", "variavel_2", "correlacao"])
    tabela = pd.DataFrame(linhas)
    return (
        tabela.sort_values("absoluta", ascending=False)
        .drop(columns=["absoluta"])
        .head(top)
        .reset_index(drop=True)
    )


def amplitude_relativa(df: pd.DataFrame, colunas: Sequence[str]) -> pd.Series:
    """Razão entre máximo e mínimo absoluto de cada coluna (diagnóstico de escala)."""
    razões = {}
    for coluna in colunas:
        valores = pd.to_numeric(df[coluna], errors="raise").astype(float).abs()
        mínimo = float(valores.min())
        razões[coluna] = float(valores.max() / mínimo) if mínimo > 0 else np.inf
    return pd.Series(razões, name="razao_max_min")
