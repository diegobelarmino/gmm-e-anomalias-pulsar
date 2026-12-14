"""Datasets do desafio: Iris (flores, via scikit-learn) e Pulsar (CSV oficial)."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pandas as pd
from sklearn.datasets import load_iris

ALVO_PULSAR: Final = "target_class"
FEATURES_PULSAR: Final = (
    "Mean of the integrated profile",
    "Standard deviation of the integrated profile",
    "Excess kurtosis of the integrated profile",
    "Skewness of the integrated profile",
    "Mean of the DM-SNR curve",
    "Standard deviation of the DM-SNR curve",
    "Excess kurtosis of the DM-SNR curve",
    "Skewness of the DM-SNR curve",
)
COLUNAS_IRIS: Final = (
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
)


class SchemaError(ValueError):
    """O arquivo não corresponde ao schema do desafio."""


def iris() -> pd.DataFrame:
    """Dataset Iris como ``DataFrame``, com rótulo numérico e nome da espécie."""
    base = load_iris()
    df = pd.DataFrame(base.data, columns=list(COLUNAS_IRIS))
    df["target"] = base.target
    df["target_name"] = [base.target_names[indice] for indice in base.target]
    return df


def validar_pulsar(df: pd.DataFrame) -> pd.DataFrame:
    """Valida colunas, tipos, nulos e o domínio binário de ``target_class``."""
    faltando = [coluna for coluna in (*FEATURES_PULSAR, ALVO_PULSAR) if coluna not in df.columns]
    if faltando:
        raise SchemaError(f"Colunas ausentes: {', '.join(faltando)}.")
    convertido = df[[*FEATURES_PULSAR, ALVO_PULSAR]].copy()
    for coluna in FEATURES_PULSAR:
        convertido[coluna] = pd.to_numeric(convertido[coluna], errors="raise").astype(float)
    convertido[ALVO_PULSAR] = pd.to_numeric(convertido[ALVO_PULSAR], errors="raise").astype(int)

    if convertido.isna().any().any():
        colunas = ", ".join(convertido.columns[convertido.isna().any()].tolist())
        raise SchemaError(f"Valores ausentes em: {colunas}.")
    inesperados = sorted(set(convertido[ALVO_PULSAR]) - {0, 1})
    if inesperados:
        raise SchemaError(f"target_class fora de {{0, 1}}: {inesperados}.")
    if len(convertido) < 100:
        raise SchemaError("A base precisa de pelo menos 100 linhas.")
    if convertido[ALVO_PULSAR].nunique() < 2:
        raise SchemaError("target_class precisa das duas classes.")
    return convertido


def carregar_pulsar(caminho: str | Path = "data/pulsar.csv") -> pd.DataFrame:
    """Lê o CSV de pulsares e valida o schema."""
    arquivo = Path(caminho)
    if not arquivo.exists():
        raise FileNotFoundError(f"Dataset não encontrado: {arquivo}")
    return validar_pulsar(pd.read_csv(arquivo))


def matriz(df: pd.DataFrame, features: tuple[str, ...] | list[str]) -> pd.DataFrame:
    """Seleciona as features informadas, na ordem dada."""
    return df[list(features)]


def resumo_binario(df: pd.DataFrame) -> pd.DataFrame:
    """Contagem e proporção de cada classe de ``target_class``."""
    contagem = df[ALVO_PULSAR].value_counts().rename_axis(ALVO_PULSAR).reset_index(name="n")
    contagem["proporcao"] = contagem["n"] / len(df)
    return contagem.sort_values(ALVO_PULSAR).reset_index(drop=True)
