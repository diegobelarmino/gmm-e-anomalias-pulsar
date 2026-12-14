"""GMM: varredura de componentes e covariâncias, seleção por BIC/AIC e alinhamento de rótulos."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

COVARIANCIAS = ("full", "tied", "diag", "spherical")


def ajustar(
    matriz: np.ndarray,
    componentes: int,
    covariancia: str = "full",
    semente: int = 42,
) -> GaussianMixture:
    """Ajusta um GMM com ``componentes`` e o tipo de covariância escolhido."""
    if componentes < 1:
        raise ValueError("componentes precisa ser >= 1.")
    if covariancia not in COVARIANCIAS:
        raise ValueError(f"Covariância inválida: {covariancia!r}.")
    modelo = GaussianMixture(
        n_components=componentes,
        covariance_type=covariancia,
        random_state=semente,
        n_init=3,
    )
    return modelo.fit(matriz)


def varredura_gmm(
    matriz: np.ndarray,
    componentes: Iterable[int] = range(1, 11),
    covariancias: Sequence[str] = COVARIANCIAS,
    semente: int = 42,
) -> pd.DataFrame:
    """BIC e AIC para cada combinação de componentes e tipo de covariância.

    **Menor é melhor** nos dois critérios — o BIC penaliza mais parâmetros e é o
    mais conservador dos dois.
    """
    linhas = []
    for k in componentes:
        for covariancia in covariancias:
            modelo = ajustar(matriz, k, covariancia, semente)
            linhas.append(
                {
                    "componentes": int(k),
                    "covariancia": covariancia,
                    "bic": float(modelo.bic(matriz)),
                    "aic": float(modelo.aic(matriz)),
                    "convergiu": bool(modelo.converged_),
                }
            )
    return pd.DataFrame(linhas)


def melhor_por(tabela: pd.DataFrame, criterio: str = "bic") -> pd.Series:
    """Linha com o menor ``criterio`` (``"bic"`` ou ``"aic"``)."""
    if criterio not in {"bic", "aic"}:
        raise ValueError("criterio precisa ser 'bic' ou 'aic'.")
    return tabela.loc[tabela[criterio].idxmin()].copy()


def alinhar_rotulos(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Troca os números dos clusters pelos rótulos verdadeiros mais plausíveis.

    Com o mesmo número de classes e clusters, usa o algoritmo húngaro (otimiza a
    soma da matriz de confusão). Caso contrário, cada cluster recebe a classe
    majoritária.
    """
    verdadeiros = np.asarray(y_true)
    clusters = np.unique(y_pred)
    classes = np.unique(verdadeiros)
    mapa: dict[int, int] = {}
    if len(clusters) == len(classes):
        matriz_confusao = confusion_matrix(verdadeiros, y_pred, labels=classes)
        linhas, colunas = linear_sum_assignment(-matriz_confusao)
        for linha, coluna in zip(linhas, colunas, strict=True):
            mapa[int(clusters[coluna])] = int(classes[linha])
    else:
        for cluster in clusters:
            valores, contagens = np.unique(verdadeiros[y_pred == cluster], return_counts=True)
            mapa[int(cluster)] = int(valores[np.argmax(contagens)])
    return np.array([mapa[int(cluster)] for cluster in y_pred])


def avaliar(
    matriz: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray | None = None,
) -> dict[str, float]:
    """ARI, NMI, acurácia alinhada, silhueta e confiança das atribuições."""
    alinhado = alinhar_rotulos(y_true, y_pred)
    resultado = {
        "ari": float(adjusted_rand_score(y_true, y_pred)),
        "nmi": float(normalized_mutual_info_score(y_true, y_pred)),
        "acuracia_alinhada": float(accuracy_score(y_true, alinhado)),
        "silhueta": float(silhouette_score(matriz, y_pred)),
    }
    if proba is not None:
        confianca = proba.max(axis=1)
        resultado["confianca_media"] = float(confianca.mean())
        resultado["pct_confiaveis"] = float((confianca >= 0.9).mean() * 100)
    return resultado


def kmeans_baseline(
    matriz: np.ndarray, y_true: np.ndarray, k: int = 3, semente: int = 42
) -> dict[str, float]:
    """KMeans com o mesmo k, para comparar com o GMM."""
    modelo = KMeans(n_clusters=k, n_init=10, random_state=semente)
    rotulos = modelo.fit_predict(matriz)
    return avaliar(matriz, y_true, rotulos)


def matriz_confusao_alinhada(
    y_true: np.ndarray, y_pred: np.ndarray, nomes: Sequence[str]
) -> pd.DataFrame:
    """Matriz de confusão depois de alinhar os clusters aos rótulos (húngaro)."""
    alinhado = alinhar_rotulos(y_true, y_pred)
    rotulos = list(range(len(nomes)))
    matriz = confusion_matrix(y_true, alinhado, labels=rotulos)
    return pd.DataFrame(
        matriz,
        index=[f"real: {nome}" for nome in nomes],
        columns=[f"previsto: {nome}" for nome in nomes],
    )


def medias_componentes(
    modelo: GaussianMixture,
    media: np.ndarray,
    desvio: np.ndarray,
    colunas: Sequence[str],
) -> pd.DataFrame:
    """Médias dos componentes do GMM de volta às unidades originais."""
    originais = modelo.means_ * np.asarray(desvio) + np.asarray(media)
    return pd.DataFrame(
        originais,
        columns=list(colunas),
        index=[f"componente {indice}" for indice in range(1, originais.shape[0] + 1)],
    ).round(2)
