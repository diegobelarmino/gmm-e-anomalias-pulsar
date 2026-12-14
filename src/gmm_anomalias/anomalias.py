"""Detecção de anomalias: LOF, Isolation Forest e OneClassSVM com avaliação completa."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Final

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

MODELOS: Final = ("LOF", "IsolationForest", "OneClassSVM")


def pontuar(
    modelo: str,
    matriz: np.ndarray,
    semente: int = 42,
    n_neighbors: int = 20,
    contaminacao: float = 0.1,
) -> np.ndarray:
    """Score de anomalia (quanto maior, mais anômalo) para cada linha.

    - LOF: ``-negative_outlier_factor_`` (o LOF bruto é negativo para anomalias).
    - Isolation Forest: ``-score_samples``.
    - OneClassSVM: ``-decision_function``.
    """
    if modelo not in MODELOS:
        raise ValueError(f"Modelo inválido: {modelo!r}. Aceitos: {', '.join(MODELOS)}.")
    if modelo == "LOF":
        lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contaminacao)
        lof.fit(matriz)
        return -np.asarray(lof.negative_outlier_factor_, dtype=float)
    if modelo == "IsolationForest":
        floresta = IsolationForest(
            n_estimators=200, contamination=contaminacao, random_state=semente, n_jobs=-1
        )
        floresta.fit(matriz)
        return -np.asarray(floresta.score_samples(matriz), dtype=float)
    svm = OneClassSVM(nu=contaminacao, gamma="scale")
    svm.fit(matriz)
    return -np.asarray(svm.decision_function(matriz), dtype=float)


def limiar_de_contaminacao(scores: np.ndarray, contaminacao: float) -> float:
    """Score de corte que marca a fração ``contaminacao`` mais anômala."""
    if not 0 < contaminacao < 1:
        raise ValueError("contaminacao precisa estar entre 0 e 1.")
    return float(np.quantile(scores, 1 - contaminacao))


def melhor_f1(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Melhor F1 possível e o limiar correspondente."""
    precisao, recall, limiares = precision_recall_curve(y_true, scores)
    f1 = np.divide(
        2 * precisao * recall,
        precisao + recall,
        out=np.zeros_like(precisao),
        where=(precisao + recall) > 0,
    )
    indice = int(np.argmax(f1))
    limiar = float(limiares[indice]) if indice < len(limiares) else float(scores.max())
    return float(f1[indice]), limiar


def metricas(y_true: np.ndarray, scores: np.ndarray, contaminacao: float) -> dict[str, float]:
    """Métricas no ponto de operação (contaminação) + ROC-AUC, PR-AUC e melhor F1."""
    limiar = limiar_de_contaminacao(scores, contaminacao)
    predito = (scores >= limiar).astype(int)
    precisao, recall, f1, _ = precision_recall_fscore_support(
        y_true, predito, average="binary", zero_division=0
    )
    f1_maximo, _ = melhor_f1(y_true, scores)
    return {
        "contaminacao": float(contaminacao),
        "limiar": limiar,
        "precisao": float(precisao),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "melhor_f1": f1_maximo,
    }


def comparar_modelos(
    matriz: np.ndarray,
    y_true: np.ndarray,
    contaminacao: float | None = None,
    semente: int = 42,
    n_neighbors: int = 20,
) -> pd.DataFrame:
    """Roda os três modelos na base inteira e devolve uma linha de métricas para cada."""
    prevalencia = float(np.mean(y_true)) if contaminacao is None else float(contaminacao)
    linhas = []
    for modelo in MODELOS:
        scores = pontuar(
            modelo, matriz, semente=semente, n_neighbors=n_neighbors, contaminacao=prevalencia
        )
        linha = {"modelo": modelo}
        linha |= metricas(y_true, scores, prevalencia)
        linhas.append(linha)
    return pd.DataFrame(linhas).sort_values("roc_auc", ascending=False).reset_index(drop=True)


def varredura_contaminacao(
    y_true: np.ndarray,
    scores: np.ndarray,
    valores: Iterable[float] = (0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2),
) -> pd.DataFrame:
    """Precisão, recall e F1 em cada ponto de operação (sem refitar o modelo)."""
    linhas = []
    for contaminacao in valores:
        linha = {"contaminacao": float(contaminacao)}
        linha |= metricas(y_true, scores, float(contaminacao))
        linhas.append(linha)
    return pd.DataFrame(linhas)


def varredura_vizinhos(
    matriz: np.ndarray,
    y_true: np.ndarray,
    valores: Sequence[int] = (5, 10, 15, 20, 25, 30, 40, 50),
    semente: int = 42,
) -> pd.DataFrame:
    """ROC-AUC, PR-AUC e F1 do LOF para cada valor de ``n_neighbors``."""
    prevalencia = float(np.mean(y_true))
    linhas = []
    for n_neighbors in valores:
        scores = pontuar(
            "LOF", matriz, semente=semente, n_neighbors=int(n_neighbors), contaminacao=prevalencia
        )
        metrica = metricas(y_true, scores, prevalencia)
        linhas.append(
            {
                "n_neighbors": int(n_neighbors),
                "roc_auc": metrica["roc_auc"],
                "pr_auc": metrica["pr_auc"],
                "f1": metrica["f1"],
            }
        )
    return pd.DataFrame(linhas)


def perfil_anomalias(
    df: pd.DataFrame,
    features: Sequence[str],
    scores: np.ndarray,
    contaminacao: float,
) -> pd.DataFrame:
    """Desvio padronizado de cada feature nas anomalias em relação ao normal."""
    limiar = limiar_de_contaminacao(scores, contaminacao)
    anomalias = scores >= limiar
    linhas = []
    for coluna in features:
        valores = df[coluna].to_numpy(dtype=float)
        desvio = valores.std()
        media_normal = valores[~anomalias].mean()
        media_anomalia = valores[anomalias].mean()
        linhas.append(
            {
                "feature": coluna,
                "media_normal": float(media_normal),
                "media_anomalia": float(media_anomalia),
                "diferenca_padronizada": float((media_anomalia - media_normal) / desvio)
                if desvio
                else 0.0,
            }
        )
    return pd.DataFrame(linhas).sort_values("diferenca_padronizada", ascending=False)


def holdout(
    matriz: np.ndarray,
    y_true: np.ndarray,
    semente: int = 42,
    fracao_teste: float = 0.3,
    n_neighbors: int = 20,
) -> pd.DataFrame:
    """Treina em 70% e avalia em 30% (generalização fora da amostra).

    Escores de novidade: ``LOF(novelty=True)``, Isolation Forest e OneClassSVM.
    A contaminação usada no treino é a prevalência do conjunto de treino.
    """
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        matriz, y_true, test_size=fracao_teste, stratify=y_true, random_state=semente
    )
    contaminacao = float(np.mean(y_treino))
    linhas = []

    lof = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True, contamination=contaminacao).fit(
        X_treino
    )
    linhas.append(
        {"modelo": "LOF", "conjunto": "teste"}
        | metricas(y_teste, -lof.score_samples(X_teste), contaminacao)
    )

    floresta = IsolationForest(
        n_estimators=200, contamination=contaminacao, random_state=semente, n_jobs=-1
    ).fit(X_treino)
    linhas.append(
        {"modelo": "IsolationForest", "conjunto": "teste"}
        | metricas(y_teste, -floresta.score_samples(X_teste), contaminacao)
    )

    svm = OneClassSVM(nu=contaminacao, gamma="scale").fit(X_treino)
    linhas.append(
        {"modelo": "OneClassSVM", "conjunto": "teste"}
        | metricas(y_teste, -svm.decision_function(X_teste), contaminacao)
    )

    return pd.DataFrame(linhas).sort_values("roc_auc", ascending=False).reset_index(drop=True)


def matriz_confusao_anomalia(
    y_true: np.ndarray,
    scores: np.ndarray,
    contaminacao: float,
    nomes: tuple[str, str] = ("normal", "pulsar"),
) -> pd.DataFrame:
    """Matriz de confusão no ponto de operação (contaminação)."""
    limiar = limiar_de_contaminacao(scores, contaminacao)
    predito = (scores >= limiar).astype(int)
    matriz = confusion_matrix(y_true, predito, labels=[0, 1])
    return pd.DataFrame(
        matriz,
        index=[f"real: {nomes[0]} (0)", f"real: {nomes[1]} (1)"],
        columns=[f"previsto: {nomes[0]}", f"previsto: {nomes[1]}"],
    )


def baseline_supervisionado(
    matriz: np.ndarray,
    y_true: np.ndarray,
    semente: int = 42,
    fracao_teste: float = 0.3,
) -> pd.DataFrame:
    """Teto supervisionado: modelos que usam os rótulos no treino, no mesmo split do holdout.

    Serve de referência para saber o quanto o melhor método não supervisionado se
    aproxima do que seria possível se as anomalias fossem rotuladas.
    """
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        matriz, y_true, test_size=fracao_teste, stratify=y_true, random_state=semente
    )
    modelos = (
        ("Regressão logística", LogisticRegression(max_iter=1000)),
        ("HistGradientBoosting", HistGradientBoostingClassifier(random_state=semente)),
    )
    linhas = []
    for nome, modelo in modelos:
        modelo.fit(X_treino, y_treino)
        proba = modelo.predict_proba(X_teste)[:, 1]
        predito = proba >= 0.5
        precisao, recall, f1, _ = precision_recall_fscore_support(
            y_teste, predito, average="binary", zero_division=0
        )
        linhas.append(
            {
                "modelo": nome,
                "precisao": float(precisao),
                "recall": float(recall),
                "f1": float(f1),
                "roc_auc": float(roc_auc_score(y_teste, proba)),
                "pr_auc": float(average_precision_score(y_teste, proba)),
            }
        )
    return pd.DataFrame(linhas).sort_values("roc_auc", ascending=False).reset_index(drop=True)
