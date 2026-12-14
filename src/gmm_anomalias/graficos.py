"""Figuras das duas partes: GMM (Iris) e detecção de anomalias (Pulsar)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

PALETA = "tab10"


def _salvar(fig: plt.Figure, caminho: Path) -> Path:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return caminho


def gmm_bic_aic(tabela: pd.DataFrame, k_bic: int, k_aic: int, caminho: Path) -> Path:
    """BIC e AIC por número de componentes, uma linha por tipo de covariância."""
    fig, eixos = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, criterio, escolhido in (
        (eixos[0], "bic", k_bic),
        (eixos[1], "aic", k_aic),
    ):
        sns.lineplot(
            data=tabela,
            x="componentes",
            y=criterio,
            hue="covariancia",
            marker="o",
            ax=ax,
        )
        ax.axvline(escolhido, color="#d62728", linestyle="--", linewidth=1)
        ax.text(
            escolhido,
            ax.get_ylim()[1] * 0.95,
            f" melhor k={escolhido}",
            color="#d62728",
            fontsize=8,
            va="top",
        )
        ax.set_title(f"{criterio.upper()} por número de componentes (menor é melhor)")
        ax.set_xlabel("componentes")
        ax.set_ylabel(criterio.upper())
        ax.legend(title="covariância", fontsize=8, frameon=False)
    fig.tight_layout()
    return _salvar(fig, caminho)


def gmm_pca(
    coords: np.ndarray,
    variancia: np.ndarray,
    rotulos_gmm: np.ndarray,
    rotulos_reais: np.ndarray,
    nomes_reais: np.ndarray,
    caminho: Path,
) -> Path:
    """Projeção PCA 2D colorida pelos clusters do GMM e pelas espécies reais."""
    fig, eixos = plt.subplots(1, 2, figsize=(13, 5.2), sharex=True, sharey=True)
    for ax, rotulos, titulo in (
        (eixos[0], rotulos_gmm, "Clusters do GMM"),
        (eixos[1], nomes_reais, "Espécies reais"),
    ):
        tabela = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1], "grupo": rotulos})
        sns.scatterplot(
            data=tabela,
            x="PC1",
            y="PC2",
            hue="grupo",
            palette=PALETA,
            s=36,
            alpha=0.85,
            linewidth=0,
            ax=ax,
        )
        ax.set_title(titulo)
        ax.legend(fontsize=8, frameon=False, title="")
    eixos[0].set_xlabel(f"PC1 ({variancia[0] * 100:.1f}% da variância)")
    eixos[0].set_ylabel(f"PC2 ({variancia[1] * 100:.1f}% da variância)")
    eixos[1].set_xlabel(f"PC1 ({variancia[0] * 100:.1f}% da variância)")
    fig.suptitle("Iris no plano principal: GMM vs. rótulos verdadeiros")
    fig.tight_layout()
    return _salvar(fig, caminho)


def gmm_confianca(probabilidade_maxima: np.ndarray, caminho: Path) -> Path:
    """Histograma da probabilidade posterior máxima de cada flor."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sns.histplot(probabilidade_maxima, bins=30, color="#4c72b0", ax=ax)
    ax.axvline(0.9, color="#d62728", linestyle="--", linewidth=1)
    abaixo = float((probabilidade_maxima < 0.9).mean() * 100)
    ax.set_title(f"Confiança da atribuição no GMM — {abaixo:.1f}% das flores abaixo de 0,9")
    ax.set_xlabel("probabilidade posterior máxima")
    ax.set_ylabel("flores")
    fig.tight_layout()
    return _salvar(fig, caminho)


def anomalias_curvas(
    scores_por_modelo: dict[str, np.ndarray],
    y_true: np.ndarray,
    caminho: Path,
) -> Path:
    """Curvas ROC e precisão-recall dos três modelos."""
    fig, eixos = plt.subplots(1, 2, figsize=(13, 5))
    for nome, scores in scores_por_modelo.items():
        fpr, tpr, _ = roc_curve(y_true, scores)
        eixos[0].plot(fpr, tpr, label=nome, linewidth=1.6)
        precisao, recall, _ = precision_recall_curve(y_true, scores)
        eixos[1].plot(recall, precisao, label=nome, linewidth=1.6)
    eixos[0].plot([0, 1], [0, 1], linestyle=":", color="#888", linewidth=1)
    eixos[0].set_title("ROC")
    eixos[0].set_xlabel("taxa de falsos positivos")
    eixos[0].set_ylabel("recall")
    eixos[0].legend(fontsize=8, frameon=False)
    prevalencia = float(np.mean(y_true))
    eixos[1].axhline(prevalencia, linestyle=":", color="#888", linewidth=1)
    eixos[1].text(0.02, prevalencia, " prevalência (0,092)", fontsize=8, va="bottom")
    eixos[1].set_title("Precisão × recall (PR)")
    eixos[1].set_xlabel("recall")
    eixos[1].set_ylabel("precisão")
    fig.tight_layout()
    return _salvar(fig, caminho)


def anomalias_contaminacao(tabela: pd.DataFrame, prevalencia: float, caminho: Path) -> Path:
    """Precisão, recall e F1 ao longo do ponto de operação (contaminação)."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for metrica, cor in (("precisao", "#4c72b0"), ("recall", "#55a868"), ("f1", "#dd8452")):
        ax.plot(tabela["contaminacao"], tabela[metrica], marker="o", label=metrica, color=cor)
    ax.axvline(prevalencia, color="#d62728", linestyle="--", linewidth=1)
    ax.text(prevalencia, 0.05, f" prevalência = {prevalencia:.3f}", color="#d62728", fontsize=8)
    ax.set_title("LOF: métricas conforme a fração marcada como anomalia")
    ax.set_xlabel("fração marcada como anomalia (contaminação)")
    ax.set_ylabel("métrica")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False)
    fig.tight_layout()
    return _salvar(fig, caminho)


def anomalias_vizinhos(tabela: pd.DataFrame, caminho: Path) -> Path:
    """ROC-AUC, PR-AUC e F1 do LOF conforme n_neighbors."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for metrica, cor in (("roc_auc", "#4c72b0"), ("pr_auc", "#8172b2"), ("f1", "#dd8452")):
        ax.plot(tabela["n_neighbors"], tabela[metrica], marker="o", label=metrica, color=cor)
    ax.set_title("LOF: sensibilidade ao número de vizinhos")
    ax.set_xlabel("n_neighbors")
    ax.set_ylabel("métrica")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False)
    fig.tight_layout()
    return _salvar(fig, caminho)


def anomalias_perfil(tabela: pd.DataFrame, caminho: Path) -> Path:
    """Diferença padronizada das features entre anomalias detectadas e o resto."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ordem = tabela.sort_values("diferenca_padronizada")
    cores = ["#4c72b0" if valor < 0 else "#dd8452" for valor in ordem["diferenca_padronizada"]]
    ax.barh(ordem["feature"], ordem["diferenca_padronizada"], color=cores)
    ax.axvline(0, color="#333", linewidth=0.8)
    ax.set_title("Perfil das anomalias detectadas pelo LOF (desvio padronizado)")
    ax.set_xlabel("média das anomalias − média do resto (em desvios-padrão)")
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    return _salvar(fig, caminho)
