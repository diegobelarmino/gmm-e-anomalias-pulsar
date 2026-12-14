"""Figuras das duas partes: GMM (Iris) e detecção de anomalias (Pulsar)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

PALETA = "tab10"

APELIDOS_IRIS = {
    "sepal length (cm)": "comprimento sépala",
    "sepal width (cm)": "largura sépala",
    "petal length (cm)": "comprimento pétala",
    "petal width (cm)": "largura pétala",
}
APELIDOS_PULSAR = {
    "Mean of the integrated profile": "Média perfil",
    "Standard deviation of the integrated profile": "Desvio perfil",
    "Excess kurtosis of the integrated profile": "Curtose perfil",
    "Skewness of the integrated profile": "Assimetria perfil",
    "Mean of the DM-SNR curve": "Média DM-SNR",
    "Standard deviation of the DM-SNR curve": "Desvio DM-SNR",
    "Excess kurtosis of the DM-SNR curve": "Curtose DM-SNR",
    "Skewness of the DM-SNR curve": "Assimetria DM-SNR",
}


def _salvar(fig: plt.Figure, caminho: Path) -> Path:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return caminho


def gmm_confusao(tabela: pd.DataFrame, caminho: Path) -> Path:
    """Matriz de confusão do GMM alinhado (húngaro) contra as espécies reais."""
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    sns.heatmap(
        tabela,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar_kws={"label": "flores"},
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("GMM (k=3) alinhado × espécies reais")
    fig.tight_layout()
    return _salvar(fig, caminho)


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


def anomalias_confusao(tabela: pd.DataFrame, caminho: Path) -> Path:
    """Matriz de confusão do melhor modelo no ponto de operação."""
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    sns.heatmap(
        tabela,
        annot=True,
        fmt="d",
        cmap="Oranges",
        cbar_kws={"label": "sinais"},
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Isolation Forest no ponto de operação (contaminação = prevalência)")
    fig.tight_layout()
    return _salvar(fig, caminho)


def anomalias_scores(scores: np.ndarray, y_true: np.ndarray, caminho: Path, modelo: str) -> Path:
    """Distribuição do score de anomalia por classe (escala log no eixo y)."""
    tabela = pd.DataFrame(
        {"score": scores, "classe": ["pulsar" if v == 1 else "normal" for v in y_true]}
    )
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    sns.histplot(
        data=tabela,
        x="score",
        hue="classe",
        bins=60,
        stat="density",
        common_norm=False,
        alpha=0.45,
        ax=ax,
    )
    ax.set_yscale("log")
    ax.set_title(f"{modelo}: distribuição do score de anomalia por classe")
    ax.set_xlabel("score de anomalia (maior = mais anômalo)")
    ax.set_ylabel("densidade (log)")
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


def iris_eda(flores: pd.DataFrame, colunas: Sequence[str], caminho: Path) -> Path:
    """Boxplots padronizados e matriz de correlação das medidas do Iris (sem rótulos)."""
    dados = flores[list(colunas)].astype(float)
    padronizado = (dados - dados.mean()) / dados.std(ddof=0)
    padronizado = padronizado.rename(columns=APELIDOS_IRIS)
    fig, eixos = plt.subplots(1, 2, figsize=(13, 4.6))
    sns.boxplot(data=padronizado, orient="h", ax=eixos[0], color="#9ecae1", width=0.55)
    sns.stripplot(data=padronizado, orient="h", ax=eixos[0], color="#1f4e79", size=2.5, alpha=0.5)
    eixos[0].axvline(0, color="#555", linestyle=":", linewidth=0.8)
    eixos[0].set_title("Medidas padronizadas (z-score) — distribuição e caudas")
    eixos[0].set_xlabel("z-score")
    eixos[0].set_ylabel("")
    correlacao = dados.corr()
    correlacao.index = [APELIDOS_IRIS[c] for c in correlacao.index]
    correlacao.columns = [APELIDOS_IRIS[c] for c in correlacao.columns]
    sns.heatmap(
        correlacao,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        vmin=-1,
        vmax=1,
        square=True,
        ax=eixos[1],
        cbar_kws={"label": "Pearson"},
    )
    eixos[1].set_title("Correlação entre as quatro medidas")
    eixos[1].set_xlabel("")
    eixos[1].set_ylabel("")
    fig.suptitle("Iris — análise exploratória sem usar os rótulos")
    fig.tight_layout()
    return _salvar(fig, caminho)


def pulsar_distribuicoes(pulsar: pd.DataFrame, features: Sequence[str], caminho: Path) -> Path:
    """Histogramas das 8 features do Pulsar (contagem em escala log)."""
    fig, eixos = plt.subplots(2, 4, figsize=(15, 6.5))
    for ax, coluna in zip(eixos.flat, features, strict=True):
        valores = pulsar[coluna].to_numpy(dtype=float)
        baixo, alto = np.quantile(valores, [0.005, 0.995])
        recorte = np.clip(valores, baixo, alto)
        ax.hist(recorte, bins=55, color="#4c72b0", alpha=0.9, log=True)
        mediana = float(np.median(valores))
        ax.axvline(mediana, color="#d62728", linestyle="--", linewidth=1)
        ax.set_title(APELIDOS_PULSAR.get(coluna, coluna), fontsize=10)
        ax.set_ylabel("contagem (log)" if ax in eixos[:, 0] else "")
        ax.tick_params(labelsize=8)
    fig.suptitle(
        "Pulsar — distribuições das 8 features (corte visual 0,5%–99,5%; linha = mediana)",
        fontsize=13,
    )
    fig.tight_layout()
    return _salvar(fig, caminho)


def pulsar_correlacao(pulsar: pd.DataFrame, features: Sequence[str], caminho: Path) -> Path:
    """Mapa de calor da correlação de Pearson entre as 8 features do Pulsar."""
    correlacao = pulsar[list(features)].astype(float).corr()
    correlacao.index = [APELIDOS_PULSAR.get(c, c) for c in correlacao.index]
    correlacao.columns = [APELIDOS_PULSAR.get(c, c) for c in correlacao.columns]
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        correlacao,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        vmin=-1,
        vmax=1,
        square=True,
        ax=ax,
        annot_kws={"size": 8},
        cbar_kws={"label": "Pearson"},
    )
    ax.set_title("Pulsar — correlação entre as 8 features (sem usar target_class)")
    ax.tick_params(axis="y", rotation=0, labelsize=8)
    ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    return _salvar(fig, caminho)


def gmm_optuna(
    tabela_livre: pd.DataFrame,
    tabela_k3: pd.DataFrame,
    caminho: Path,
) -> Path:
    """Histórico do Optuna no estudo livre e BIC por covariância no estudo k=3."""
    fig, eixos = plt.subplots(1, 2, figsize=(13.5, 4.8))

    ax = eixos[0]
    sns.scatterplot(
        data=tabela_livre,
        x="trial",
        y="bic",
        hue="covariance_type",
        palette=PALETA,
        s=34,
        alpha=0.85,
        ax=ax,
    )
    ax.plot(
        tabela_livre["trial"],
        tabela_livre["melhor_ate_aqui"],
        color="#222",
        linewidth=1.4,
        linestyle="--",
        label="melhor até o trial",
    )
    melhor = tabela_livre.loc[tabela_livre["bic"].idxmin()]
    ax.scatter(
        [melhor["trial"]],
        [melhor["bic"]],
        marker="*",
        s=180,
        color="#d62728",
        zorder=5,
        label=f"melhor: BIC {melhor['bic']:.2f}",
    )
    ax.annotate(
        f"k={int(melhor['n_components'])}, {melhor['covariance_type']}",
        (melhor["trial"], melhor["bic"]),
        textcoords="offset points",
        xytext=(8, 10),
        fontsize=8,
        color="#d62728",
    )
    ax.set_title("Optuna — estudo livre (k=1..10), objetivo: minimizar BIC")
    ax.set_xlabel("trial")
    ax.set_ylabel("BIC (menor é melhor)")
    ax.legend(fontsize=7, frameon=False, loc="upper right")

    ax = eixos[1]
    ordem = sorted(str(c) for c in tabela_k3["covariance_type"].unique())
    sns.boxplot(
        data=tabela_k3,
        x="covariance_type",
        y="bic",
        order=ordem,
        ax=ax,
        color="#d9d9d9",
        width=0.55,
        showfliers=False,
    )
    sns.stripplot(
        data=tabela_k3,
        x="covariance_type",
        y="bic",
        hue="covariance_type",
        order=ordem,
        palette=PALETA,
        legend=False,
        ax=ax,
        size=4,
        alpha=0.7,
        jitter=0.18,
    )
    melhor3 = tabela_k3.loc[tabela_k3["bic"].idxmin()]
    ax.scatter(
        [ordem.index(str(melhor3["covariance_type"]))],
        [melhor3["bic"]],
        marker="*",
        s=180,
        color="#d62728",
        zorder=5,
    )
    ax.set_title("Optuna — k=3 fixo (domínio), BIC por covariância")
    ax.set_xlabel("tipo de covariância")
    ax.set_ylabel("BIC (menor é melhor)")
    fig.tight_layout()
    return _salvar(fig, caminho)


def anomalias_pca(
    coords: np.ndarray,
    variancia: np.ndarray,
    y_true: np.ndarray,
    scores_lof: np.ndarray,
    contaminacao: float,
    caminho: Path,
) -> Path:
    """PCA 2D do Pulsar: classes reais à esquerda, anomalias marcadas pelo LOF à direita."""
    limiar = float(np.quantile(scores_lof, 1 - contaminacao))
    anomalias = scores_lof >= limiar
    fig, eixos = plt.subplots(1, 2, figsize=(13.5, 5.4), sharex=True, sharey=True)

    ax = eixos[0]
    normais = y_true == 0
    pulsares = y_true == 1
    ax.scatter(
        coords[normais, 0],
        coords[normais, 1],
        s=5,
        alpha=0.25,
        color="#9aa0a6",
        linewidths=0,
        label=f"não-pulsar (n={int(normais.sum())})",
    )
    ax.scatter(
        coords[pulsares, 0],
        coords[pulsares, 1],
        s=7,
        alpha=0.75,
        color="#dd8452",
        linewidths=0,
        label=f"pulsar (n={int(pulsares.sum())})",
    )
    ax.set_title("Pulsar no plano principal — classes reais (só visualização)")
    ax.legend(fontsize=8, frameon=False, markerscale=2.5, loc="upper right")

    ax = eixos[1]
    ax.scatter(
        coords[~anomalias, 0],
        coords[~anomalias, 1],
        s=5,
        alpha=0.22,
        color="#9aa0a6",
        linewidths=0,
        label=f"normal pelo LOF (n={int((~anomalias).sum())})",
    )
    ax.scatter(
        coords[anomalias, 0],
        coords[anomalias, 1],
        s=8,
        alpha=0.8,
        color="#c44e52",
        linewidths=0,
        label=f"anomalia pelo LOF (n={int(anomalias.sum())})",
    )
    ax.set_title(f"Anomalias marcadas pelo LOF (contaminação = {contaminacao:.2%})")
    ax.legend(fontsize=8, frameon=False, markerscale=2.5, loc="upper right")

    for ax in eixos:
        ax.set_xlabel(f"PC1 ({variancia[0] * 100:.1f}% da variância)")
        ax.set_ylabel(f"PC2 ({variancia[1] * 100:.1f}% da variância)")
    fig.suptitle("Detecção de anomalias no Pulsar: onde estão os pulsares e o que o LOF marca")
    fig.tight_layout()
    return _salvar(fig, caminho)
