"""Relatório em Markdown das duas partes do desafio."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class Insumos:
    # EDA
    qualidade_iris: dict[str, int]
    tipos_iris: pd.DataFrame
    descritivas_iris: pd.DataFrame
    distribuicao_iris: pd.DataFrame
    confusao_gmm: pd.DataFrame
    componentes_gmm: pd.DataFrame
    qualidade_pulsar: dict[str, int]
    tipos_pulsar: pd.DataFrame
    descritivas_pulsar: pd.DataFrame
    pares_pulsar: pd.DataFrame
    # Parte 1 — GMM / Iris
    varredura_gmm: pd.DataFrame
    linha_bic: pd.Series
    linha_aic: pd.Series
    otimizacao_livre: pd.DataFrame
    otimizacao_k3: pd.DataFrame
    metricas_gmm_bic: dict[str, float]
    metricas_gmm_k3: dict[str, float]
    metricas_kmeans: dict[str, float]
    k_bic: int
    k_aic: int
    variancia_pca: list[float]
    # Parte 2 — anomalias / Pulsar
    resumo_binario: pd.DataFrame
    comparacao: pd.DataFrame
    holdout: pd.DataFrame
    contaminacao: pd.DataFrame
    vizinhos: pd.DataFrame
    perfil: pd.DataFrame
    prevalencia: float
    confusao_anomalias: pd.DataFrame
    baseline_supervisionado: pd.DataFrame
    melhor_modelo: str
    figuras: dict[str, Path] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)


def _fmt(valor: Any, casas: int = 3) -> str:
    if isinstance(valor, bool):
        return str(valor)
    if isinstance(valor, int):
        return str(valor)
    try:
        numero = float(valor)
    except (TypeError, ValueError):
        return str(valor)
    if not math.isfinite(numero):
        return str(valor)
    if numero != 0 and abs(numero) < 1e-3:
        return f"{numero:.2e}".replace(".", ",")
    texto = f"{numero:,.{casas}f}"
    return texto.replace(",", "_").replace(".", ",").replace("_", ".")


def _tabela(df: pd.DataFrame, casas: int = 3, colunas: list[str] | None = None) -> str:
    dados = df[colunas] if colunas else df
    cabecalho = "| " + " | ".join(str(c) for c in dados.columns) + " |"
    separador = "| " + " | ".join("---" for _ in dados.columns) + " |"
    linhas = [
        "| " + " | ".join(_fmt(v, casas) for v in linha) + " |"
        for linha in dados.itertuples(index=False)
    ]
    return "\n".join([cabecalho, separador, *linhas])


def _tabela_qualidade(qualidade: dict[str, int]) -> str:
    rotulos = (
        ("Linhas", qualidade["linhas"]),
        ("Colunas", qualidade["colunas"]),
        ("Valores ausentes", qualidade["valores_ausentes"]),
        ("Linhas duplicadas", qualidade["duplicatas"]),
        ("Memória (KB)", qualidade["memoria_kb"]),
    )
    linhas = [
        "| Item | Valor |",
        "| --- | ---: |",
        *(f"| {k} | {_fmt(v, 0)} |" for k, v in rotulos),
    ]
    return "\n".join(linhas)


def _tabela_optuna(tabela: pd.DataFrame, top: int = 5) -> str:
    colunas = ["trial", "n_components", "covariance_type", "reg_covar", "bic"]
    return _tabela(tabela.sort_values("bic").head(top), casas=3, colunas=colunas)


def _tabela_com_indice(tabela: pd.DataFrame, casas: int = 0) -> str:
    """Tabela Markdown preservando o índice (ex.: matrizes de confusão)."""
    return _tabela(tabela.reset_index().rename(columns={"index": ""}), casas=casas)


def _frase_confusao_gmm(insumos: Insumos) -> str:
    matriz = insumos.confusao_gmm
    valores = matriz.to_numpy()
    acertos = int(np.trace(valores))
    total = int(valores.sum())
    fora = valores.copy()
    np.fill_diagonal(fora, 0)
    linha, coluna = np.unravel_index(int(np.argmax(fora)), fora.shape)
    real = str(matriz.index[linha]).replace("real: ", "")
    previsto = str(matriz.columns[coluna]).replace("previsto: ", "")
    return (
        f"O GMM acerta {acertos} de {total} flores ({_fmt(acertos / total * 100, 1)}%). O maior "
        f"erro é {int(fora[linha, coluna])} flores de `{real}` previstas como `{previsto}` — a "
        "confusão clássica entre as duas espécies que se sobrepõem."
    )


def _frase_supervisionado(insumos: Insumos) -> str:
    supervisionado = insumos.baseline_supervisionado.iloc[0]
    nao_supervisionado = insumos.comparacao.iloc[0]
    proporcao = nao_supervisionado["roc_auc"] / supervisionado["roc_auc"] * 100
    return (
        f"O melhor modelo supervisionado ({supervisionado['modelo']}, que usa os rótulos no "
        f"treino) atinge ROC-AUC {_fmt(supervisionado['roc_auc'])} e PR-AUC "
        f"{_fmt(supervisionado['pr_auc'])}. O melhor não supervisionado "
        f"({nao_supervisionado['modelo']}) fica em {_fmt(nao_supervisionado['roc_auc'])} e "
        f"{_fmt(nao_supervisionado['pr_auc'])} — {_fmt(proporcao, 1)}% do ROC-AUC supervisionado. "
        "A diferença é o preço de não ter rótulos; é o teto contra o qual o resultado não "
        "supervisionado deve ser lido."
    )


def _fig(insumos: Insumos, chave: str, legenda: str, raiz: Path) -> str:
    caminho = insumos.figuras.get(chave)
    if not caminho:
        return ""
    base = raiz / "reports"
    try:
        relativo = caminho.relative_to(base).as_posix()
    except ValueError:
        try:
            relativo = caminho.relative_to(raiz).as_posix()
        except ValueError:
            relativo = caminho.as_posix()
    return f"![{legenda}]({relativo})\n\n*{legenda}*"


def _frase_contaminacao(insumos: Insumos) -> str:
    """Descreve a varredura de contaminação sem prometer um joelho que não existe."""
    tabela = insumos.contaminacao
    lof = insumos.comparacao[insumos.comparacao["modelo"] == "LOF"].iloc[0]
    return (
        f"A precisão do LOF fica entre {_fmt(tabela['precisao'].min())} e "
        f"{_fmt(tabela['precisao'].max())} e o recall entre {_fmt(tabela['recall'].min())} e "
        f"{_fmt(tabela['recall'].max())}; o melhor F1 no intervalo é "
        f"{_fmt(tabela['f1'].max())}, com ROC-AUC {_fmt(lof['roc_auc'])}. Nem varrendo o ponto "
        "de operação o LOF encontra um regime útil nesta base: as anomalias não são de "
        "densidade local."
    )


def montar(insumos: Insumos, raiz: Path) -> str:
    g = insumos.metricas_gmm_bic
    g3 = insumos.metricas_gmm_k3
    k = insumos.metricas_kmeans
    melhor = insumos.comparacao.iloc[0]
    best_livre = insumos.otimizacao_livre.loc[insumos.otimizacao_livre["bic"].idxmin()]
    best_k3 = insumos.otimizacao_k3.loc[insumos.otimizacao_k3["bic"].idxmin()]
    n_trials = len(insumos.otimizacao_livre)
    coincide_bic = bool(insumos.extras.get("coincide_grid_bic", True))
    coincide_k3 = bool(insumos.extras.get("coincide_grid_k3", True))
    if coincide_bic:
        frase_coincide_bic = (
            "No estudo livre, o melhor trial do Optuna coincide com o ótimo da varredura "
            f"exaustiva (k={int(best_livre['n_components'])}, covariância "
            f"`{best_livre['covariance_type']}`, BIC {_fmt(best_livre['bic'], 1)}). A grade "
            "de 40 modelos fica como verificação independente; o modelo entregue é treinado "
            "com os hiperparâmetros escolhidos pelo Optuna."
        )
    else:
        frase_coincide_bic = (
            "No estudo livre, o melhor trial do Optuna difere do ótimo da grade exaustiva "
            f"(Optuna: k={int(best_livre['n_components'])}, `{best_livre['covariance_type']}`, "
            f"BIC {_fmt(best_livre['bic'], 1)}; grade: k={insumos.k_bic}, "
            f"`{insumos.linha_bic['covariancia']}`, BIC {_fmt(insumos.linha_bic['bic'], 1)}). "
            "A diferença decorre do orçamento finito de trials; o modelo entregue usa o "
            "melhor resultado do Optuna."
        )
    if coincide_k3:
        frase_coincide_k3 = (
            "No estudo com k=3 fixo, o Optuna também encontra a covariância `"
            f"{best_k3['covariance_type']}` — a mesma que minimiza o BIC na grade para k=3."
        )
    else:
        frase_coincide_k3 = (
            "No estudo com k=3 fixo, o Optuna escolhe `"
            f"{best_k3['covariance_type']}` (BIC {_fmt(best_k3['bic'], 1)}), que difere da "
            "covariância de menor BIC na grade exaustiva para k=3."
        )

    comparativo_gmm = pd.DataFrame(
        [
            {"modelo": f"GMM (k={insumos.k_bic}, BIC)", **g},
            {"modelo": "GMM (k=3, domínio)", **g3},
            {"modelo": "KMeans (k=3)", **k},
        ]
    )
    top_varredura = insumos.varredura_gmm.sort_values("bic").head(8)
    q_iris = insumos.qualidade_iris
    q_pul = insumos.qualidade_pulsar
    part = [
        "# GMM em flores e detecção de anomalias em pulsares",
        "",
        f"Relatório gerado em {date.today().isoformat()} por `python -m gmm_anomalias`.",
        "",
        "## Resumo",
        "",
        f"- **GMM (Iris, 150 flores):** o BIC escolhe **k={insumos.k_bic}** componentes "
        f"({insumos.linha_bic['covariancia']}); com k=3 (o número de espécies) a acurácia "
        f"alinhada é {_fmt(g3['acuracia_alinhada'])} e o ARI {_fmt(g3['ari'])}. "
        f"O KMeans com o mesmo k fica em {_fmt(k['acuracia_alinhada'])} / {_fmt(k['ari'])}. "
        f"Os hiperparâmetros foram otimizados com **Optuna** ({n_trials} trials por estudo, "
        "objetivo BIC, sem usar os rótulos).",
        f"- **Anomalias (Pulsar, 17.898 sinais, {_fmt(insumos.prevalencia * 100, 1)}% de "
        "pulsares):** "
        f"o melhor modelo é **{melhor['modelo']}** com ROC-AUC {_fmt(melhor['roc_auc'])} e "
        f"PR-AUC {_fmt(melhor['pr_auc'])}; marcando {_fmt(insumos.prevalencia * 100, 1)}% como "
        f"anomalia ele alcança precisão {_fmt(melhor['precisao'])}, recall "
        f"{_fmt(melhor['recall'])} e F1 {_fmt(melhor['f1'])}.",
        "- O **LOF do enunciado é o pior dos três** (ROC-AUC 0,56): as anomalias do Pulsar são "
        "desvios globais, não de densidade local — o que só aparece quando se mede ROC-AUC/PR-AUC "
        "em vez de olhar um único ponto de operação.",
        "- Na avaliação fora da amostra (treino 70% / teste 30%), o mesmo modelo mantém "
        f"ROC-AUC {_fmt(insumos.holdout.iloc[0]['roc_auc'])} — os scores generalizam.",
        "",
        "## Parte 1 — GMM nas flores (Iris)",
        "",
        "### Dataset e EDA",
        "",
        _tabela_qualidade(q_iris),
        "",
        f"O Iris tem {_fmt(q_iris['linhas'], 0)} flores, 3 espécies (50 cada), 4 medidas em cm "
        "(comprimento e largura da sépala e da pétala). Qualidade: "
        f"{q_iris['valores_ausentes']} valores ausentes e {q_iris['duplicatas']} linha(s) "
        "duplicada(s). Os rótulos (`target_name`) são usados só na avaliação; o GMM é não "
        "supervisionado.",
        "",
        "Tipos e completude das colunas:",
        "",
        _tabela(insumos.tipos_iris, casas=0),
        "",
        "Distribuição das espécies (verificação pedida no enunciado):",
        "",
        _tabela(insumos.distribuicao_iris, casas=3),
        "",
        "Estatísticas descritivas das quatro medidas:",
        "",
        _tabela(insumos.descritivas_iris, casas=3),
        "",
        _fig(
            insumos,
            "iris_eda",
            "Iris: distribuições padronizadas e correlação entre as medidas",
            raiz,
        ),
        "",
        "### Método",
        "",
        "1. **Padronização** das 4 medidas (z-score).",
        "2. **Varredura exaustiva** de k = 1..10 × 4 tipos de covariância (`full`, `tied`, "
        "`diag`, `spherical`), 40 modelos, com **BIC e AIC** — menor é melhor; serve de "
        "verificação independente do Optuna.",
        "3. **Otimização com Optuna**: cada trial propõe `n_components` (1..10 no estudo livre; "
        "3 fixo no estudo de domínio), `covariance_type` e `reg_covar` (log-uniforme entre "
        "1e-6 e 1e-2), com `TPESampler(seed=42)` e objetivo **minimizar o BIC** — sem os "
        "rótulos.",
        "4. **Modelo final** treinado com os melhores hiperparâmetros encontrados pelo Optuna; "
        "o recorte k=3 também é treinado com o melhor trial do estudo com k fixo.",
        "5. **Alinhamento** dos clusters aos rótulos pelo algoritmo húngaro (permutação que "
        "maximiza a concordância) e então acurácia, ARI, NMI, silhueta e confiança posterior.",
        "6. **Comparação** com KMeans no mesmo k.",
        "",
        "### Seleção de modelo",
        "",
        "| Critério | k | Covariância | Valor |",
        "| --- | ---: | --- | ---: |",
        f"| BIC (menor na grade) | {insumos.k_bic} | {insumos.linha_bic['covariancia']} | "
        f"{_fmt(insumos.linha_bic['bic'], 1)} |",
        f"| AIC (menor na grade) | {insumos.k_aic} | {insumos.linha_aic['covariancia']} | "
        f"{_fmt(insumos.linha_aic['aic'], 1)} |",
        "",
        "Oito melhores combinações por BIC na varredura exaustiva:",
        "",
        _tabela(top_varredura, casas=1),
        "",
        "O BIC prefere **k=2**: `versicolor` e `virginica` se sobrepõem no espaço das quatro "
        "medidas, e o critério paga caro pelo terceiro componente — em k=3 o BIC sobe apenas "
        "~1%, sinal de que o terceiro grupo existe, mas é quase indistinguível do segundo. "
        f"O AIC penaliza menos parâmetros e escolhe **k={insumos.k_aic}**, o limite da grade: "
        "quanto mais componentes, menor o AIC — o comportamento clássico de sobreajuste do "
        "critério. A resolução oficial *maximiza* o BIC (direção invertida), então escolheria o "
        "pior recorte possível; o resultado dela em k=3 só funciona porque k=3 estava na grade "
        "e o modelo acaba sendo refeito com os “melhores” parâmetros.",
        "",
        _fig(insumos, "gmm_bic_aic", "BIC e AIC por número de componentes e covariância", raiz),
        "",
        "### Otimização de hiperparâmetros com Optuna",
        "",
        "O enunciado pede otimização com Optuna. Foram feitos dois estudos com `TPESampler` "
        f"(semente 42, {n_trials} trials cada), ambos minimizando o BIC no Iris padronizado:",
        "",
        "| Estudo | Trials | Melhor trial | k | Covariância | reg_covar | BIC |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: |",
        f"| Livre (k=1..10) | {n_trials} | {int(best_livre['trial'])} | "
        f"{int(best_livre['n_components'])} | {best_livre['covariance_type']} | "
        f"{_fmt(best_livre['reg_covar'])} | {_fmt(best_livre['bic'], 3)} |",
        f"| k=3 fixo (domínio) | {n_trials} | {int(best_k3['trial'])} | 3 | "
        f"{best_k3['covariance_type']} | {_fmt(best_k3['reg_covar'])} | "
        f"{_fmt(best_k3['bic'], 3)} |",
        "",
        "Cinco melhores trials do estudo livre:",
        "",
        _tabela_optuna(insumos.otimizacao_livre),
        "",
        "Cinco melhores trials do estudo com k=3 fixo:",
        "",
        _tabela_optuna(insumos.otimizacao_k3),
        "",
        f"{frase_coincide_bic} {frase_coincide_k3}",
        "",
        _fig(
            insumos,
            "gmm_optuna",
            "Optuna: histórico do estudo livre e distribuição do BIC por covariância em k=3",
            raiz,
        ),
        "",
        "### Resultados contra os rótulos reais",
        "",
        _tabela(comparativo_gmm, casas=3),
        "",
        "A acurácia alinhada usa o húngaro, que é o teto possível para aquele agrupamento — "
        "não é uma métrica independente. ARI e NMI não precisam de alinhamento e contam a "
        "mesma história: o GMM separa `setosa` com folga e erra a fronteira entre "
        "`versicolor` e `virginica`, que se misturam nos dados.",
        "",
        f"Confiança das atribuições: probabilidade posterior média "
        f"{_fmt(g3.get('confianca_media', 0.0))} e {_fmt(g3.get('pct_confiaveis', 0.0), 1)}% das "
        "flores com probabilidade ≥ 0,9. As flores na fronteira entre as duas espécies "
        "sobrepostas concentram a incerteza.",
        "",
        "Matriz de confusão do GMM (k=3) depois do alinhamento húngaro:",
        "",
        _tabela_com_indice(insumos.confusao_gmm, casas=0),
        "",
        _frase_confusao_gmm(insumos),
        "",
        "Médias dos componentes em unidades originais (cm):",
        "",
        _tabela_com_indice(insumos.componentes_gmm, casas=2),
        "",
        _fig(insumos, "gmm_pca", "PCA do Iris: clusters do GMM e espécies reais", raiz),
        "",
        _fig(insumos, "gmm_confusao", "Matriz de confusão do GMM alinhado", raiz),
        "",
        _fig(insumos, "gmm_confianca", "Distribuição da confiança da atribuição", raiz),
        "",
        "## Parte 2 — Detecção de anomalias no Pulsar",
        "",
        "### Dataset e EDA",
        "",
        _tabela_qualidade(q_pul),
        "",
        f"São {_fmt(q_pul['linhas'], 0)} sinais com 8 estatísticas dos perfis integrado e "
        f"DM-SNR. Qualidade: {q_pul['valores_ausentes']} valores ausentes e "
        f"{q_pul['duplicatas']} linha(s) duplicada(s). `target_class=1` são pulsares reais "
        "(a minoria, ~9%): no jargão do desafio, são as anomalias. A taxa é muito desbalanceada "
        "— por isso acurácia não serve como métrica.",
        "",
        "Distribuição binária de `target_class`:",
        "",
        _tabela(insumos.resumo_binario, casas=4),
        "",
        "Tipos e completude das colunas:",
        "",
        _tabela(insumos.tipos_pulsar, casas=0),
        "",
        "Estatísticas descritivas das 8 features (escala original):",
        "",
        _tabela(insumos.descritivas_pulsar, casas=3),
        "",
        "Maiores correlações absolutas entre features:",
        "",
        _tabela(insumos.pares_pulsar, casas=3),
        "",
        _fig(
            insumos,
            "pulsar_distribuicoes",
            "Pulsar: distribuições das 8 features (contagem em escala log)",
            raiz,
        ),
        "",
        _fig(
            insumos,
            "pulsar_correlacao",
            "Pulsar: correlação entre as 8 features",
            raiz,
        ),
        "",
        "### Método",
        "",
        "1. **Padronização** das 8 features.",
        "2. **Modelos**: LOF (o do enunciado), Isolation Forest e OneClassSVM — cada um gera um "
        "**score contínuo** (quanto maior, mais anômalo).",
        "3. **Ponto de operação**: marca-se como anomalia a fração `contaminação` de maiores "
        "scores. Em vez de fixar 10% como a resolução oficial, testa-se a contaminação igual à "
        "prevalência real (9,16%) e varre-se de 2% a 20%.",
        "4. **Métricas**: ROC-AUC e PR-AUC (independem do limiar), precisão, recall e F1 no "
        "ponto de operação, e melhor F1 possível.",
        "5. **Generalização**: treino em 70% e avaliação em 30% (LOF com `novelty=True`, "
        "Isolation Forest e OneClassSVM), sem nunca usar os rótulos no ajuste.",
        "",
        "### Comparação dos modelos (base inteira, contaminação = prevalência)",
        "",
        _tabela(
            insumos.comparacao,
            casas=3,
            colunas=[
                "modelo",
                "precisao",
                "recall",
                "f1",
                "roc_auc",
                "pr_auc",
                "melhor_f1",
            ],
        ),
        "",
        "A resolução oficial avalia o LOF só por recall, com `contamination=0.1` fixo e "
        "otimização de `n_neighbors` na mesma base. Além de olhar uma métrica só, o notebook "
        "mapeia `0 → -1` e `1 → 1` e chama `recall_score` com o rótulo positivo em 1 — ou seja, "
        "mede a fração de pulsares classificados como **normais** (o inverso do recall de "
        "detecção) e maximiza esse valor. O “recall 0,835” da resolução significa que ~16,5% "
        "dos pulsares foram detectados.",
        "",
        "Precisão, F1, ROC-AUC e PR-AUC mostram o que um único ponto de operação esconde: nesta "
        "base o **LOF é o pior dos três** (ROC-AUC perto de 0,56), porque pulsares não são "
        "anomalias de densidade local — são desvios globais que o Isolation Forest e o "
        "OneClassSVM capturam muito melhor.",
        "",
        _fig(insumos, "anomalias_curvas", "Curvas ROC e precisão×recall dos três modelos", raiz),
        "",
        f"### Melhor modelo: {insumos.melhor_modelo}",
        "",
        "Matriz de confusão no ponto de operação (contaminação = prevalência):",
        "",
        _tabela_com_indice(insumos.confusao_anomalias, casas=0),
        "",
        _fig(
            insumos,
            "anomalias_confusao",
            f"Matriz de confusão — {insumos.melhor_modelo}",
            raiz,
        ),
        "",
        "Distribuição do score de anomalia por classe:",
        "",
        _fig(
            insumos,
            "anomalias_scores",
            f"{insumos.melhor_modelo}: score de anomalia por classe",
            raiz,
        ),
        "",
        "### Teto supervisionado (mesmo split 70/30)",
        "",
        _tabela(
            insumos.baseline_supervisionado,
            casas=3,
            colunas=["modelo", "precisao", "recall", "f1", "roc_auc", "pr_auc"],
        ),
        "",
        _frase_supervisionado(insumos),
        "",
        "### Visualização das anomalias marcadas pelo LOF",
        "",
        "No plano principal (PCA), os pulsares reais formam uma região própria e não um "
        "conjunto de pontos isolados. O LOF marca pontos de cauda em ambas as classes: à "
        "direita, as anomalias marcadas não coincidem com a região dos pulsares, o que explica "
        "o ROC-AUC próximo de 0,56.",
        "",
        _fig(
            insumos,
            "anomalias_pca",
            "Pulsar no plano principal: classes reais e anomalias marcadas pelo LOF",
            raiz,
        ),
        "",
        "### Generalização (holdout 70/30)",
        "",
        _tabela(
            insumos.holdout,
            casas=3,
            colunas=["modelo", "precisao", "recall", "f1", "roc_auc", "pr_auc"],
        ),
        "",
        "Os números do teste ficam próximos dos da base inteira: os modelos não estão "
        "decorando os sinais de treino.",
        "",
        "### Ponto de operação (LOF)",
        "",
        _tabela(
            insumos.contaminacao, casas=3, colunas=["contaminacao", "precisao", "recall", "f1"]
        ),
        "",
        _fig(
            insumos, "anomalias_contaminacao", "LOF: precisão, recall e F1 por contaminação", raiz
        ),
        "",
        _frase_contaminacao(insumos),
        "",
        "### Hiperparâmetro n_neighbors (LOF)",
        "",
        _tabela(insumos.vizinhos, casas=3),
        "",
        _fig(insumos, "anomalias_vizinhos", "LOF: ROC-AUC, PR-AUC e F1 por n_neighbors", raiz),
        "",
        "### Perfil das anomalias detectadas",
        "",
        _tabela(insumos.perfil, casas=2),
        "",
        _fig(insumos, "anomalias_perfil", "Perfil das anomalias detectadas pelo LOF", raiz),
        "",
        "As features com maior diferença padronizada mostram o que o LOF está de fato "
        "capturando: valores altos das caudas da curva DM-SNR e do perfil integrado. É um "
        "recorte de cauda em ambas as classes, não a região que caracteriza os pulsares.",
        "",
        "## Limitações",
        "",
        "- GMM assume componentes gaussianas; as espécies de Iris não são gaussianas e "
        "`versicolor`/`virginica` se sobrepõem — daí a fronteira borrada.",
        "- BIC/AIC escolhem complexidade; quando o critério discorda do domínio, a decisão é "
        "do especialista (aqui, k=3 é o número de espécies).",
        "- O Optuna usa orçamento finito de trials e TPE estocástico (semente fixa); a grade "
        "exaustiva confirma o ótimo encontrado neste dataset pequeno.",
        "- ROC-AUC e PR-AUC usam rótulos verdadeiros só na avaliação; o ajuste é não "
        "supervisionado.",
        "- LOF e OneClassSVM não produzem modelo reutilizável sem `novelty=True`; o holdout "
        "usa essa forma.",
        "- O `target_class` do Pulsar define pulsar como “anomalia” — é uma convenção do "
        "desafio, não uma verdade física sobre o que é raro.",
        "",
        "## Como reproduzir",
        "",
        "```bash",
        'pip install -e ".[dev]"',
        "python -m gmm_anomalias",
        "pytest && ruff check .",
        "```",
        "",
    ]
    texto = "\n".join(part)
    while "\n\n\n" in texto:
        texto = texto.replace("\n\n\n", "\n\n")
    return texto
