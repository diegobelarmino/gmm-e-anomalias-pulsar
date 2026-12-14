"""Relatório em Markdown das duas partes do desafio."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True, slots=True)
class Insumos:
    # Parte 1 — GMM / Iris
    varredura_gmm: pd.DataFrame
    linha_bic: pd.Series
    linha_aic: pd.Series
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


def _fig(insumos: Insumos, chave: str, legenda: str, raiz: Path) -> str:
    caminho = insumos.figuras.get(chave)
    if not caminho:
        return ""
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
    comparativo_gmm = pd.DataFrame(
        [
            {"modelo": f"GMM (k={insumos.k_bic}, BIC)", **g},
            {"modelo": "GMM (k=3, domínio)", **g3},
            {"modelo": "KMeans (k=3)", **k},
        ]
    )
    top_varredura = insumos.varredura_gmm.sort_values("bic").head(8)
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
        f"O KMeans com o mesmo k fica em {_fmt(k['acuracia_alinhada'])} / {_fmt(k['ari'])}.",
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
        "### Dataset",
        "",
        "150 flores, 3 espécies (50 cada), 4 medidas em cm: comprimento e largura da sépala e "
        "da pétala. Os rótulos (`target_name`) são usados só na avaliação; o GMM é não "
        "supervisionado.",
        "",
        "### Método",
        "",
        "1. **Padronização** das 4 medidas (z-score).",
        "2. **Varredura** de k = 1..10 × 4 tipos de covariância (`full`, `tied`, `diag`, "
        "`spherical`), 40 modelos, com **BIC e AIC** — menor é melhor.",
        "3. **Escolha do modelo** pelo BIC (mais conservador). Como BIC e AIC discordam, os dois "
        "aparecem nas figuras.",
        "4. **Alinhamento** dos clusters aos rótulos pelo algoritmo húngaro (permutação que "
        "maximiza a concordância) e então acurácia, ARI, NMI e silhueta.",
        "5. **Comparação** com KMeans no mesmo k.",
        "",
        "### Seleção de modelo",
        "",
        "| Critério | k | Covariância | Valor |",
        "| --- | ---: | --- | ---: |",
        f"| BIC (escolhido) | {insumos.k_bic} | {insumos.linha_bic['covariancia']} | "
        f"{_fmt(insumos.linha_bic['bic'], 1)} |",
        f"| AIC | {insumos.k_aic} | {insumos.linha_aic['covariancia']} | "
        f"{_fmt(insumos.linha_aic['aic'], 1)} |",
        "",
        "Oito melhores combinações por BIC:",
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
        _fig(insumos, "gmm_pca", "PCA do Iris: clusters do GMM e espécies reais", raiz),
        "",
        _fig(insumos, "gmm_confianca", "Distribuição da confiança da atribuição", raiz),
        "",
        "## Parte 2 — Detecção de anomalias no Pulsar",
        "",
        "### Dataset",
        "",
        _tabela(insumos.resumo_binario, casas=4),
        "",
        "17.898 sinais com 8 estatísticas dos perfis integrado e DM-SNR. `target_class=1` são "
        "pulsares reais (a minoria, ~9%): no jargão do desafio, são as anomalias. A taxa é "
        "muito desbalanceada — por isso acurácia não serve como métrica.",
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
        "As features com maior diferença padronizada são as que mais separam pulsares de "
        "ruído — o mesmo tipo de leitura que um domínio de radioastronomia faria no "
        "perfil integrado e na curva DM-SNR.",
        "",
        "## Limitações",
        "",
        "- GMM assume componentes gaussianas; as espécies de Iris não são gaussianas e "
        "`versicolor`/`virginica` se sobrepõem — daí a fronteira borrada.",
        "- BIC/AIC escolhem complexidade; quando o critério discorda do domínio, a decisão é "
        "do especialista (aqui, k=3 é o número de espécies).",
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
