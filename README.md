# GMM em flores e detecção de anomalias em pulsares

[![CI](https://github.com/diegobelarmino/gmm-e-anomalias-pulsar/actions/workflows/ci.yml/badge.svg)](https://github.com/diegobelarmino/gmm-e-anomalias-pulsar/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

As duas partes do desafio em uma pipeline só: **GMM para clusterizar flores (Iris)** com seleção
por BIC/AIC, e **detecção de anomalias no dataset Pulsar** comparando LOF, Isolation Forest e
OneClassSVM com ROC-AUC, PR-AUC, precisão, recall, F1 e avaliação fora da amostra.

Desafio "Algoritmos Não Supervisionados — Tópicos Complementares" da formação de Machine Learning
da [Rocketseat](https://app.rocketseat.com.br/projects/desenvolvimento-de-ia-algoritmo-nao-supervisionados-topicos-complementares).
Auditoria da resolução oficial, com evidências, em
[`docs/auditoria-oficial.md`](docs/auditoria-oficial.md).

## O achado principal

**GMM.** O BIC escolhe **k=2** — `versicolor` e `virginica` se sobrepõem no espaço das quatro
medidas. Como o domínio tem 3 espécies, o recorte em k=3 também é reportado:

| Modelo | k | ARI | Acurácia alinhada | Silhueta |
| --- | ---: | ---: | ---: | ---: |
| GMM (BIC) | 2 | 0,568 | 0,667 | 0,582 |
| **GMM (domínio)** | **3** | **0,904** | **0,967** | 0,374 |
| KMeans | 3 | 0,620 | 0,833 | 0,460 |

**Anomalias.** O LOF do enunciado é o **pior** dos três modelos:

| Modelo | Precisão | Recall | F1 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Isolation Forest** | **0,654** | **0,654** | **0,654** | **0,930** | **0,685** |
| OneClassSVM | 0,397 | 0,397 | 0,397 | 0,842 | 0,317 |
| LOF | 0,151 | 0,151 | 0,151 | 0,561 | 0,124 |

No ponto de operação igual à prevalência (9,16%), precisão = recall por construção. O LOF fica
perto de aleatório (0,56) porque pulsares **não são anomalias de densidade local** — são desvios
globais, que o Isolation Forest captura. Em holdout 70/30 o Isolation Forest mantém ROC-AUC
0,930 e F1 0,626: os scores generalizam.

## Dataset

| Base | Linhas | Colunas | Alvo |
| --- | ---: | ---: | --- |
| Iris (scikit-learn) | 150 | 4 medidas em cm | 3 espécies, 50 cada |
| Pulsar (`data/pulsar.csv`) | 17.898 | 8 estatísticas de perfil | `target_class`: 1.639 pulsares (9,16%) |

O `target_class` só é usado na avaliação; os dois ajustes são não supervisionados.

## Método

**Parte 1 — GMM (Iris)**

1. Padronização das 4 medidas.
2. Varredura de **k = 1..10 × 4 covariâncias** (`full`, `tied`, `diag`, `spherical`) — 40 modelos.
3. Escolha por **BIC** (menor é melhor); AIC reportado para mostrar a discordância.
4. Alinhamento dos clusters aos rótulos pelo **algoritmo húngaro** e então ARI, NMI, acurácia.
5. Comparação com KMeans no mesmo k.

**Parte 2 — Anomalias (Pulsar)**

1. Padronização das 8 features (escalas muito diferentes).
2. **Scores contínuos** de anomalia para LOF, Isolation Forest e OneClassSVM.
3. Ponto de operação com contaminação igual à **prevalência real (9,16%)**, não 10% fixo.
4. **ROC-AUC e PR-AUC** (independentes de limiar) + precisão, recall, F1 e melhor F1.
5. Varredura de contaminação (2%–20%) e de `n_neighbors` (5–50) no LOF.
6. **Holdout 70/30** com escores de novidade, para medir generalização.
7. Perfil das anomalias detectadas (diferença padronizada por feature).

## Resultados

### Ponto de operação do LOF

| contaminação | precisão | recall | F1 |
| ---: | ---: | ---: | ---: |
| 0,02 | 0,218 | 0,048 | 0,078 |
| 0,10 | 0,150 | 0,164 | 0,156 |
| 0,20 | 0,132 | 0,287 | 0,180 |

Nem varrendo o limiar o LOF encontra um regime útil — precisão abaixo de 0,22 em todo o
intervalo, coerente com ROC-AUC 0,56.

### Generalização (holdout 70/30)

| Modelo | Precisão | Recall | F1 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Isolation Forest | 0,626 | 0,626 | 0,626 | 0,930 | 0,649 |
| OneClassSVM | 0,413 | 0,413 | 0,413 | 0,850 | 0,333 |
| LOF | 0,165 | 0,165 | 0,165 | 0,575 | 0,131 |

### Perfil das anomalias (Isolation Forest)

| Feature | Desvio padronizado |
| --- | ---: |
| Mean of the DM-SNR curve | +0,37 |
| Standard deviation of the DM-SNR curve | +0,34 |
| Standard deviation of the integrated profile | +0,26 |
| Excess kurtosis of the DM-SNR curve | −0,15 |

## Figuras

### BIC e AIC por número de componentes

![BIC/AIC](reports/figuras/gmm_bic_aic.png)

### Clusters do GMM vs. espécies reais

![GMM PCA](reports/figuras/gmm_clusters_pca.png)

### Confiança da atribuição

![Confiança](reports/figuras/gmm_confianca.png)

### ROC e precisão-recall dos três modelos

![ROC/PR](reports/figuras/anomalias_roc_pr.png)

### LOF: métricas por contaminação

![Contaminação](reports/figuras/anomalias_contaminacao.png)

### LOF: sensibilidade a n_neighbors

![Vizinhos](reports/figuras/anomalias_vizinhos.png)

### Perfil das anomalias

![Perfil](reports/figuras/anomalias_perfil.png)

## Como rodar

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

python -m gmm_anomalias                 # gera figuras, CSVs e reports/relatorio.md
pytest && ruff check .
```

Saídas: `reports/relatorio.md` + 6 CSVs + 7 figuras em `reports/figuras/`.

## Estrutura

```text
src/gmm_anomalias/
  dados.py       # Iris (sklearn) e validação do CSV de pulsares
  preparo.py     # z-score e PCA
  gmm.py         # varredura BIC/AIC, alinhamento húngaro, métricas
  anomalias.py   # LOF / IsolationForest / OneClassSVM, scores, métricas, holdout
  graficos.py    # 7 figuras
  relatorio.py   # relatório em Markdown
  cli.py         # python -m gmm_anomalias
tests/           # 46 testes, sem rede
reports/         # relatório, CSVs e figuras (versionados)
data/            # dataset oficial de pulsares
docs/            # auditoria da resolução oficial
```

## Cobertura do desafio

| Tarefa | Onde está |
| --- | --- |
| Clusterização com GMM | `gmm.py` + seleção BIC/AIC |
| Escolha de componentes/covariância | varredura de 40 modelos + figuras |
| Interpretação dos clusters | PCA, confiança e comparação com as espécies |
| Detecção de anomalias | LOF (enunciado) + dois baselines |
| Avaliação da detecção | ROC-AUC, PR-AUC, precisão, recall, F1 e holdout |
| Interpretação das anomalias | perfil padronizado por feature |

## Limitações

- GMM assume componentes gaussianas; no Iris a fronteira `versicolor`/`virginica` é borrada por
  natureza, não por erro do modelo.
- BIC e AIC discordam (k=2 vs k=10): o critério escolhe complexidade, o domínio escolhe 3 —
  decisão documentada, não automática.
- Acurácia alinhada usa o húngaro, que é o teto do agrupamento; ARI e NMI são as métricas
  independentes.
- No Pulsar, "pulsar = anomalia" é convenção do desafio; o problema é desbalanceado (9,16%) e
  acurácia não serve.
- LOF/OneClassSVM não geram modelo reutilizável sem `novelty=True`; o holdout usa essa forma.

## Licença

MIT © Diego Belarmino
