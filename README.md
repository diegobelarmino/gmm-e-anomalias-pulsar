# GMM em flores e detecção de anomalias em pulsares

[![CI](https://github.com/diegobelarmino/gmm-e-anomalias-pulsar/actions/workflows/ci.yml/badge.svg)](https://github.com/diegobelarmino/gmm-e-anomalias-pulsar/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

As duas partes do desafio em uma pipeline só: **GMM para clusterizar flores (Iris)** com
hiperparâmetros otimizados via **Optuna** (objetivo: minimizar BIC) e validação por varredura
exaustiva, e **detecção de anomalias no dataset Pulsar** comparando LOF, Isolation Forest e
OneClassSVM com ROC-AUC, PR-AUC, precisão, recall, F1 e avaliação fora da amostra.

Desafio "Algoritmos Não Supervisionados — Tópicos Complementares" da formação de Machine Learning
da [Rocketseat](https://app.rocketseat.com.br/projects/desenvolvimento-de-ia-algoritmo-nao-supervisionados-topicos-complementares).
Auditoria da resolução oficial, com evidências, em [`docs/auditoria-oficial.md`](docs/auditoria-oficial.md);
relatório completo em [`reports/relatorio.md`](reports/relatorio.md).

## O achado principal

**GMM.** O BIC escolhe **k=2** — `versicolor` e `virginica` se sobrepõem no espaço das quatro
medidas. Como o domínio tem 3 espécies, o recorte em k=3 também é reportado:

| Modelo | k | ARI | Acurácia alinhada | Silhueta |
| --- | ---: | ---: | ---: | ---: |
| GMM (BIC) | 2 | 0,568 | 0,667 | 0,582 |
| **GMM (domínio)** | **3** | **0,904** | **0,967** | 0,374 |
| KMeans | 3 | 0,620 | 0,833 | 0,460 |

Matriz de confusão do GMM (k=3) após o alinhamento húngaro — o único erro é a fronteira entre
`versicolor` e `virginica`:

| | previsto: setosa | previsto: versicolor | previsto: virginica |
| --- | ---: | ---: | ---: |
| real: setosa | 50 | 0 | 0 |
| real: versicolor | 0 | 45 | 5 |
| real: virginica | 0 | 0 | 50 |

Médias dos componentes em cm (unidades originais): o componente de `setosa` tem pétala
1,46 × 0,25 cm; os outros dois se separam por tamanho da sépala e comprimento da pétala.

| Componente | sépala comp. | sépala larg. | pétala comp. | pétala larg. |
| --- | ---: | ---: | ---: | ---: |
| 1 (`setosa`) | 5,01 | 3,43 | 1,46 | 0,25 |
| 2 (`virginica`) | 6,55 | 2,95 | 5,48 | 1,99 |
| 3 (`versicolor`) | 5,92 | 2,78 | 4,21 | 1,30 |

O **Optuna** (`TPESampler`, semente 42, 60 trials, minimizando BIC sem usar os rótulos) encontra o
mesmo ótimo da grade exaustiva de 40 modelos:

| Estudo Optuna | Melhor trial | k | Covariância | `reg_covar` | BIC |
| --- | ---: | ---: | --- | ---: | ---: |
| Livre (k=1..10) | 54 | 2 | `full` | 1,15e-06 | 794,709 |
| k=3 fixo (domínio) | 41 | 3 | `full` | 1,01e-06 | 801,551 |

A grade de 40 modelos fica como verificação independente; o modelo entregue é treinado com os
melhores hiperparâmetros encontrados pelo Optuna.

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

Matriz de confusão do Isolation Forest no ponto de operação (contaminação = prevalência):

| | previsto: normal | previsto: pulsar |
| --- | ---: | ---: |
| real: normal | 15.692 | 567 |
| real: pulsar | 567 | 1.072 |

**Teto supervisionado** (mesmos 70/30, modelos que **usam** os rótulos no treino): Regressão
logística ROC-AUC 0,975 / PR-AUC 0,925 e HistGradientBoosting 0,976 / 0,924. O melhor não
supervisionado (Isolation Forest, 0,930) alcança 95,3% desse ROC-AUC — é o preço de não ter
rótulos, e mostra que o resultado não supervisionado está perto do teto.

## Dataset e EDA

| Base | Linhas | Colunas | Alvo |
| --- | ---: | ---: | --- |
| Iris (scikit-learn) | 150 | 4 medidas em cm + target/nome | 3 espécies, 50 cada |
| Pulsar (`data/pulsar.csv`) | 17.898 | 8 estatísticas de perfil + `target_class` | `target_class`: 1.639 pulsares (9,16%) |

A EDA (`src/gmm_anomalias/perfil.py`) verifica shape, tipos, valores ausentes (0 nas duas bases),
duplicatas, estatísticas descritivas, distribuição das classes e correlações. O Iris traz uma linha
duplicada no próprio scikit-learn; o Pulsar é único. O `target_class` só é usado na avaliação; os
dois ajustes são não supervisionados.

## Método

**Parte 1 — GMM (Iris)**

1. Padronização das 4 medidas.
2. Varredura exaustiva de **k = 1..10 × 4 covariâncias** (`full`, `tied`, `diag`, `spherical`) —
   40 modelos — como verificação independente; escolha por **BIC** (menor é melhor), com AIC
   reportado para mostrar a discordância.
3. **Optuna** (`otimizacao.py`): busca de `n_components` (1..10 no estudo livre; 3 fixo no estudo
   de domínio), `covariance_type` e `reg_covar` (log-uniforme 1e-6..1e-2) com `TPESampler(seed=42)`
   e objetivo **minimizar BIC** — sem os rótulos.
4. Treino do GMM final com os melhores hiperparâmetros encontrados.
5. Alinhamento dos clusters aos rótulos pelo **algoritmo húngaro** e então ARI, NMI, acurácia,
   silhueta e confiança posterior; comparação com KMeans no mesmo k.

**Parte 2 — Anomalias (Pulsar)**

1. Padronização das 8 features (escalas muito diferentes).
2. **Scores contínuos** de anomalia para LOF, Isolation Forest e OneClassSVM.
3. Ponto de operação com contaminação igual à **prevalência real (9,16%)**, não 10% fixo.
4. **ROC-AUC e PR-AUC** (independentes de limiar) + precisão, recall, F1 e melhor F1.
5. Varredura de contaminação (2%–20%) e de `n_neighbors` (5–50) no LOF.
6. **Holdout 70/30** com escores de novidade, para medir generalização.
7. Perfil das anomalias detectadas (diferença padronizada por feature) e projeção PCA destacando
   as anomalias marcadas pelo LOF.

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

Todas as 15 figuras ficam em [`reports/figuras/`](reports/figuras/) e são referenciadas com
legenda no [relatório](reports/relatorio.md).

### EDA — Iris

![EDA Iris](reports/figuras/gmm_iris_eda.png)

### BIC e AIC por número de componentes

![BIC/AIC](reports/figuras/gmm_bic_aic.png)

### Optuna — estudo livre e k=3 fixo

![Optuna](reports/figuras/gmm_optuna.png)

### Clusters do GMM vs. espécies reais

![GMM PCA](reports/figuras/gmm_clusters_pca.png)

### Confiança da atribuição

![Confiança](reports/figuras/gmm_confianca.png)

### Matriz de confusão do GMM alinhado

![Confusão GMM](reports/figuras/gmm_confusao.png)

### EDA — Pulsar

![Distribuições do Pulsar](reports/figuras/pulsar_distribuicoes.png)

![Correlação do Pulsar](reports/figuras/pulsar_correlacao.png)

### ROC e precisão-recall dos três modelos

![ROC/PR](reports/figuras/anomalias_roc_pr.png)

### Matriz de confusão e score do melhor modelo (Isolation Forest)

![Confusão anomalias](reports/figuras/anomalias_confusao.png)

![Score por classe](reports/figuras/anomalias_scores.png)

### Pulsar no plano principal: classes reais e anomalias marcadas pelo LOF

![Anomalias PCA](reports/figuras/anomalias_pca.png)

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

python -m gmm_anomalias                 # Optuna + figuras + CSVs + reports/relatorio.md
python -m gmm_anomalias --sem-figuras   # apenas relatório e CSVs
python -m gmm_anomalias --n-trials 60   # trials do Optuna em cada estudo (padrão: 60)
pytest && ruff check .
```

Saídas: `reports/relatorio.md` + 10 CSVs + 12 figuras em `reports/figuras/`.

## Notebook

[`notebooks/desafio.ipynb`](notebooks/desafio.ipynb) percorre os dois desafios passo a passo:
EDA, padronização, varredura BIC/AIC, Optuna, treino e avaliação do GMM, LOF no Pulsar,
comparação com os outros modelos, holdout e leitura das figuras. Está executado com as saídas
salvas e é reexecutado do início ao fim pela CI a cada push.

```bash
pip install -e ".[notebook]"
jupyter nbconvert --to notebook --execute notebooks/desafio.ipynb --output /tmp/desafio-executado.ipynb
```

## Estrutura

```text
src/gmm_anomalias/
  dados.py       # Iris (sklearn) e validação do CSV de pulsares
  perfil.py      # EDA: qualidade, tipos, estatísticas descritivas e correlações
  preparo.py     # z-score e PCA
  gmm.py         # varredura BIC/AIC, alinhamento húngaro, métricas
  otimizacao.py  # Optuna: busca de hiperparâmetros do GMM minimizando BIC
  anomalias.py   # LOF / IsolationForest / OneClassSVM, scores, métricas, holdout
  graficos.py    # 15 figuras
  relatorio.py   # relatório em Markdown
  cli.py         # python -m gmm_anomalias
tests/           # 79 testes, sem rede
notebooks/       # desafio.ipynb executado (saídas salvas)
reports/         # relatório, 14 CSVs e 15 figuras (versionados)
data/            # dataset oficial de pulsares
docs/            # auditoria da resolução oficial
```

## Cobertura do desafio

| Tarefa do enunciado | Onde está |
| --- | --- |
| Importar o Iris via scikit-learn | `dados.iris` (`load_iris`) |
| EDA do Iris (shape, tipos, estatísticas) | `perfil.py`, seção "Dataset e EDA" do relatório, `gmm_iris_eda.png` |
| Pré-processar o Iris | `preparo.padronizar` (z-score) |
| Implementar o GMM | `gmm.ajustar`, `gmm.varredura_gmm` |
| Otimizar hiperparâmetros com Optuna | `otimizacao.otimizar_gmm` (livre e k=3 fixo, minimiza BIC) |
| Treinar com os melhores hiperparâmetros | `otimizacao.treinar_com_melhores` |
| Clusterizar as amostras | `cli.executar` (rótulos e probabilidades posteriores) |
| Avaliar os clusters contra as classes reais | `gmm.avaliar` (ARI, NMI, acurácia alinhada, silhueta, confiança) |
| Visualizar os clusters | `gmm_clusters_pca.png`, `gmm_confianca.png`, `gmm_optuna.png` |
| Documentar código e resultados | `reports/relatorio.md`, `docs/auditoria-oficial.md` e README |
| Baixar e carregar o Pulsar em DataFrame | `data/pulsar.csv` + `dados.carregar_pulsar` |
| EDA do Pulsar (shape, tipos, estatísticas, nulos) | `perfil.py`, tabelas e figuras no relatório |
| Pré-processar o Pulsar | `preparo.padronizar` |
| Implementar o LOF | `anomalias.pontuar("LOF", ...)` |
| Ajustar o LOF de forma não supervisionada | `pontuar` (ajuste sem `target_class`) |
| Marcar as amostras anômalas | limiar pela contaminação; tabelas e `anomalias_pca.png` |
| Avaliar com `target_class` | `anomalias.metricas` (ROC-AUC, PR-AUC, precisão, recall, F1, melhor F1) |
| Visualizar anomalias encontradas | `anomalias_roc_pr.png`, `anomalias_pca.png`, `anomalias_perfil.png`, varreduras |
| Documentar código e resultados | `reports/relatorio.md` e README |

## Limitações

- GMM assume componentes gaussianas; no Iris a fronteira `versicolor`/`virginica` é borrada por
  natureza, não por erro do modelo.
- BIC e AIC discordam (k=2 vs k=10): o critério escolhe complexidade, o domínio escolhe 3 —
  decisão documentada, não automática.
- O Optuna usa orçamento finito de trials e TPE estocástico (semente fixa); neste dataset pequeno
  a grade exaustiva confirma o ótimo encontrado.
- Acurácia alinhada usa o húngaro, que é o teto do agrupamento; ARI e NMI são as métricas
  independentes.
- No Pulsar, "pulsar = anomalia" é convenção do desafio; o problema é desbalanceado (9,16%) e
  acurácia não serve.
- LOF/OneClassSVM não geram modelo reutilizável sem `novelty=True`; o holdout usa essa forma.

## Licença

MIT © Diego Belarmino
