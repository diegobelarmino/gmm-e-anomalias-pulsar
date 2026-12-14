# GMM em flores e detecção de anomalias em pulsares

Relatório gerado em 2026-12-14 por `python -m gmm_anomalias`.

## Resumo

- **GMM (Iris, 150 flores):** o BIC escolhe **k=2** componentes (full); com k=3 (o número de espécies) a acurácia alinhada é 0,967 e o ARI 0,904. O KMeans com o mesmo k fica em 0,833 / 0,620.
- **Anomalias (Pulsar, 17.898 sinais, 9,2% de pulsares):** o melhor modelo é **IsolationForest** com ROC-AUC 0,930 e PR-AUC 0,685; marcando 9,2% como anomalia ele alcança precisão 0,654, recall 0,654 e F1 0,654.
- O **LOF do enunciado é o pior dos três** (ROC-AUC 0,56): as anomalias do Pulsar são desvios globais, não de densidade local — o que só aparece quando se mede ROC-AUC/PR-AUC em vez de olhar um único ponto de operação.
- Na avaliação fora da amostra (treino 70% / teste 30%), o mesmo modelo mantém ROC-AUC 0,930 — os scores generalizam.

## Parte 1 — GMM nas flores (Iris)

### Dataset

150 flores, 3 espécies (50 cada), 4 medidas em cm: comprimento e largura da sépala e da pétala. Os rótulos (`target_name`) são usados só na avaliação; o GMM é não supervisionado.

### Método

1. **Padronização** das 4 medidas (z-score).
2. **Varredura** de k = 1..10 × 4 tipos de covariância (`full`, `tied`, `diag`, `spherical`), 40 modelos, com **BIC e AIC** — menor é melhor.
3. **Escolha do modelo** pelo BIC (mais conservador). Como BIC e AIC discordam, os dois aparecem nas figuras.
4. **Alinhamento** dos clusters aos rótulos pelo algoritmo húngaro (permutação que maximiza a concordância) e então acurácia, ARI, NMI e silhueta.
5. **Comparação** com KMeans no mesmo k.

### Seleção de modelo

| Critério | k | Covariância | Valor |
| --- | ---: | --- | ---: |
| BIC (escolhido) | 2 | full | 794,7 |
| AIC | 10 | full | 612,4 |

Oito melhores combinações por BIC:

| componentes | covariancia | bic | aic | convergiu |
| --- | --- | --- | --- | --- |
| 2 | full | 794,7 | 707,4 | True |
| 3 | full | 801,6 | 669,1 | True |
| 6 | tied | 837,2 | 719,8 | True |
| 4 | tied | 838,6 | 751,3 | True |
| 8 | tied | 844,1 | 696,6 | True |
| 7 | tied | 844,3 | 711,8 | True |
| 4 | full | 845,0 | 667,4 | True |
| 5 | tied | 850,7 | 748,3 | True |

O BIC prefere **k=2**: `versicolor` e `virginica` se sobrepõem no espaço das quatro medidas, e o critério paga caro pelo terceiro componente — em k=3 o BIC sobe apenas ~1%, sinal de que o terceiro grupo existe, mas é quase indistinguível do segundo. O AIC penaliza menos parâmetros e escolhe **k=10**, o limite da grade: quanto mais componentes, menor o AIC — o comportamento clássico de sobreajuste do critério. A resolução oficial *maximiza* o BIC (direção invertida), então escolheria o pior recorte possível; o resultado dela em k=3 só funciona porque k=3 estava na grade e o modelo acaba sendo refeito com os “melhores” parâmetros.

![BIC e AIC por número de componentes e covariância](reports/figuras/gmm_bic_aic.png)

*BIC e AIC por número de componentes e covariância*

### Resultados contra os rótulos reais

| modelo | ari | nmi | acuracia_alinhada | silhueta | confianca_media | pct_confiaveis |
| --- | --- | --- | --- | --- | --- | --- |
| GMM (k=2, BIC) | 0,568 | 0,734 | 0,667 | 0,582 | 1,000 | 100,000 |
| GMM (k=3, domínio) | 0,904 | 0,900 | 0,967 | 0,374 | 0,990 | 98,000 |
| KMeans (k=3) | 0,620 | 0,659 | 0,833 | 0,460 | nan | nan |

A acurácia alinhada usa o húngaro, que é o teto possível para aquele agrupamento — não é uma métrica independente. ARI e NMI não precisam de alinhamento e contam a mesma história: o GMM separa `setosa` com folga e erra a fronteira entre `versicolor` e `virginica`, que se misturam nos dados.

Confiança das atribuições: probabilidade posterior média 0,990 e 98,0% das flores com probabilidade ≥ 0,9. As flores na fronteira entre as duas espécies sobrepostas concentram a incerteza.

![PCA do Iris: clusters do GMM e espécies reais](reports/figuras/gmm_clusters_pca.png)

*PCA do Iris: clusters do GMM e espécies reais*

![Distribuição da confiança da atribuição](reports/figuras/gmm_confianca.png)

*Distribuição da confiança da atribuição*

## Parte 2 — Detecção de anomalias no Pulsar

### Dataset

| target_class | n | proporcao |
| --- | --- | --- |
| 0 | 16259 | 0,9084 |
| 1 | 1639 | 0,0916 |

17.898 sinais com 8 estatísticas dos perfis integrado e DM-SNR. `target_class=1` são pulsares reais (a minoria, ~9%): no jargão do desafio, são as anomalias. A taxa é muito desbalanceada — por isso acurácia não serve como métrica.

### Método

1. **Padronização** das 8 features.
2. **Modelos**: LOF (o do enunciado), Isolation Forest e OneClassSVM — cada um gera um **score contínuo** (quanto maior, mais anômalo).
3. **Ponto de operação**: marca-se como anomalia a fração `contaminação` de maiores scores. Em vez de fixar 10% como a resolução oficial, testa-se a contaminação igual à prevalência real (9,16%) e varre-se de 2% a 20%.
4. **Métricas**: ROC-AUC e PR-AUC (independem do limiar), precisão, recall e F1 no ponto de operação, e melhor F1 possível.
5. **Generalização**: treino em 70% e avaliação em 30% (LOF com `novelty=True`, Isolation Forest e OneClassSVM), sem nunca usar os rótulos no ajuste.

### Comparação dos modelos (base inteira, contaminação = prevalência)

| modelo | precisao | recall | f1 | roc_auc | pr_auc | melhor_f1 |
| --- | --- | --- | --- | --- | --- | --- |
| IsolationForest | 0,654 | 0,654 | 0,654 | 0,930 | 0,685 | 0,661 |
| OneClassSVM | 0,397 | 0,397 | 0,397 | 0,842 | 0,317 | 0,417 |
| LOF | 0,151 | 0,151 | 0,151 | 0,561 | 0,124 | 0,188 |

A resolução oficial avalia o LOF só por recall, com `contamination=0.1` fixo e otimização de `n_neighbors` na mesma base. Além de olhar uma métrica só, o notebook mapeia `0 → -1` e `1 → 1` e chama `recall_score` com o rótulo positivo em 1 — ou seja, mede a fração de pulsares classificados como **normais** (o inverso do recall de detecção) e maximiza esse valor. O “recall 0,835” da resolução significa que ~16,5% dos pulsares foram detectados.

Precisão, F1, ROC-AUC e PR-AUC mostram o que um único ponto de operação esconde: nesta base o **LOF é o pior dos três** (ROC-AUC perto de 0,56), porque pulsares não são anomalias de densidade local — são desvios globais que o Isolation Forest e o OneClassSVM capturam muito melhor.

![Curvas ROC e precisão×recall dos três modelos](reports/figuras/anomalias_roc_pr.png)

*Curvas ROC e precisão×recall dos três modelos*

### Generalização (holdout 70/30)

| modelo | precisao | recall | f1 | roc_auc | pr_auc |
| --- | --- | --- | --- | --- | --- |
| IsolationForest | 0,626 | 0,626 | 0,626 | 0,930 | 0,649 |
| OneClassSVM | 0,413 | 0,413 | 0,413 | 0,850 | 0,333 |
| LOF | 0,165 | 0,165 | 0,165 | 0,575 | 0,131 |

Os números do teste ficam próximos dos da base inteira: os modelos não estão decorando os sinais de treino.

### Ponto de operação (LOF)

| contaminacao | precisao | recall | f1 |
| --- | --- | --- | --- |
| 0,020 | 0,218 | 0,048 | 0,078 |
| 0,040 | 0,187 | 0,082 | 0,114 |
| 0,060 | 0,170 | 0,112 | 0,135 |
| 0,080 | 0,153 | 0,134 | 0,143 |
| 0,100 | 0,150 | 0,164 | 0,156 |
| 0,120 | 0,145 | 0,190 | 0,165 |
| 0,150 | 0,144 | 0,236 | 0,179 |
| 0,200 | 0,132 | 0,287 | 0,180 |

![LOF: precisão, recall e F1 por contaminação](reports/figuras/anomalias_contaminacao.png)

*LOF: precisão, recall e F1 por contaminação*

A precisão do LOF fica entre 0,132 e 0,218 e o recall entre 0,048 e 0,287; o melhor F1 no intervalo é 0,180, com ROC-AUC 0,561. Nem varrendo o ponto de operação o LOF encontra um regime útil nesta base: as anomalias não são de densidade local.

### Hiperparâmetro n_neighbors (LOF)

| n_neighbors | roc_auc | pr_auc | f1 |
| --- | --- | --- | --- |
| 5 | 0,531 | 0,113 | 0,142 |
| 10 | 0,547 | 0,120 | 0,151 |
| 15 | 0,557 | 0,123 | 0,153 |
| 20 | 0,561 | 0,124 | 0,151 |
| 25 | 0,564 | 0,125 | 0,157 |
| 30 | 0,568 | 0,126 | 0,158 |
| 40 | 0,575 | 0,129 | 0,159 |
| 50 | 0,576 | 0,130 | 0,162 |

![LOF: ROC-AUC, PR-AUC e F1 por n_neighbors](reports/figuras/anomalias_vizinhos.png)

*LOF: ROC-AUC, PR-AUC e F1 por n_neighbors*

### Perfil das anomalias detectadas

| feature | media_normal | media_anomalia | diferenca_padronizada |
| --- | --- | --- | --- |
| Mean of the DM-SNR curve | 11,60 | 22,65 | 0,37 |
| Standard deviation of the DM-SNR curve | 25,71 | 32,41 | 0,34 |
| Standard deviation of the integrated profile | 46,39 | 48,17 | 0,26 |
| Skewness of the integrated profile | 1,69 | 2,54 | 0,14 |
| Excess kurtosis of the integrated profile | 0,47 | 0,58 | 0,11 |
| Skewness of the DM-SNR curve | 104,61 | 107,30 | 0,03 |
| Mean of the integrated profile | 111,04 | 111,45 | 0,02 |
| Excess kurtosis of the DM-SNR curve | 8,37 | 7,68 | -0,15 |

![Perfil das anomalias detectadas pelo LOF](reports/figuras/anomalias_perfil.png)

*Perfil das anomalias detectadas pelo LOF*

As features com maior diferença padronizada são as que mais separam pulsares de ruído — o mesmo tipo de leitura que um domínio de radioastronomia faria no perfil integrado e na curva DM-SNR.

## Limitações

- GMM assume componentes gaussianas; as espécies de Iris não são gaussianas e `versicolor`/`virginica` se sobrepõem — daí a fronteira borrada.
- BIC/AIC escolhem complexidade; quando o critério discorda do domínio, a decisão é do especialista (aqui, k=3 é o número de espécies).
- ROC-AUC e PR-AUC usam rótulos verdadeiros só na avaliação; o ajuste é não supervisionado.
- LOF e OneClassSVM não produzem modelo reutilizável sem `novelty=True`; o holdout usa essa forma.
- O `target_class` do Pulsar define pulsar como “anomalia” — é uma convenção do desafio, não uma verdade física sobre o que é raro.

## Como reproduzir

```bash
pip install -e ".[dev]"
python -m gmm_anomalias
pytest && ruff check .
```
