# GMM em flores e detecção de anomalias em pulsares

Relatório gerado em 2026-12-14 por `python -m gmm_anomalias`.

## Resumo

- **GMM (Iris, 150 flores):** o BIC escolhe **k=2** componentes (full); com k=3 (o número de espécies) a acurácia alinhada é 0,967 e o ARI 0,904. O KMeans com o mesmo k fica em 0,833 / 0,620. Os hiperparâmetros foram otimizados com **Optuna** (60 trials por estudo, objetivo BIC, sem usar os rótulos).
- **Anomalias (Pulsar, 17.898 sinais, 9,2% de pulsares):** o melhor modelo é **IsolationForest** com ROC-AUC 0,930 e PR-AUC 0,685; marcando 9,2% como anomalia ele alcança precisão 0,654, recall 0,654 e F1 0,654.
- O **LOF do enunciado é o pior dos três** (ROC-AUC 0,56): as anomalias do Pulsar são desvios globais, não de densidade local — o que só aparece quando se mede ROC-AUC/PR-AUC em vez de olhar um único ponto de operação.
- Na avaliação fora da amostra (treino 70% / teste 30%), o mesmo modelo mantém ROC-AUC 0,930 — os scores generalizam.

## Parte 1 — GMM nas flores (Iris)

### Dataset e EDA

| Item | Valor |
| --- | ---: |
| Linhas | 150 |
| Colunas | 6 |
| Valores ausentes | 0 |
| Linhas duplicadas | 1 |
| Memória (KB) | 18 |

O Iris tem 150 flores, 3 espécies (50 cada), 4 medidas em cm (comprimento e largura da sépala e da pétala). Qualidade: 0 valores ausentes e 1 linha(s) duplicada(s). Os rótulos (`target_name`) são usados só na avaliação; o GMM é não supervisionado.

Tipos e completude das colunas:

| coluna | tipo | nao_nulos | ausentes |
| --- | --- | --- | --- |
| sepal length (cm) | float64 | 150 | 0 |
| sepal width (cm) | float64 | 150 | 0 |
| petal length (cm) | float64 | 150 | 0 |
| petal width (cm) | float64 | 150 | 0 |
| target | int64 | 150 | 0 |
| target_name | str | 150 | 0 |

Distribuição das espécies (verificação pedida no enunciado):

| especie | n | proporcao |
| --- | --- | --- |
| setosa | 50 | 0,333 |
| versicolor | 50 | 0,333 |
| virginica | 50 | 0,333 |

Estatísticas descritivas das quatro medidas:

| variavel | n | media | desvio_padrao | minimo | q1 | mediana | q3 | maximo | assimetria | curtose |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sepal length (cm) | 150 | 5,843 | 0,828 | 4,300 | 5,100 | 5,800 | 6,400 | 7,900 | 0,315 | -0,552 |
| sepal width (cm) | 150 | 3,057 | 0,436 | 2,000 | 2,800 | 3,000 | 3,300 | 4,400 | 0,319 | 0,228 |
| petal length (cm) | 150 | 3,758 | 1,765 | 1,000 | 1,600 | 4,350 | 5,100 | 6,900 | -0,275 | -1,402 |
| petal width (cm) | 150 | 1,199 | 0,762 | 0,100 | 0,300 | 1,300 | 1,800 | 2,500 | -0,103 | -1,341 |

![Iris: distribuições padronizadas e correlação entre as medidas](figuras/gmm_iris_eda.png)

*Iris: distribuições padronizadas e correlação entre as medidas*

### Método

1. **Padronização** das 4 medidas (z-score).
2. **Varredura exaustiva** de k = 1..10 × 4 tipos de covariância (`full`, `tied`, `diag`, `spherical`), 40 modelos, com **BIC e AIC** — menor é melhor; serve de verificação independente do Optuna.
3. **Otimização com Optuna**: cada trial propõe `n_components` (1..10 no estudo livre; 3 fixo no estudo de domínio), `covariance_type` e `reg_covar` (log-uniforme entre 1e-6 e 1e-2), com `TPESampler(seed=42)` e objetivo **minimizar o BIC** — sem os rótulos.
4. **Modelo final** treinado com os melhores hiperparâmetros encontrados pelo Optuna; o recorte k=3 também é treinado com o melhor trial do estudo com k fixo.
5. **Alinhamento** dos clusters aos rótulos pelo algoritmo húngaro (permutação que maximiza a concordância) e então acurácia, ARI, NMI, silhueta e confiança posterior.
6. **Comparação** com KMeans no mesmo k.

### Seleção de modelo

| Critério | k | Covariância | Valor |
| --- | ---: | --- | ---: |
| BIC (menor na grade) | 2 | full | 794,7 |
| AIC (menor na grade) | 10 | full | 612,4 |

Oito melhores combinações por BIC na varredura exaustiva:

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

![BIC e AIC por número de componentes e covariância](figuras/gmm_bic_aic.png)

*BIC e AIC por número de componentes e covariância*

### Otimização de hiperparâmetros com Optuna

O enunciado pede otimização com Optuna. Foram feitos dois estudos com `TPESampler` (semente 42, 60 trials cada), ambos minimizando o BIC no Iris padronizado:

| Estudo | Trials | Melhor trial | k | Covariância | reg_covar | BIC |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Livre (k=1..10) | 60 | 54 | 2 | full | 1,15e-06 | 794,709 |
| k=3 fixo (domínio) | 60 | 41 | 3 | full | 1,01e-06 | 801,551 |

Cinco melhores trials do estudo livre:

| trial | n_components | covariance_type | reg_covar | bic |
| --- | --- | --- | --- | --- |
| 54 | 2 | full | 1,15e-06 | 794,709 |
| 53 | 2 | full | 1,20e-06 | 794,709 |
| 47 | 2 | full | 1,28e-06 | 794,709 |
| 42 | 2 | full | 1,30e-06 | 794,709 |
| 52 | 2 | full | 1,39e-06 | 794,709 |

Cinco melhores trials do estudo com k=3 fixo:

| trial | n_components | covariance_type | reg_covar | bic |
| --- | --- | --- | --- | --- |
| 41 | 3 | full | 1,01e-06 | 801,551 |
| 12 | 3 | full | 1,02e-06 | 801,551 |
| 52 | 3 | full | 1,02e-06 | 801,551 |
| 27 | 3 | full | 1,02e-06 | 801,551 |
| 36 | 3 | full | 1,03e-06 | 801,551 |

No estudo livre, o melhor trial do Optuna coincide com o ótimo da varredura exaustiva (k=2, covariância `full`, BIC 794,7). A grade de 40 modelos fica como verificação independente; o modelo entregue é treinado com os hiperparâmetros escolhidos pelo Optuna. No estudo com k=3 fixo, o Optuna também encontra a covariância `full` — a mesma que minimiza o BIC na grade para k=3.

![Optuna: histórico do estudo livre e distribuição do BIC por covariância em k=3](figuras/gmm_optuna.png)

*Optuna: histórico do estudo livre e distribuição do BIC por covariância em k=3*

### Resultados contra os rótulos reais

| modelo | ari | nmi | acuracia_alinhada | silhueta | confianca_media | pct_confiaveis |
| --- | --- | --- | --- | --- | --- | --- |
| GMM (k=2, BIC) | 0,568 | 0,734 | 0,667 | 0,582 | 1,000 | 100,000 |
| GMM (k=3, domínio) | 0,904 | 0,900 | 0,967 | 0,374 | 0,990 | 98,000 |
| KMeans (k=3) | 0,620 | 0,659 | 0,833 | 0,460 | nan | nan |

A acurácia alinhada usa o húngaro, que é o teto possível para aquele agrupamento — não é uma métrica independente. ARI e NMI não precisam de alinhamento e contam a mesma história: o GMM separa `setosa` com folga e erra a fronteira entre `versicolor` e `virginica`, que se misturam nos dados.

Confiança das atribuições: probabilidade posterior média 0,990 e 98,0% das flores com probabilidade ≥ 0,9. As flores na fronteira entre as duas espécies sobrepostas concentram a incerteza.

Matriz de confusão do GMM (k=3) depois do alinhamento húngaro:

|  | previsto: setosa | previsto: versicolor | previsto: virginica |
| --- | --- | --- | --- |
| real: setosa | 50 | 0 | 0 |
| real: versicolor | 0 | 45 | 5 |
| real: virginica | 0 | 0 | 50 |

O GMM acerta 145 de 150 flores (96,7%). O maior erro é 5 flores de `versicolor` previstas como `virginica` — a confusão clássica entre as duas espécies que se sobrepõem.

Médias dos componentes em unidades originais (cm):

|  | sepal length (cm) | sepal width (cm) | petal length (cm) | petal width (cm) |
| --- | --- | --- | --- | --- |
| componente 1 | 5,01 | 3,43 | 1,46 | 0,25 |
| componente 2 | 6,55 | 2,95 | 5,48 | 1,99 |
| componente 3 | 5,92 | 2,78 | 4,21 | 1,30 |

![PCA do Iris: clusters do GMM e espécies reais](figuras/gmm_clusters_pca.png)

*PCA do Iris: clusters do GMM e espécies reais*

![Matriz de confusão do GMM alinhado](figuras/gmm_confusao.png)

*Matriz de confusão do GMM alinhado*

![Distribuição da confiança da atribuição](figuras/gmm_confianca.png)

*Distribuição da confiança da atribuição*

## Parte 2 — Detecção de anomalias no Pulsar

### Dataset e EDA

| Item | Valor |
| --- | ---: |
| Linhas | 17898 |
| Colunas | 9 |
| Valores ausentes | 0 |
| Linhas duplicadas | 0 |
| Memória (KB) | 1259 |

São 17898 sinais com 8 estatísticas dos perfis integrado e DM-SNR. Qualidade: 0 valores ausentes e 0 linha(s) duplicada(s). `target_class=1` são pulsares reais (a minoria, ~9%): no jargão do desafio, são as anomalias. A taxa é muito desbalanceada — por isso acurácia não serve como métrica.

Distribuição binária de `target_class`:

| target_class | n | proporcao |
| --- | --- | --- |
| 0 | 16259 | 0,9084 |
| 1 | 1639 | 0,0916 |

Tipos e completude das colunas:

| coluna | tipo | nao_nulos | ausentes |
| --- | --- | --- | --- |
| Mean of the integrated profile | float64 | 17898 | 0 |
| Standard deviation of the integrated profile | float64 | 17898 | 0 |
| Excess kurtosis of the integrated profile | float64 | 17898 | 0 |
| Skewness of the integrated profile | float64 | 17898 | 0 |
| Mean of the DM-SNR curve | float64 | 17898 | 0 |
| Standard deviation of the DM-SNR curve | float64 | 17898 | 0 |
| Excess kurtosis of the DM-SNR curve | float64 | 17898 | 0 |
| Skewness of the DM-SNR curve | float64 | 17898 | 0 |
| target_class | int64 | 17898 | 0 |

Estatísticas descritivas das 8 features (escala original):

| variavel | n | media | desvio_padrao | minimo | q1 | mediana | q3 | maximo | assimetria | curtose |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mean of the integrated profile | 17898 | 111,080 | 25,653 | 5,812 | 100,930 | 115,078 | 127,086 | 192,617 | -1,375 | 2,972 |
| Standard deviation of the integrated profile | 17898 | 46,550 | 6,843 | 24,772 | 42,376 | 46,947 | 51,023 | 98,779 | 0,127 | 1,690 |
| Excess kurtosis of the integrated profile | 17898 | 0,478 | 1,064 | -1,876 | 0,027 | 0,223 | 0,473 | 8,070 | 3,638 | 14,640 |
| Skewness of the integrated profile | 17898 | 1,770 | 6,168 | -1,792 | -0,189 | 0,199 | 0,928 | 68,102 | 5,181 | 30,166 |
| Mean of the DM-SNR curve | 17898 | 12,614 | 29,473 | 0,213 | 1,923 | 2,802 | 5,464 | 223,392 | 3,683 | 14,065 |
| Standard deviation of the DM-SNR curve | 17898 | 26,327 | 19,471 | 7,370 | 14,437 | 18,461 | 28,428 | 110,642 | 1,894 | 2,826 |
| Excess kurtosis of the DM-SNR curve | 17898 | 8,304 | 4,506 | -3,139 | 5,782 | 8,434 | 10,703 | 34,540 | 0,442 | 1,526 |
| Skewness of the DM-SNR curve | 17898 | 104,858 | 106,515 | -1,977 | 34,961 | 83,065 | 139,309 | 1.191,001 | 2,735 | 13,494 |

Maiores correlações absolutas entre features:

| variavel_1 | variavel_2 | correlacao |
| --- | --- | --- |
| Excess kurtosis of the integrated profile | Skewness of the integrated profile | 0,946 |
| Excess kurtosis of the DM-SNR curve | Skewness of the DM-SNR curve | 0,924 |
| Mean of the integrated profile | Excess kurtosis of the integrated profile | -0,874 |
| Standard deviation of the DM-SNR curve | Excess kurtosis of the DM-SNR curve | -0,810 |
| Mean of the DM-SNR curve | Standard deviation of the DM-SNR curve | 0,797 |
| Mean of the integrated profile | Skewness of the integrated profile | -0,739 |

![Pulsar: distribuições das 8 features (contagem em escala log)](figuras/pulsar_distribuicoes.png)

*Pulsar: distribuições das 8 features (contagem em escala log)*

![Pulsar: correlação entre as 8 features](figuras/pulsar_correlacao.png)

*Pulsar: correlação entre as 8 features*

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

![Curvas ROC e precisão×recall dos três modelos](figuras/anomalias_roc_pr.png)

*Curvas ROC e precisão×recall dos três modelos*

### Melhor modelo: IsolationForest

Matriz de confusão no ponto de operação (contaminação = prevalência):

|  | previsto: normal | previsto: pulsar |
| --- | --- | --- |
| real: normal (0) | 15692 | 567 |
| real: pulsar (1) | 567 | 1072 |

![Matriz de confusão — IsolationForest](figuras/anomalias_confusao.png)

*Matriz de confusão — IsolationForest*

Distribuição do score de anomalia por classe:

![IsolationForest: score de anomalia por classe](figuras/anomalias_scores.png)

*IsolationForest: score de anomalia por classe*

### Teto supervisionado (mesmo split 70/30)

| modelo | precisao | recall | f1 | roc_auc | pr_auc |
| --- | --- | --- | --- | --- | --- |
| HistGradientBoosting | 0,921 | 0,854 | 0,886 | 0,976 | 0,924 |
| Regressão logística | 0,950 | 0,811 | 0,875 | 0,975 | 0,925 |

O melhor modelo supervisionado (HistGradientBoosting, que usa os rótulos no treino) atinge ROC-AUC 0,976 e PR-AUC 0,924. O melhor não supervisionado (IsolationForest) fica em 0,930 e 0,685 — 95,3% do ROC-AUC supervisionado. A diferença é o preço de não ter rótulos; é o teto contra o qual o resultado não supervisionado deve ser lido.

### Visualização das anomalias marcadas pelo LOF

No plano principal (PCA), os pulsares reais formam uma região própria e não um conjunto de pontos isolados. O LOF marca pontos de cauda em ambas as classes: à direita, as anomalias marcadas não coincidem com a região dos pulsares, o que explica o ROC-AUC próximo de 0,56.

![Pulsar no plano principal: classes reais e anomalias marcadas pelo LOF](figuras/anomalias_pca.png)

*Pulsar no plano principal: classes reais e anomalias marcadas pelo LOF*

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

![LOF: precisão, recall e F1 por contaminação](figuras/anomalias_contaminacao.png)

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

![LOF: ROC-AUC, PR-AUC e F1 por n_neighbors](figuras/anomalias_vizinhos.png)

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

![Perfil das anomalias detectadas pelo LOF](figuras/anomalias_perfil.png)

*Perfil das anomalias detectadas pelo LOF*

As features com maior diferença padronizada mostram o que o LOF está de fato capturando: valores altos das caudas da curva DM-SNR e do perfil integrado. É um recorte de cauda em ambas as classes, não a região que caracteriza os pulsares.

## Limitações

- GMM assume componentes gaussianas; as espécies de Iris não são gaussianas e `versicolor`/`virginica` se sobrepõem — daí a fronteira borrada.
- BIC/AIC escolhem complexidade; quando o critério discorda do domínio, a decisão é do especialista (aqui, k=3 é o número de espécies).
- O Optuna usa orçamento finito de trials e TPE estocástico (semente fixa); a grade exaustiva confirma o ótimo encontrado neste dataset pequeno.
- ROC-AUC e PR-AUC usam rótulos verdadeiros só na avaliação; o ajuste é não supervisionado.
- LOF e OneClassSVM não produzem modelo reutilizável sem `novelty=True`; o holdout usa essa forma.
- O `target_class` do Pulsar define pulsar como “anomalia” — é uma convenção do desafio, não uma verdade física sobre o que é raro.

## Como reproduzir

```bash
pip install -e ".[dev]"
python -m gmm_anomalias
pytest && ruff check .
```
