# Changelog

Todas as mudanças relevantes deste projeto são registradas aqui.
O formato segue [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/).

## [Não lançado]

### Adicionado

- Validação do CSV de pulsares (colunas, domínio binário, nulos) e carregamento do Iris.
- Varredura de GMM (k=1..10 × 4 covariâncias) com BIC e AIC; seleção pelo menor BIC e comparação
  do recorte k=3 (domínio).
- Alinhamento de clusters pelo algoritmo húngaro e métricas ARI, NMI, acurácia e silhueta;
  comparação com KMeans.
- Detecção de anomalias com LOF, Isolation Forest e OneClassSVM: scores contínuos, precisão,
  recall, F1, melhor F1, ROC-AUC e PR-AUC.
- Varredura de contaminação (2%–20%) e de `n_neighbors` (5–50); perfil padronizado das anomalias.
- Avaliação fora da amostra (holdout 70/30) com escores de novidade.
- Relatório em Markdown, 7 figuras e 6 CSVs versionados.
- 46 testes cobrindo dados, preparo, GMM, anomalias e CLI.
- `docs/auditoria-oficial.md` com os dois erros da resolução oficial (BIC maximizado e recall
  invertido).

## [0.1.0] - 2026-12-14

### Adicionado

- Primeira versão da pipeline de GMM + detecção de anomalias.
