# Changelog

Todas as mudanças relevantes deste projeto são registradas aqui.
O formato segue [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/).

## [0.2.0] - 2026-12-14

### Adicionado

- **Otimização do GMM com Optuna** (`otimizacao.py`): estudos livre (k=1..10) e com k=3 fixo,
  `TPESampler(seed=42)`, busca de `covariance_type` e `reg_covar` log-uniforme, objetivo
  **minimizar BIC** sem usar rótulos. O modelo entregue é treinado com os melhores parâmetros
  encontrados; a varredura exaustiva de 40 combinações fica como verificação independente.
- **EDA formal** (`perfil.py`) para as duas bases: shape, tipos, valores ausentes, duplicatas,
  estatísticas descritivas, distribuição das classes e correlações, com tabelas no relatório e
  três novas figuras (`gmm_iris_eda.png`, `pulsar_distribuicoes.png`, `pulsar_correlacao.png`).
- **Visualizações do Optuna e das anomalias no Pulsar**: histograma/BIC por covariância
  (`gmm_optuna.png`) e projeção PCA comparando classes reais com as anomalias marcadas pelo LOF
  (`anomalias_pca.png`).
- CSVs versionados dos trials do Optuna (`gmm_otimizacao_livre.csv`, `gmm_otimizacao_k3.csv`) e
  das estatísticas descritivas (`iris_descritivas.csv`, `pulsar_descritivas.csv`).
- Opção `--n-trials` na CLI (padrão: 60) e testes para Optuna, EDA e novas figuras.
- Notebook executável `notebooks/desafio.ipynb` (saídas salvas), com extra `.[notebook]` e job
  próprio na CI.
- CI: job de relatório/figuras conferindo 12 figuras e 10 CSVs, além do job do notebook; Dependabot
  semanal para pip e GitHub Actions.

### Corrigido

- Links das figuras no `reports/relatorio.md` agora são relativos à pasta `reports/`.

## [0.1.0] - 2026-12-14

### Adicionado

- Primeira versão da pipeline: GMM no Iris com varredura BIC/AIC, detecção de anomalias no
  Pulsar com LOF, Isolation Forest e OneClassSVM, holdout 70/30 e auditoria da resolução oficial.
