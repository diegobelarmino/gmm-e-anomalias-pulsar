# AGENTS.md

Instruções para agentes de código que trabalharem neste repositório.

## Comandos

```bash
pip install -e ".[dev]"   # instala com dependências de desenvolvimento (inclui Optuna)
pytest                    # testes
ruff check .              # lint
ruff format .             # formata
python -m gmm_anomalias   # pipeline completa: Optuna + figuras + relatório
python -m gmm_anomalias --n-trials 60 --sem-figuras  # opts. da CLI
jupyter nbconvert --to notebook --execute notebooks/desafio.ipynb --output /tmp/desafio-executado.ipynb
```

## Regras

- Código, docstrings, mensagens e documentação em **português**; termos consagrados
  (`GMM`, `BIC`, `AIC`, `LOF`, `ROC-AUC`, `PR-AUC`) ficam em inglês.
- Type hints em toda função pública; `from __future__ import annotations` no topo.
- Determinismo: `random_state`/`semente` explícitos em todo sorteio. LOF/Isolation Forest são
  determinísticos com a semente dada.
- **Nunca** usar os rótulos no ajuste: eles entram só na avaliação (métricas e gráficos).
- Critérios de informação (BIC/AIC) são **minimizados**; qualquer código que os maximize está
  errado.
- O enunciado pede **Optuna**: o GMM é otimizado com `TPESampler` (semente 42, 60 trials por
  estudo) minimizando BIC, sem usar os rótulos. A varredura exaustiva de 40 combinações fica como
  verificação independente do ótimo encontrado.
- Em detecção de anomalias, reportar sempre precisão **e** recall (ou ROC-AUC/PR-AUC); recall
  isolado não compara modelos.
- A EDA também não usa os rótulos (exceto na avaliação/visualização explicitamente marcada).
- Mudança de comportamento exige teste em `tests/test_<modulo>.py`.
- Figuras e relatório são **versionados** (`reports/`) — regenere com `python -m gmm_anomalias`.

## Estrutura

```text
src/gmm_anomalias/
  dados.py       # Iris (sklearn) + validação do Pulsar
  perfil.py      # EDA: qualidade, tipos, descritivas e correlações
  preparo.py     # z-score e PCA
  gmm.py         # varredura BIC/AIC, alinhamento húngaro; ajuste e métricas
  otimizacao.py  # Optuna: busca de hiperparâmetros do GMM minimizando BIC
  anomalias.py   # LOF/IF/OCSVM, scores, métricas, holdout
  graficos.py    # 15 figuras do relatório
  relatorio.py   # Markdown
  cli.py         # python -m gmm_anomalias
tests/           # pytest, sem rede
notebooks/       # desafio.ipynb executado; a CI reexecuta do início ao fim
reports/         # relatório, 14 CSVs e 15 figuras versionados
data/            # dataset oficial de pulsares
docs/            # auditoria da resolução oficial
```

## Armadilhas conhecidas

- A CI exige exatamente 15 figuras e 14 CSVs em `reports/`; ao adicionar artefatos, atualize o
  workflow e o README.
- Links de figuras no `reports/relatorio.md` são relativos a `reports/` (`figuras/...`).
- O notebook chama a pipeline completa (inclusive Optuna com 60 trials); ele demora ~25 s.
- O Iris do `load_iris()` contém uma linha duplicada; a EDA reporta isso, não "corrija" os dados.

## Antes de concluir uma tarefa

Rode `pytest` e `ruff check .`. Se a pipeline mudou, regenere `reports/` e atualize o README
(tabelas do achado principal).
