# AGENTS.md

Instruções para agentes de código que trabalharem neste repositório.

## Comandos

```bash
pip install -e ".[dev]"   # instala com dependências de desenvolvimento
pytest                    # testes
ruff check .              # lint
ruff format .             # formata
python -m gmm_anomalias   # pipeline completa: figuras + relatório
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
- Em detecção de anomalias, reportar sempre precisão **e** recall (ou ROC-AUC/PR-AUC); recall
  isolado não compara modelos.
- Mudança de comportamento exige teste em `tests/test_<modulo>.py`.
- Figuras e relatório são **versionados** (`reports/`) — regenere com `python -m gmm_anomalias`.

## Estrutura

```text
src/gmm_anomalias/
  dados.py       # Iris (sklearn) + validação do Pulsar
  preparo.py     # z-score e PCA
  gmm.py         # varredura BIC/AIC, alinhamento húngaro
  anomalias.py   # LOF/IF/OCSVM, scores, métricas, holdout
  graficos.py    # figuras do relatório
  relatorio.py   # Markdown
  cli.py         # python -m gmm_anomalias
tests/           # pytest, sem rede
reports/         # relatório, CSVs e figuras
data/            # dataset oficial de pulsares
docs/            # auditoria da resolução oficial
```

## Antes de concluir uma tarefa

Rode `pytest` e `ruff check .`. Se a pipeline mudou, regenere `reports/` e atualize o README
(tabelas do achado principal).
