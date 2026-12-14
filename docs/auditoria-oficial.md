# Auditoria da resolução oficial — GMM + anomalias

Notebooks oficiais em
[`rocketseat-education/Desenvolvimento-de-IA`](https://github.com/rocketseat-education/Desenvolvimento-de-IA/tree/HEAD/ia-para-produtos-desafio-nao-supervisionado-topicos-complementares):

- `desafio_gmm.ipynb` — clusterização das flores (Iris)
- `desafio_deteccao_anomalia.ipynb` — LOF no Pulsar

A auditoria usa execução própria dos mesmos dados e leitura do código dos notebooks.

## Achado 1 — o GMM maximiza o BIC

Célula 14 do notebook:

```python
def gmm_objective(trial):
    ...
    return bic_gmm


estudo_gmm = optuna.create_study(direction="maximize", sampler=sampler)
```

**BIC é um critério de informação: menor é melhor** (mais verossimilhança, mais penalidade por
parâmetro). Com `direction='maximize'`, o Optuna escolhe o modelo com o **maior** BIC — o pior da
grade. O log do próprio notebook confirma: entre os trials exibidos, o “melhor” valor é
`1227,15` (k=3, spherical), que é o **maior** BIC da lista (os outros ficam entre 838 e 1075).

Consequência prática: o modelo entregue é `spherical` com k=3 — que, por sorte, ainda é um recorte
razoável do Iris, mas foi escolhido pelo critério invertido. Nos nossos dados, o BIC mínimo é
**k=2, covariância full (794,71)**; em k=3 o BIC sobe para 801,55 (~1%).

Comparação de acurácia alinhada no mesmo recorte:

| Modelo | ARI | Acurácia |
| --- | ---: | ---: |
| GMM k=3, full (nosso) | 0,904 | 0,967 |
| GMM k=3, spherical (escolhido pela oficial ao maximizar BIC) | 0,620 | 0,833 |
| KMeans k=3 | 0,620 | 0,833 |

O nosso projeto corrige a direção do critério e usa **Optuna** de verdade na otimização
(`TPESampler`, minimizando BIC, sem rótulos), com uma varredura exaustiva de 40 combinações como
verificação independente do ótimo encontrado.

## Achado 2 — o “recall” do LOF mede o inverso do recall

Células 17–19 do notebook de anomalias:

```python
y_true = y.map(lambda x: -1 if x == 0 else 1)
...
lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=0.1)
y_pred = lof.fit_predict(X_transformed)  # -1 = anomalia, 1 = normal
return recall_score(y_true, y_pred)
```

O mapeamento deixa `1` = **pulsar**. O `y_pred` do LOF usa `1` = **normal**. `recall_score` com
`pos_label=1` calcula:

```
P(predição = 1 | verdadeiro = 1) = P(classificado como normal | é pulsar)
```

Ou seja, o notebook **maximiza a taxa de pulsares que passam como normais** — quanto maior, pior a
detecção. O “melhor recall = 0,840” do notebook significa que ~16,0% dos pulsares foram detectados
como anomalia.

Nosso LOF, com o mesmo estimador e limiar na prevalência real, detecta **15,1%** dos pulsares —
número compatível com os ~16,0% que a métrica invertida da oficial deixa passar. A conta fecha.

## Achado 3 — avaliação incompleta

| Item | Oficial | Este projeto |
| --- | --- | --- |
| Otimização do GMM | Optuna `GridSampler` com `direction="maximize"` no BIC (escolhe o pior) | Optuna `TPESampler` minimizando BIC (estudo livre + k=3 fixo) e grade exaustiva de verificação |
| EDA | só `info`/`head`/`describe` | qualidade, tipos, nulos, duplicatas, descritivas, distribuição e correlações nas duas bases |
| Ponto de operação | `contamination=0.1` fixo (prevalência real: 9,16%) | prevalência real + varredura 2%–20% |
| Métricas | só recall (invertido) | precisão, recall, F1, melhor F1, ROC-AUC, PR-AUC |
| Comparação de modelos | só LOF | LOF + Isolation Forest + OneClassSVM |
| Generalização | nenhuma (ajusta e avalia na mesma base) | holdout 70/30 com escores de novidade |
| Interpretação | nenhuma | perfil padronizado e projeção PCA das anomalias |
| Testes / CI | nenhum | 72 testes, ruff, CI em 3 versões |

## Achado 4 — resíduos de cópia

- o dataframe é chamado `df_churn` (o desafio é pulsar, não churn);
- o notebook de GMM tem células de EDA de outro desafio (cosméticos), com `px.histogram` em
  variáveis que não existem ali;
- nenhum dos dois notebooks termina com conclusão.

## Veredito

O projeto é **mais completo e correto** que a resolução: os dois critérios centrais (BIC e recall)
estão invertidos na oficial, e a avaliação não mede o que diz medir. Nossa entrega corrige os dois,
usa Optuna corretamente, faz EDA, compara três modelos, mede generalização e interpreta as
anomalias — além de 72 testes e CI em três versões do Python.
