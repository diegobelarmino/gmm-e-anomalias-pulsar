import numpy as np

from gmm_anomalias.anomalias import pontuar
from gmm_anomalias.dados import COLUNAS_IRIS, FEATURES_PULSAR
from gmm_anomalias.graficos import (
    anomalias_pca,
    gmm_optuna,
    iris_eda,
    pulsar_correlacao,
    pulsar_distribuicoes,
)
from gmm_anomalias.otimizacao import otimizar_gmm
from gmm_anomalias.preparo import reduzir_pca


class TestNovasFiguras:
    def test_iris_eda(self, flores, tmp_path):
        caminho = iris_eda(flores, COLUNAS_IRIS, tmp_path / "iris_eda.png")
        assert caminho.exists() and caminho.stat().st_size > 10_000

    def test_pulsar_eda(self, pulsar, tmp_path):
        caminho_dist = pulsar_distribuicoes(
            pulsar, FEATURES_PULSAR, tmp_path / "pulsar_distribuicoes.png"
        )
        caminho_corr = pulsar_correlacao(
            pulsar, FEATURES_PULSAR, tmp_path / "pulsar_correlacao.png"
        )
        assert caminho_dist.exists() and caminho_dist.stat().st_size > 10_000
        assert caminho_corr.exists() and caminho_corr.stat().st_size > 10_000

    def test_gmm_optuna(self, x_iris, tmp_path):
        livre = otimizar_gmm(x_iris, n_components=None, n_trials=12, semente=42)
        k3 = otimizar_gmm(x_iris, n_components=3, n_trials=12, semente=42)
        caminho = gmm_optuna(livre.tabela, k3.tabela, tmp_path / "gmm_optuna.png")
        assert caminho.exists() and caminho.stat().st_size > 10_000

    def test_anomalias_pca(self, x_pulsar, y_pulsar, tmp_path):
        coords, variancia = reduzir_pca(x_pulsar, 2)
        scores = pontuar("LOF", x_pulsar, contaminacao=float(np.mean(y_pulsar)))
        caminho = anomalias_pca(
            coords,
            variancia,
            y_pulsar,
            scores,
            float(np.mean(y_pulsar)),
            tmp_path / "anomalias_pca.png",
        )
        assert caminho.exists() and caminho.stat().st_size > 10_000
