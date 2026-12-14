import numpy as np
import pytest

from gmm_anomalias.anomalias import (
    MODELOS,
    baseline_supervisionado,
    comparar_modelos,
    holdout,
    limiar_de_contaminacao,
    matriz_confusao_anomalia,
    melhor_f1,
    metricas,
    perfil_anomalias,
    pontuar,
    varredura_contaminacao,
    varredura_vizinhos,
)
from gmm_anomalias.dados import FEATURES_PULSAR


@pytest.fixture(scope="module")
def scores(x_pulsar, y_pulsar):
    prevalencia = float(np.mean(y_pulsar))
    return {modelo: pontuar(modelo, x_pulsar, contaminacao=prevalencia) for modelo in MODELOS}


class TestPontuar:
    def test_formato(self, scores, y_pulsar):
        for modelo in MODELOS:
            assert scores[modelo].shape == (len(y_pulsar),)
            assert np.isfinite(scores[modelo]).all()

    def test_modelo_invalido(self, x_pulsar):
        with pytest.raises(ValueError):
            pontuar("KNN", x_pulsar)

    def test_isolation_forest_supera_lof(self, scores, y_pulsar):
        from sklearn.metrics import roc_auc_score

        assert roc_auc_score(y_pulsar, scores["IsolationForest"]) > 0.85
        assert roc_auc_score(y_pulsar, scores["LOF"]) < 0.7


class TestMetricas:
    def test_limiar_marca_a_fracao_pedida(self):
        scores = np.arange(100, dtype=float)
        limiar = limiar_de_contaminacao(scores, 0.1)
        assert (scores >= limiar).mean() == pytest.approx(0.1)

    def test_contaminacao_invalida(self):
        with pytest.raises(ValueError):
            limiar_de_contaminacao(np.arange(10.0), 0)
        with pytest.raises(ValueError):
            limiar_de_contaminacao(np.arange(10.0), 1.5)

    def test_intervalos(self, scores, y_pulsar):
        prevalencia = float(np.mean(y_pulsar))
        resultado = metricas(y_pulsar, scores["IsolationForest"], prevalencia)
        assert 0 <= resultado["precisao"] <= 1
        assert 0 <= resultado["recall"] <= 1
        assert resultado["f1"] <= resultado["melhor_f1"] + 1e-9
        assert 0.5 <= resultado["roc_auc"] <= 1
        assert 0 <= resultado["pr_auc"] <= 1

    def test_precisao_e_recall_iguais_na_prevalencia(self, scores, y_pulsar):
        # marcando exatamente a prevalência, TP/previstos == TP/reais
        prevalencia = float(np.mean(y_pulsar))
        resultado = metricas(y_pulsar, scores["IsolationForest"], prevalencia)
        assert resultado["precisao"] == pytest.approx(resultado["recall"])

    def test_melhor_f1_de_score_perfeito(self):
        y = np.array([0, 0, 0, 1, 1])
        score = np.array([0.1, 0.2, 0.3, 0.9, 1.0])
        f1, _ = melhor_f1(y, score)
        assert f1 == pytest.approx(1.0)

    def test_melhor_f1_de_score_aleatorio(self):
        rng = np.random.default_rng(0)
        y = np.array([0] * 90 + [1] * 10)
        score = rng.random(100)
        f1, _ = melhor_f1(y, score)
        assert f1 < 0.5


class TestComparacoes:
    def test_comparar_modelos(self, x_pulsar, y_pulsar):
        tabela = comparar_modelos(x_pulsar, y_pulsar)
        assert len(tabela) == 3
        assert tabela.iloc[0]["modelo"] == "IsolationForest"
        assert tabela["roc_auc"].between(0.5, 1).all()
        assert tabela["contaminacao"].nunique() == 1

    def test_varredura_contaminacao(self, scores, y_pulsar):
        tabela = varredura_contaminacao(y_pulsar, scores["IsolationForest"])
        assert len(tabela) == 8
        assert tabela["contaminacao"].is_monotonic_increasing
        assert tabela["recall"].is_monotonic_increasing

    def test_varredura_vizinhos(self, x_pulsar, y_pulsar):
        tabela = varredura_vizinhos(x_pulsar, y_pulsar, valores=(5, 20, 50))
        assert list(tabela["n_neighbors"]) == [5, 20, 50]
        assert tabela["roc_auc"].between(0.4, 0.9).all()

    def test_perfil_anomalias(self, pulsar, scores, y_pulsar):
        prevalencia = float(np.mean(y_pulsar))
        tabela = perfil_anomalias(
            pulsar, list(FEATURES_PULSAR), scores["IsolationForest"], prevalencia
        )
        assert len(tabela) == 8
        assert tabela["diferenca_padronizada"].is_monotonic_decreasing
        assert tabela["diferenca_padronizada"].notna().all()

    def test_holdout(self, x_pulsar, y_pulsar):
        tabela = holdout(x_pulsar, y_pulsar)
        assert len(tabela) == 3
        assert set(tabela["modelo"]) == set(MODELOS)
        assert tabela["roc_auc"].between(0.5, 1).all()


class TestConfusaoEBaseline:
    def test_matriz_de_confusao_soma_o_total(self, scores, y_pulsar):
        prevalencia = float(np.mean(y_pulsar))
        matriz = matriz_confusao_anomalia(y_pulsar, scores["IsolationForest"], prevalencia)
        assert matriz.shape == (2, 2)
        assert int(matriz.to_numpy().sum()) == len(y_pulsar)
        # a diagonal representa os acertos: ~0,65 de recall * 1639 pulsares
        assert int(matriz.iloc[1, 1]) > 900

    def test_verdaeiros_positivos_batem_com_o_recall(self, scores, y_pulsar):
        prevalencia = float(np.mean(y_pulsar))
        matriz = matriz_confusao_anomalia(y_pulsar, scores["IsolationForest"], prevalencia)
        resultado = metricas(y_pulsar, scores["IsolationForest"], prevalencia)
        assert int(matriz.iloc[1, 1]) / int(y_pulsar.sum()) == pytest.approx(resultado["recall"])

    def test_baseline_supervisionado(self, x_pulsar, y_pulsar):
        tabela = baseline_supervisionado(x_pulsar, y_pulsar)
        assert len(tabela) == 2
        assert set(tabela["modelo"]) == {"Regressão logística", "HistGradientBoosting"}
        assert tabela["roc_auc"].between(0.9, 1.0).all()
        assert (tabela["roc_auc"] > 0.95).all()
        assert (tabela["pr_auc"] > 0.85).all()
        # o teto supervisionado precisa superar o melhor não supervisionado
        melhor_nao = comparar_modelos(x_pulsar, y_pulsar).iloc[0]["roc_auc"]
        assert tabela["roc_auc"].max() > melhor_nao
