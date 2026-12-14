import numpy as np
import pytest

from gmm_anomalias.gmm import (
    COVARIANCIAS,
    ajustar,
    alinhar_rotulos,
    avaliar,
    kmeans_baseline,
    melhor_por,
    varredura_gmm,
)


@pytest.fixture(scope="module")
def varredura(x_iris):
    return varredura_gmm(x_iris, componentes=range(1, 11), covariancias=COVARIANCIAS, semente=42)


class TestVarredura:
    def test_tamanho(self, varredura):
        assert len(varredura) == 40
        assert {"componentes", "covariancia", "bic", "aic", "convergiu"} <= set(varredura.columns)
        assert varredura["convergiu"].all()

    def test_bic_escolhe_dois_componentes(self, varredura):
        melhor = melhor_por(varredura, "bic")
        assert int(melhor["componentes"]) == 2
        assert melhor["covariancia"] == "full"
        assert melhor["bic"] < 900

    def test_aic_vai_ao_limite_da_grade(self, varredura):
        melhor = melhor_por(varredura, "aic")
        assert int(melhor["componentes"]) == 10

    def test_k3_fica_proximo_do_bic_minimo(self, varredura):
        bic2 = varredura.query("componentes == 2 and covariancia == 'full'")["bic"].iloc[0]
        bic3 = varredura.query("componentes == 3 and covariancia == 'full'")["bic"].iloc[0]
        assert bic3 > bic2
        assert bic3 < bic2 * 1.02

    def test_criterio_invalido(self, varredura):
        with pytest.raises(ValueError):
            melhor_por(varredura, "rmse")


class TestAlinhamento:
    def test_permutacao_perfeita(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([2, 2, 0, 0, 1, 1])
        alinhado = alinhar_rotulos(y_true, y_pred)
        assert np.array_equal(alinhado, y_true)

    def test_numero_diferente_de_clusters_usa_majoritaria(self):
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 0, 1])
        alinhado = alinhar_rotulos(y_true, y_pred)
        assert np.array_equal(alinhado, np.array([0, 0, 0, 1]))


class TestAvaliacao:
    def test_gmm_k3_recupera_bem_as_especies(self, x_iris, y_iris):
        modelo = ajustar(x_iris, 3, "full", semente=42)
        rotulos = modelo.predict(x_iris)
        resultado = avaliar(x_iris, y_iris, rotulos, modelo.predict_proba(x_iris))
        assert resultado["ari"] > 0.85
        assert resultado["acuracia_alinhada"] > 0.95
        assert resultado["pct_confiaveis"] > 90

    def test_gmm_k3_melhor_que_kmeans(self, x_iris, y_iris):
        modelo = ajustar(x_iris, 3, "full", semente=42)
        gmm_metricas = avaliar(x_iris, y_iris, modelo.predict(x_iris))
        kmeans = kmeans_baseline(x_iris, y_iris, 3)
        assert gmm_metricas["ari"] > kmeans["ari"]
        assert gmm_metricas["acuracia_alinhada"] > kmeans["acuracia_alinhada"]

    def test_componentes_e_covariancia_invalidos(self, x_iris):
        with pytest.raises(ValueError):
            ajustar(x_iris, 0)
        with pytest.raises(ValueError):
            ajustar(x_iris, 3, "magia")
