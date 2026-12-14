import numpy as np
import pytest

from gmm_anomalias.gmm import (
    COVARIANCIAS,
    ajustar,
    alinhar_rotulos,
    avaliar,
    kmeans_baseline,
    matriz_confusao_alinhada,
    medias_componentes,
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


class TestConfusaoEComponentes:
    def test_matriz_de_confusao_soma_o_total(self, x_iris, y_iris):
        nomes = ("setosa", "versicolor", "virginica")
        modelo = ajustar(x_iris, 3, "full", semente=42)
        matriz = matriz_confusao_alinhada(y_iris, modelo.predict(x_iris), nomes)
        assert matriz.shape == (3, 3)
        assert int(matriz.to_numpy().sum()) == 150
        assert list(matriz.index) == [f"real: {n}" for n in nomes]
        assert int(matriz.to_numpy().trace()) == 145

    def test_medias_dos_componentes_em_unidades_originais(self, flores, x_iris):
        from gmm_anomalias.dados import COLUNAS_IRIS

        bruto = flores[list(COLUNAS_IRIS)].to_numpy(dtype=float)
        modelo = ajustar(x_iris, 3, "full", semente=42)
        tabela = medias_componentes(modelo, bruto.mean(axis=0), bruto.std(axis=0), COLUNAS_IRIS)
        assert tabela.shape == (3, 4)
        assert list(tabela.columns) == list(COLUNAS_IRIS)
        # a média das médias dos componentes, ponderada ou não, fica perto da média geral
        assert tabela.to_numpy().min() > 0
        assert tabela.to_numpy().max() < 10
        # um componente é claramente a setosa (pétala curta)
        assert tabela["petal length (cm)"].min() < 2.0
