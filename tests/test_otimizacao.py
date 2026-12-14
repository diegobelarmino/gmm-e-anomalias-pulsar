import numpy as np
import pytest

from gmm_anomalias.gmm import COVARIANCIAS, melhor_por, varredura_gmm
from gmm_anomalias.otimizacao import (
    MAX_COMPONENTES,
    MIN_COMPONENTES,
    REG_COVAR_MAX,
    REG_COVAR_MIN,
    ResultadoOtimizacao,
    otimizar_gmm,
    treinar_com_melhores,
)


@pytest.fixture(scope="module")
def estudo_livre(x_iris):
    return otimizar_gmm(x_iris, n_components=None, n_trials=60, semente=42)


@pytest.fixture(scope="module")
def estudo_k3(x_iris):
    return otimizar_gmm(x_iris, n_components=3, n_trials=60, semente=42)


class TestOtimizacao:
    def test_estudo_livre_encontra_dois_componentes(self, estudo_livre):
        assert isinstance(estudo_livre, ResultadoOtimizacao)
        assert estudo_livre.direcao == "minimize"
        assert estudo_livre.n_trials == 60
        assert estudo_livre.melhores_parametros["n_components"] == 2
        assert estudo_livre.melhores_parametros["covariance_type"] == "full"

    def test_estudo_livre_igual_ao_minimo_da_grade(self, estudo_livre, x_iris):
        grade = varredura_gmm(x_iris)
        minimo = float(melhor_por(grade, "bic")["bic"])
        assert estudo_livre.melhor_valor == pytest.approx(minimo, abs=1e-2)
        assert estudo_livre.melhor_valor < 900

    def test_estudo_k3_fixo(self, estudo_k3):
        assert estudo_k3.melhores_parametros["n_components"] == 3
        assert estudo_k3.melhores_parametros["covariance_type"] == "full"
        assert all(linha["n_components"] == 3 for _, linha in estudo_k3.tabela.iterrows())
        assert estudo_k3.melhor_valor == pytest.approx(801.55, abs=0.1)

    def test_tabela_trials(self, estudo_livre):
        tabela = estudo_livre.tabela
        assert len(tabela) == 60
        esperado = {
            "trial",
            "n_components",
            "covariance_type",
            "reg_covar",
            "bic",
            "melhor_ate_aqui",
        }
        assert esperado <= set(tabela.columns)
        assert set(tabela["covariance_type"]) <= set(COVARIANCIAS)
        assert tabela["n_components"].between(MIN_COMPONENTES, MAX_COMPONENTES).all()
        assert tabela["reg_covar"].between(REG_COVAR_MIN, REG_COVAR_MAX).all()
        assert np.isfinite(tabela["bic"]).all()
        assert tabela["melhor_ate_aqui"].is_monotonic_decreasing
        melhor_trial = int(tabela.loc[tabela["bic"].idxmin(), "trial"])
        assert melhor_trial == estudo_livre.melhor_trial
        assert float(tabela["bic"].min()) == pytest.approx(estudo_livre.melhor_valor)

    def test_treinar_com_melhores(self, x_iris, y_iris, estudo_k3):
        from gmm_anomalias.gmm import avaliar

        modelo = treinar_com_melhores(x_iris, estudo_k3, semente=42)
        assert modelo.n_components == 3
        assert modelo.covariance_type == "full"
        metricas = avaliar(x_iris, y_iris, modelo.predict(x_iris), modelo.predict_proba(x_iris))
        assert metricas["acuracia_alinhada"] > 0.95
        assert metricas["ari"] > 0.85

    def test_estudo_com_menos_trials(self, x_iris):
        resultado = otimizar_gmm(x_iris, n_components=3, n_trials=8, semente=7)
        assert resultado.n_trials == 8
        assert len(resultado.tabela) == 8
        assert np.isfinite(resultado.melhor_valor)

    def test_determinismo_com_mesma_semente(self, x_iris):
        primeiro = otimizar_gmm(x_iris, n_components=3, n_trials=10, semente=123)
        segundo = otimizar_gmm(x_iris, n_components=3, n_trials=10, semente=123)
        assert primeiro.melhores_parametros == segundo.melhores_parametros
        assert primeiro.melhor_valor == pytest.approx(segundo.melhor_valor)
        assert primeiro.tabela["bic"].tolist() == pytest.approx(segundo.tabela["bic"].tolist())

    def test_entradas_invalidas(self, x_iris):
        with pytest.raises(ValueError):
            otimizar_gmm(x_iris, n_trials=0)
        with pytest.raises(ValueError):
            otimizar_gmm(x_iris, n_components=0, n_trials=5)
        with pytest.raises(ValueError):
            otimizar_gmm(np.array([1.0, 2.0]), n_trials=5)
