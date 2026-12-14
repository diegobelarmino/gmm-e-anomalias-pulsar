import numpy as np
import pytest

from gmm_anomalias.dados import (
    ALVO_PULSAR,
    COLUNAS_IRIS,
    FEATURES_PULSAR,
    SchemaError,
    carregar_pulsar,
    resumo_binario,
    validar_pulsar,
)
from gmm_anomalias.preparo import padronizar, reduzir_pca


class TestIris:
    def test_formato(self, flores):
        assert flores.shape == (150, 6)
        assert set(flores["target_name"]) == {"setosa", "versicolor", "virginica"}
        assert list(flores.columns[:4]) == list(COLUNAS_IRIS)

    def test_balanceado(self, flores):
        assert (flores["target"].value_counts() == 50).all()


class TestPulsar:
    def test_dataset_oficial(self, pulsar):
        assert pulsar.shape == (17898, 9)
        assert list(pulsar.columns) == [*FEATURES_PULSAR, ALVO_PULSAR]
        assert set(pulsar[ALVO_PULSAR]) == {0, 1}

    def test_coluna_ausente(self, pulsar):
        with pytest.raises(SchemaError, match="ausentes"):
            validar_pulsar(pulsar.drop(columns=[FEATURES_PULSAR[0]]))

    def test_classe_invalida(self, pulsar):
        estragado = pulsar.copy()
        estragado.loc[0, ALVO_PULSAR] = 2
        with pytest.raises(SchemaError, match="fora de"):
            validar_pulsar(estragado)

    def test_valor_ausente(self, pulsar):
        estragado = pulsar.copy()
        estragado.loc[0, FEATURES_PULSAR[3]] = None
        with pytest.raises(SchemaError, match="ausentes"):
            validar_pulsar(estragado)

    def test_base_pequena(self, pulsar):
        with pytest.raises(SchemaError, match="100 linhas"):
            validar_pulsar(pulsar.head(50))

    def test_uma_classe_so(self, pulsar):
        estragado = pulsar.copy()
        estragado[ALVO_PULSAR] = 0
        with pytest.raises(SchemaError, match="duas classes"):
            validar_pulsar(estragado)

    def test_arquivo_inexistente(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            carregar_pulsar(tmp_path / "nao.csv")

    def test_resumo_binario(self, pulsar):
        tabela = resumo_binario(pulsar)
        assert len(tabela) == 2
        assert tabela["n"].sum() == 17898
        assert tabela["proporcao"].sum() == pytest.approx(1.0)
        assert tabela.loc[tabela[ALVO_PULSAR] == 1, "proporcao"].iloc[0] == pytest.approx(
            1639 / 17898
        )


class TestPreparo:
    def test_padronizacao(self, x_iris, x_pulsar):
        for matriz in (x_iris, x_pulsar):
            assert np.allclose(matriz.mean(axis=0), 0, atol=1e-9)
            assert np.allclose(matriz.std(axis=0), 1, atol=1e-6)

    def test_padronizar_exige_2d(self):
        with pytest.raises(ValueError):
            padronizar(np.array([1.0, 2.0]))

    def test_pca(self, x_iris):
        coords, variancia = reduzir_pca(x_iris, 2)
        assert coords.shape == (150, 2)
        assert variancia.shape == (2,)
        assert 0.5 < variancia.sum() <= 1

    def test_pca_invalido(self, x_iris):
        with pytest.raises(ValueError):
            reduzir_pca(x_iris, 0)
        with pytest.raises(ValueError):
            reduzir_pca(x_iris, 99)
