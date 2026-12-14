import numpy as np
import pandas as pd
import pytest

from gmm_anomalias.dados import COLUNAS_IRIS, FEATURES_PULSAR
from gmm_anomalias.perfil import (
    amplitude_relativa,
    correlacoes,
    descritivas,
    pares_correlacao,
    resumo_qualidade,
    tipos_colunas,
)


class TestQualidade:
    def test_iris(self, flores):
        qualidade = resumo_qualidade(flores)
        assert qualidade["linhas"] == 150
        assert qualidade["colunas"] == 6
        assert qualidade["valores_ausentes"] == 0
        # O Iris do scikit-learn tem uma linha repetida (features e rótulo iguais).
        assert qualidade["duplicatas"] == 1
        assert qualidade["memoria_kb"] > 0

    def test_pulsar(self, pulsar):
        qualidade = resumo_qualidade(pulsar)
        assert qualidade["linhas"] == 17898
        assert qualidade["colunas"] == 9
        assert qualidade["valores_ausentes"] == 0
        assert qualidade["duplicatas"] == 0

    def test_dataframe_vazio(self):
        with pytest.raises(ValueError):
            resumo_qualidade(pd.DataFrame())

    def test_tipos_colunas(self, flores):
        tipos = tipos_colunas(flores)
        assert len(tipos) == 6
        assert list(tipos.columns) == ["coluna", "tipo", "nao_nulos", "ausentes"]
        assert tipos["ausentes"].sum() == 0
        tipo_nome = tipos.loc[tipos["coluna"] == "target_name", "tipo"].iloc[0]
        assert tipo_nome in {"object", "str"}


class TestDescritivas:
    def test_iris(self, flores):
        tabela = descritivas(flores, list(COLUNAS_IRIS))
        assert len(tabela) == 4
        assert list(tabela["variavel"]) == list(COLUNAS_IRIS)
        esperado = flores["sepal length (cm)"].mean()
        assert tabela.loc[0, "media"] == pytest.approx(esperado)
        assert tabela["n"].tolist() == [150] * 4
        assert (tabela["q1"] <= tabela["mediana"]).all()
        assert (tabela["mediana"] <= tabela["q3"]).all()

    def test_pulsar(self, pulsar):
        tabela = descritivas(pulsar, [*FEATURES_PULSAR, "target_class"])
        assert len(tabela) == 9
        assert tabela["assimetria"].notna().all()
        assert tabela["curtose"].notna().all()
        assert tabela["minimo"].le(tabela["maximo"]).all()

    def test_coluna_ausente(self, flores):
        with pytest.raises(ValueError, match="Colunas ausentes"):
            descritivas(flores, ["nao existe"])


class TestCorrelacoes:
    def test_iris_simetrica_diagonal_um(self, flores):
        matriz = correlacoes(flores, list(COLUNAS_IRIS))
        assert matriz.shape == (4, 4)
        assert np.allclose(np.diag(matriz), 1.0)
        assert np.allclose(matriz, matriz.T)
        assert -1 <= matriz.to_numpy().min() <= matriz.to_numpy().max() <= 1

    def test_pulsar_pares_ordenados(self, pulsar):
        matriz = correlacoes(pulsar, list(FEATURES_PULSAR))
        pares = pares_correlacao(matriz, top=6)
        assert len(pares) == 6
        assert list(pares.columns) == ["variavel_1", "variavel_2", "correlacao"]
        assert pares["correlacao"].abs().is_monotonic_decreasing
        assert not (pares["variavel_1"] == pares["variavel_2"]).any()

    def test_pares_top_invalido(self, flores):
        matriz = correlacoes(flores, list(COLUNAS_IRIS))
        with pytest.raises(ValueError):
            pares_correlacao(matriz, top=0)

    def test_pares_uma_variavel(self):
        matriz = pd.DataFrame({"a": [1.0, 2.0, 3.0]}).corr()
        pares = pares_correlacao(matriz)
        assert pares.empty
        assert list(pares.columns) == ["variavel_1", "variavel_2", "correlacao"]

    def test_coluna_ausente(self, flores):
        with pytest.raises(ValueError, match="Colunas ausentes"):
            correlacoes(flores, ["nao existe"])

    def test_amplitude_relativa(self, pulsar):
        razoes = amplitude_relativa(pulsar, list(FEATURES_PULSAR))
        assert len(razoes) == 8
        assert (razoes > 1).all()
        assert razoes.name == "razao_max_min"
