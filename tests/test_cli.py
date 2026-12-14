from pathlib import Path

import pytest

from gmm_anomalias.cli import executar, main

RAIZ = Path(__file__).resolve().parents[1]
PULSAR = RAIZ / "data" / "pulsar.csv"


@pytest.fixture(scope="module")
def rodada(tmp_path_factory):
    raiz = tmp_path_factory.mktemp("projeto")
    resumo = executar(pulsar=PULSAR, raiz=raiz, figuras=False)
    return raiz, resumo


class TestPipeline:
    def test_gera_artefatos(self, rodada):
        _, resumo = rodada
        for chave in (
            "relatorio",
            "gmm_varredura",
            "anomalias_modelos",
            "anomalias_holdout",
            "anomalias_contaminacao",
            "anomalias_vizinhos",
            "anomalias_perfil",
        ):
            assert Path(resumo[chave]).exists(), chave

    def test_resumo_gmm(self, rodada):
        _, resumo = rodada
        assert resumo["k_bic"] == 2
        assert resumo["k_aic"] == 10
        assert resumo["metricas_gmm_k3"]["acuracia_alinhada"] > 0.95
        assert resumo["metricas_gmm_k3"]["ari"] > 0.85
        assert resumo["metricas_kmeans"]["ari"] < resumo["metricas_gmm_k3"]["ari"]

    def test_resumo_anomalias(self, rodada):
        _, resumo = rodada
        assert resumo["prevalencia"] == pytest.approx(1639 / 17898)
        melhor = resumo["comparacao"].iloc[0]
        assert melhor["modelo"] == "IsolationForest"
        assert melhor["roc_auc"] > 0.85
        assert len(resumo["holdout"]) == 3

    def test_relatorio_tem_secoes(self, rodada):
        _, resumo = rodada
        texto = Path(resumo["relatorio"]).read_text(encoding="utf-8")
        for secao in (
            "## Resumo",
            "## Parte 1 — GMM nas flores (Iris)",
            "## Parte 2 — Detecção de anomalias no Pulsar",
            "### Seleção de modelo",
            "### Comparação dos modelos",
            "### Generalização (holdout 70/30)",
            "### Ponto de operação (LOF)",
            "## Limitações",
        ):
            assert secao in texto

    def test_pulsar_inexistente(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            executar(pulsar=tmp_path / "nao.csv", raiz=tmp_path, figuras=False)


class TestCli:
    def test_main_imprime_resumo(self, tmp_path, capsys):
        codigo = main(["--raiz", str(tmp_path), "--pulsar", str(PULSAR), "--sem-figuras"])
        saida = capsys.readouterr().out
        assert codigo == 0
        assert "GMM: BIC escolhe k=2" in saida
        assert "ROC-AUC=" in saida
        assert "relatório:" in saida

    def test_main_com_arquivo_invalido(self, tmp_path, capsys):
        assert main(["--raiz", str(tmp_path), "--pulsar", "nao_existe.csv"]) == 2
        assert "erro" in capsys.readouterr().out

    def test_versao(self, capsys):
        assert main(["--version"]) == 0
        assert "0.1.0" in capsys.readouterr().out
