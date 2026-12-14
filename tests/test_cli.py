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
            "gmm_otimizacao_livre",
            "gmm_otimizacao_k3",
            "iris_descritivas",
            "pulsar_descritivas",
            "anomalias_modelos",
            "anomalias_holdout",
            "anomalias_contaminacao",
            "anomalias_vizinhos",
            "anomalias_perfil",
            "gmm_confusao",
            "gmm_componentes",
            "anomalias_confusao",
            "baseline_supervisionado",
        ):
            assert Path(resumo[chave]).exists(), chave

    def test_resumo_gmm(self, rodada):
        _, resumo = rodada
        assert resumo["k_bic"] == 2
        assert resumo["k_aic"] == 10
        assert resumo["metricas_gmm_k3"]["acuracia_alinhada"] > 0.95
        assert resumo["metricas_gmm_k3"]["ari"] > 0.85
        assert resumo["metricas_kmeans"]["ari"] < resumo["metricas_gmm_k3"]["ari"]
        assert resumo["optuna_livre"]["n_components"] == 2
        assert resumo["optuna_livre"]["covariance_type"] == "full"
        assert resumo["optuna_k3"]["covariance_type"] == "full"
        assert resumo["optuna_livre"]["direcao"] == "minimize"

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
            "### Dataset e EDA",
            "### Otimização de hiperparâmetros com Optuna",
            "## Parte 2 — Detecção de anomalias no Pulsar",
            "### Seleção de modelo",
            "### Comparação dos modelos",
            "### Visualização das anomalias marcadas pelo LOF",
            "### Generalização (holdout 70/30)",
            "### Ponto de operação (LOF)",
            "## Limitações",
            "Matriz de confusão do GMM",
            "Médias dos componentes em unidades originais",
            "### Melhor modelo: IsolationForest",
            "### Teto supervisionado (mesmo split 70/30)",
        ):
            assert secao in texto
        assert "Optuna" in texto
        assert "reg_covar" in texto
        assert resumo["melhor_modelo"] == "IsolationForest"
        assert len(resumo["baseline_supervisionado_tabela"]) == 2

    def test_pulsar_inexistente(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            executar(pulsar=tmp_path / "nao.csv", raiz=tmp_path, figuras=False)


class TestCli:
    def test_main_imprime_resumo(self, tmp_path, capsys):
        codigo = main(["--raiz", str(tmp_path), "--pulsar", str(PULSAR), "--sem-figuras"])
        saida = capsys.readouterr().out
        assert codigo == 0
        assert "GMM: BIC escolhe k=2" in saida
        assert "Optuna:" in saida
        assert "ROC-AUC=" in saida
        assert "relatório:" in saida

    def test_main_com_arquivo_invalido(self, tmp_path, capsys):
        assert main(["--raiz", str(tmp_path), "--pulsar", "nao_existe.csv"]) == 2
        assert "erro" in capsys.readouterr().out

    def test_main_com_n_trials_invalido(self, tmp_path, capsys):
        assert main(["--raiz", str(tmp_path), "--pulsar", str(PULSAR), "--n-trials", "0"]) == 2
        assert "erro" in capsys.readouterr().out

    def test_versao(self, capsys):
        assert main(["--version"]) == 0
        assert "0.2.0" in capsys.readouterr().out
