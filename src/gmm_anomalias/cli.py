"""Pipeline completa: GMM nas flores + detecção de anomalias nos pulsares."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import __version__
from .anomalias import (
    MODELOS,
    baseline_supervisionado,
    comparar_modelos,
    holdout,
    matriz_confusao_anomalia,
    perfil_anomalias,
    pontuar,
    varredura_contaminacao,
    varredura_vizinhos,
)
from .dados import (
    ALVO_PULSAR,
    COLUNAS_IRIS,
    FEATURES_PULSAR,
    carregar_pulsar,
    iris,
    resumo_binario,
)
from .gmm import (
    avaliar,
    kmeans_baseline,
    matriz_confusao_alinhada,
    medias_componentes,
    melhor_por,
    varredura_gmm,
)
from .graficos import (
    anomalias_confusao,
    anomalias_contaminacao,
    anomalias_curvas,
    anomalias_pca,
    anomalias_perfil,
    anomalias_scores,
    anomalias_vizinhos,
    gmm_bic_aic,
    gmm_confianca,
    gmm_confusao,
    gmm_optuna,
    gmm_pca,
    iris_eda,
    pulsar_correlacao,
    pulsar_distribuicoes,
)
from .otimizacao import otimizar_gmm, treinar_com_melhores
from .perfil import (
    correlacoes,
    descritivas,
    pares_correlacao,
    resumo_qualidade,
    tipos_colunas,
)
from .preparo import padronizar, reduzir_pca
from .relatorio import Insumos, montar

CLASSES_IRIS = ("setosa", "versicolor", "virginica")


def executar(
    pulsar: str | Path | None = None,
    raiz: str | Path = ".",
    figuras: bool = True,
    n_trials: int = 60,
) -> dict[str, object]:
    """Roda as duas partes da análise e devolve um resumo com os caminhos gerados."""
    raiz = Path(raiz)
    reports = raiz / "reports"
    pasta_figuras = reports / "figuras"

    # ---------- Parte 1: GMM nas flores ----------
    flores = iris()
    qualidade_iris = resumo_qualidade(flores)
    tipos_iris = tipos_colunas(flores)
    descritivas_iris = descritivas(flores, list(COLUNAS_IRIS))
    distribuicao_iris = (
        flores["target_name"]
        .value_counts()
        .reindex(CLASSES_IRIS)
        .rename_axis("especie")
        .reset_index(name="n")
    )
    distribuicao_iris["proporcao"] = distribuicao_iris["n"] / len(flores)

    X_iris = padronizar(flores[list(COLUNAS_IRIS)].to_numpy(dtype=float))
    y_iris = flores["target"].to_numpy()
    nomes_iris = flores["target_name"].to_numpy()

    varredura = varredura_gmm(X_iris)
    linha_bic = melhor_por(varredura, "bic")
    linha_aic = melhor_por(varredura, "aic")
    k_bic, cov_bic = int(linha_bic["componentes"]), str(linha_bic["covariancia"])
    k_aic = int(linha_aic["componentes"])

    # Hiperparâmetros otimizados com Optuna (objetivo: minimizar BIC, sem usar y).
    otimizacao_livre = otimizar_gmm(X_iris, n_components=None, n_trials=n_trials, semente=42)
    modelo_bic = treinar_com_melhores(X_iris, otimizacao_livre, semente=42)
    rotulos_bic = modelo_bic.predict(X_iris)
    proba_bic = modelo_bic.predict_proba(X_iris)
    metricas_bic = avaliar(X_iris, y_iris, rotulos_bic, proba_bic)

    # k=3 fixado pelo domínio (3 espécies), otimizando covariância e reg_covar.
    otimizacao_k3 = otimizar_gmm(X_iris, n_components=3, n_trials=n_trials, semente=42)
    modelo_k3 = treinar_com_melhores(X_iris, otimizacao_k3, semente=42)
    metricas_k3 = avaliar(
        X_iris, y_iris, modelo_k3.predict(X_iris), modelo_k3.predict_proba(X_iris)
    )
    metricas_kmeans = kmeans_baseline(X_iris, y_iris, 3)

    params_livre = otimizacao_livre.melhores_parametros
    params_k3 = otimizacao_k3.melhores_parametros
    coincide_grid_bic = (
        int(params_livre["n_components"]) == k_bic
        and str(params_livre["covariance_type"]) == cov_bic
    )
    linha_k3 = varredura[varredura["componentes"] == 3].sort_values("bic").iloc[0]
    coincide_grid_k3 = str(params_k3["covariance_type"]) == str(linha_k3["covariancia"])

    coords_pca, variancia_pca = reduzir_pca(X_iris, 2)
    # Matriz de confusão do recorte de domínio (k=3) e médias dos componentes em cm.
    confusao_gmm = matriz_confusao_alinhada(y_iris, modelo_k3.predict(X_iris), CLASSES_IRIS)
    bruto_iris = flores[list(COLUNAS_IRIS)].to_numpy(dtype=float)
    componentes_k3 = medias_componentes(
        modelo_k3, bruto_iris.mean(axis=0), bruto_iris.std(axis=0), COLUNAS_IRIS
    )

    # ---------- Parte 2: anomalias nos pulsares ----------
    caminho_pulsar = Path(pulsar) if pulsar else raiz / "data" / "pulsar.csv"
    df_pulsar = carregar_pulsar(caminho_pulsar)
    qualidade_pulsar = resumo_qualidade(df_pulsar)
    tipos_pulsar = tipos_colunas(df_pulsar)
    descritivas_pulsar = descritivas(df_pulsar, list(FEATURES_PULSAR))
    correlacao_pulsar = correlacoes(df_pulsar, list(FEATURES_PULSAR))
    pares_pulsar = pares_correlacao(correlacao_pulsar, top=6)

    X_pulsar = padronizar(df_pulsar[list(FEATURES_PULSAR)].to_numpy(dtype=float))
    y_pulsar = df_pulsar[ALVO_PULSAR].to_numpy()
    prevalencia = float(y_pulsar.mean())
    coords_pulsar, variancia_pulsar = reduzir_pca(X_pulsar, 2)

    tabela_resumo_binario = resumo_binario(df_pulsar)
    comparacao = comparar_modelos(X_pulsar, y_pulsar)
    tabela_holdout = holdout(X_pulsar, y_pulsar)

    scores_lof = pontuar("LOF", X_pulsar, contaminacao=prevalencia)
    tabela_contaminacao = varredura_contaminacao(y_pulsar, scores_lof)
    tabela_vizinhos = varredura_vizinhos(X_pulsar, y_pulsar)
    tabela_perfil = perfil_anomalias(df_pulsar, list(FEATURES_PULSAR), scores_lof, prevalencia)
    scores_por_modelo = {
        modelo: pontuar(modelo, X_pulsar, contaminacao=prevalencia) for modelo in MODELOS
    }
    melhor_modelo = str(comparacao.iloc[0]["modelo"])
    melhor_score = scores_por_modelo[melhor_modelo]
    confusao_anomalias = matriz_confusao_anomalia(y_pulsar, melhor_score, prevalencia)
    baseline = baseline_supervisionado(X_pulsar, y_pulsar)

    # ---------- Figuras ----------
    arquivos: dict[str, Path] = {}
    if figuras:
        arquivos = {
            "iris_eda": iris_eda(flores, COLUNAS_IRIS, pasta_figuras / "gmm_iris_eda.png"),
            "gmm_bic_aic": gmm_bic_aic(varredura, k_bic, k_aic, pasta_figuras / "gmm_bic_aic.png"),
            "gmm_optuna": gmm_optuna(
                otimizacao_livre.tabela,
                otimizacao_k3.tabela,
                pasta_figuras / "gmm_optuna.png",
            ),
            "gmm_pca": gmm_pca(
                coords_pca,
                variancia_pca,
                rotulos_bic,
                y_iris,
                nomes_iris,
                pasta_figuras / "gmm_clusters_pca.png",
            ),
            "gmm_confianca": gmm_confianca(
                proba_bic.max(axis=1), pasta_figuras / "gmm_confianca.png"
            ),
            "gmm_confusao": gmm_confusao(confusao_gmm, pasta_figuras / "gmm_confusao.png"),
            "pulsar_distribuicoes": pulsar_distribuicoes(
                df_pulsar, FEATURES_PULSAR, pasta_figuras / "pulsar_distribuicoes.png"
            ),
            "pulsar_correlacao": pulsar_correlacao(
                df_pulsar, FEATURES_PULSAR, pasta_figuras / "pulsar_correlacao.png"
            ),
            "anomalias_curvas": anomalias_curvas(
                scores_por_modelo, y_pulsar, pasta_figuras / "anomalias_roc_pr.png"
            ),
            "anomalias_confusao": anomalias_confusao(
                confusao_anomalias, pasta_figuras / "anomalias_confusao.png"
            ),
            "anomalias_scores": anomalias_scores(
                melhor_score, y_pulsar, pasta_figuras / "anomalias_scores.png", melhor_modelo
            ),
            "anomalias_pca": anomalias_pca(
                coords_pulsar,
                variancia_pulsar,
                y_pulsar,
                scores_lof,
                prevalencia,
                pasta_figuras / "anomalias_pca.png",
            ),
            "anomalias_contaminacao": anomalias_contaminacao(
                tabela_contaminacao, prevalencia, pasta_figuras / "anomalias_contaminacao.png"
            ),
            "anomalias_vizinhos": anomalias_vizinhos(
                tabela_vizinhos, pasta_figuras / "anomalias_vizinhos.png"
            ),
            "anomalias_perfil": anomalias_perfil(
                tabela_perfil, pasta_figuras / "anomalias_perfil.png"
            ),
        }

    insumos = Insumos(
        qualidade_iris=qualidade_iris,
        tipos_iris=tipos_iris,
        descritivas_iris=descritivas_iris,
        distribuicao_iris=distribuicao_iris,
        confusao_gmm=confusao_gmm,
        componentes_gmm=componentes_k3,
        qualidade_pulsar=qualidade_pulsar,
        tipos_pulsar=tipos_pulsar,
        descritivas_pulsar=descritivas_pulsar,
        pares_pulsar=pares_pulsar,
        varredura_gmm=varredura,
        linha_bic=linha_bic,
        linha_aic=linha_aic,
        otimizacao_livre=otimizacao_livre.tabela,
        otimizacao_k3=otimizacao_k3.tabela,
        metricas_gmm_bic=metricas_bic,
        metricas_gmm_k3=metricas_k3,
        metricas_kmeans=metricas_kmeans,
        k_bic=k_bic,
        k_aic=k_aic,
        variancia_pca=variancia_pca.tolist(),
        resumo_binario=tabela_resumo_binario,
        comparacao=comparacao,
        holdout=tabela_holdout,
        contaminacao=tabela_contaminacao,
        vizinhos=tabela_vizinhos,
        perfil=tabela_perfil,
        prevalencia=prevalencia,
        confusao_anomalias=confusao_anomalias,
        baseline_supervisionado=baseline,
        melhor_modelo=melhor_modelo,
        figuras=arquivos,
        extras={
            "coincide_grid_bic": coincide_grid_bic,
            "coincide_grid_k3": coincide_grid_k3,
            "n_trials": int(n_trials),
        },
    )

    reports.mkdir(parents=True, exist_ok=True)
    caminho_relatorio = reports / "relatorio.md"
    caminho_relatorio.write_text(montar(insumos, raiz), encoding="utf-8")
    varredura.to_csv(reports / "gmm_varredura.csv", index=False)
    otimizacao_livre.tabela.to_csv(reports / "gmm_otimizacao_livre.csv", index=False)
    otimizacao_k3.tabela.to_csv(reports / "gmm_otimizacao_k3.csv", index=False)
    descritivas_iris.to_csv(reports / "iris_descritivas.csv", index=False)
    descritivas_pulsar.to_csv(reports / "pulsar_descritivas.csv", index=False)
    comparacao.to_csv(reports / "anomalias_modelos.csv", index=False)
    tabela_holdout.to_csv(reports / "anomalias_holdout.csv", index=False)
    tabela_contaminacao.to_csv(reports / "anomalias_contaminacao.csv", index=False)
    tabela_vizinhos.to_csv(reports / "anomalias_vizinhos.csv", index=False)
    tabela_perfil.to_csv(reports / "anomalias_perfil.csv", index=False)
    confusao_gmm.to_csv(reports / "gmm_confusao.csv")
    componentes_k3.to_csv(reports / "gmm_componentes.csv")
    confusao_anomalias.to_csv(reports / "anomalias_confusao.csv")
    baseline.to_csv(reports / "baseline_supervisionado.csv", index=False)

    return {
        "relatorio": caminho_relatorio,
        "gmm_varredura": reports / "gmm_varredura.csv",
        "gmm_otimizacao_livre": reports / "gmm_otimizacao_livre.csv",
        "gmm_otimizacao_k3": reports / "gmm_otimizacao_k3.csv",
        "iris_descritivas": reports / "iris_descritivas.csv",
        "pulsar_descritivas": reports / "pulsar_descritivas.csv",
        "anomalias_modelos": reports / "anomalias_modelos.csv",
        "anomalias_holdout": reports / "anomalias_holdout.csv",
        "anomalias_contaminacao": reports / "anomalias_contaminacao.csv",
        "anomalias_vizinhos": reports / "anomalias_vizinhos.csv",
        "anomalias_perfil": reports / "anomalias_perfil.csv",
        "gmm_confusao": reports / "gmm_confusao.csv",
        "gmm_componentes": reports / "gmm_componentes.csv",
        "anomalias_confusao": reports / "anomalias_confusao.csv",
        "baseline_supervisionado": reports / "baseline_supervisionado.csv",
        "figuras": arquivos,
        "melhor_modelo": melhor_modelo,
        "baseline_supervisionado_tabela": baseline,
        "metricas_gmm_bic": metricas_bic,
        "metricas_gmm_k3": metricas_k3,
        "metricas_kmeans": metricas_kmeans,
        "optuna_livre": otimizacao_livre.resumo(),
        "optuna_k3": otimizacao_k3.resumo(),
        "comparacao": comparacao,
        "holdout": tabela_holdout,
        "k_bic": k_bic,
        "k_aic": k_aic,
        "prevalencia": prevalencia,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gmm-anomalias",
        description=(
            "GMM em flores (Iris) e detecção de anomalias em pulsares (desafio Rocketseat)."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--pulsar", help="CSV de pulsares (padrão: data/pulsar.csv).")
    parser.add_argument("--raiz", default=".", help="Diretório do projeto (padrão: atual).")
    parser.add_argument("--sem-figuras", action="store_true", help="Não gera as figuras.")
    parser.add_argument(
        "--n-trials",
        type=int,
        default=60,
        help="Trials do Optuna em cada estudo de GMM (padrão: 60).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as saida:
        return int(saida.code or 0)
    try:
        resumo = executar(
            pulsar=args.pulsar,
            raiz=args.raiz,
            figuras=not args.sem_figuras,
            n_trials=args.n_trials,
        )
    except (ValueError, OSError) as erro:
        print(f"erro: {erro}")
        return 2

    melhor = resumo["comparacao"].iloc[0]
    optuna_livre = resumo["optuna_livre"]
    print(
        f"GMM: BIC escolhe k={resumo['k_bic']} (AIC: k={resumo['k_aic']}) | "
        f"acurácia k=3: {resumo['metricas_gmm_k3']['acuracia_alinhada']:.4f}"
    )
    print(
        f"Optuna: estudo livre escolheu k={optuna_livre['n_components']} "
        f"{optuna_livre['covariance_type']} (BIC {optuna_livre['melhor_valor']:.4f}, "
        f"trial {optuna_livre['melhor_trial']})"
    )
    print(
        f"anomalias: {melhor['modelo']} ROC-AUC={melhor['roc_auc']:.4f} "
        f"PR-AUC={melhor['pr_auc']:.4f} F1={melhor['f1']:.4f} "
        f"(prevalência {resumo['prevalencia'] * 100:.2f}%)"
    )
    print(f"relatório: {resumo['relatorio']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
