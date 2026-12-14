"""Pipeline completa: GMM nas flores + detecção de anomalias nos pulsares."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import __version__
from .anomalias import (
    MODELOS,
    comparar_modelos,
    holdout,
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
    ajustar,
    avaliar,
    kmeans_baseline,
    melhor_por,
    varredura_gmm,
)
from .graficos import (
    anomalias_contaminacao,
    anomalias_curvas,
    anomalias_perfil,
    anomalias_vizinhos,
    gmm_bic_aic,
    gmm_confianca,
    gmm_pca,
)
from .preparo import padronizar, reduzir_pca
from .relatorio import Insumos, montar


def executar(
    pulsar: str | Path | None = None,
    raiz: str | Path = ".",
    figuras: bool = True,
) -> dict[str, object]:
    """Roda as duas partes da análise e devolve um resumo com os caminhos gerados."""
    raiz = Path(raiz)
    reports = raiz / "reports"
    pasta_figuras = reports / "figuras"

    # ---------- Parte 1: GMM nas flores ----------
    flores = iris()
    X_iris = padronizar(flores[list(COLUNAS_IRIS)].to_numpy(dtype=float))
    y_iris = flores["target"].to_numpy()
    nomes_iris = flores["target_name"].to_numpy()

    varredura = varredura_gmm(X_iris)
    linha_bic = melhor_por(varredura, "bic")
    linha_aic = melhor_por(varredura, "aic")
    k_bic, cov_bic = int(linha_bic["componentes"]), str(linha_bic["covariancia"])
    k_aic = int(linha_aic["componentes"])

    modelo_bic = ajustar(X_iris, k_bic, cov_bic)
    rotulos_bic = modelo_bic.predict(X_iris)
    proba_bic = modelo_bic.predict_proba(X_iris)
    metricas_bic = avaliar(X_iris, y_iris, rotulos_bic, proba_bic)

    # k=3 fixado pelo domínio (3 espécies), com a covariância de menor BIC entre os k=3.
    linha_k3 = varredura[varredura["componentes"] == 3].sort_values("bic").iloc[0]
    modelo_k3 = ajustar(X_iris, 3, str(linha_k3["covariancia"]))
    metricas_k3 = avaliar(
        X_iris, y_iris, modelo_k3.predict(X_iris), modelo_k3.predict_proba(X_iris)
    )
    metricas_kmeans = kmeans_baseline(X_iris, y_iris, 3)

    coords_pca, variancia_pca = reduzir_pca(X_iris, 2)

    # ---------- Parte 2: anomalias nos pulsares ----------
    caminho_pulsar = Path(pulsar) if pulsar else raiz / "data" / "pulsar.csv"
    df_pulsar = carregar_pulsar(caminho_pulsar)
    X_pulsar = padronizar(df_pulsar[list(FEATURES_PULSAR)].to_numpy(dtype=float))
    y_pulsar = df_pulsar[ALVO_PULSAR].to_numpy()
    prevalencia = float(y_pulsar.mean())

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

    # ---------- Figuras ----------
    arquivos: dict[str, Path] = {}
    if figuras:
        arquivos = {
            "gmm_bic_aic": gmm_bic_aic(varredura, k_bic, k_aic, pasta_figuras / "gmm_bic_aic.png"),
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
            "anomalias_curvas": anomalias_curvas(
                scores_por_modelo, y_pulsar, pasta_figuras / "anomalias_roc_pr.png"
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
        varredura_gmm=varredura,
        linha_bic=linha_bic,
        linha_aic=linha_aic,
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
        figuras=arquivos,
    )

    reports.mkdir(parents=True, exist_ok=True)
    caminho_relatorio = reports / "relatorio.md"
    caminho_relatorio.write_text(montar(insumos, raiz), encoding="utf-8")
    varredura.to_csv(reports / "gmm_varredura.csv", index=False)
    comparacao.to_csv(reports / "anomalias_modelos.csv", index=False)
    tabela_holdout.to_csv(reports / "anomalias_holdout.csv", index=False)
    tabela_contaminacao.to_csv(reports / "anomalias_contaminacao.csv", index=False)
    tabela_vizinhos.to_csv(reports / "anomalias_vizinhos.csv", index=False)
    tabela_perfil.to_csv(reports / "anomalias_perfil.csv", index=False)

    return {
        "relatorio": caminho_relatorio,
        "gmm_varredura": reports / "gmm_varredura.csv",
        "anomalias_modelos": reports / "anomalias_modelos.csv",
        "anomalias_holdout": reports / "anomalias_holdout.csv",
        "anomalias_contaminacao": reports / "anomalias_contaminacao.csv",
        "anomalias_vizinhos": reports / "anomalias_vizinhos.csv",
        "anomalias_perfil": reports / "anomalias_perfil.csv",
        "figuras": arquivos,
        "metricas_gmm_bic": metricas_bic,
        "metricas_gmm_k3": metricas_k3,
        "metricas_kmeans": metricas_kmeans,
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
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as saida:
        return int(saida.code or 0)
    try:
        resumo = executar(pulsar=args.pulsar, raiz=args.raiz, figuras=not args.sem_figuras)
    except (ValueError, OSError) as erro:
        print(f"erro: {erro}")
        return 2

    melhor = resumo["comparacao"].iloc[0]
    print(
        f"GMM: BIC escolhe k={resumo['k_bic']} (AIC: k={resumo['k_aic']}) | "
        f"acurácia k=3: {resumo['metricas_gmm_k3']['acuracia_alinhada']:.4f}"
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
