"""GMM em flores e detecção de anomalias em pulsares (desafio Rocketseat)."""

from .anomalias import (
    MODELOS,
    comparar_modelos,
    holdout,
    metricas,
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
    validar_pulsar,
)
from .gmm import (
    COVARIANCIAS,
    ajustar,
    alinhar_rotulos,
    avaliar,
    kmeans_baseline,
    melhor_por,
    varredura_gmm,
)
from .otimizacao import ResultadoOtimizacao, otimizar_gmm, treinar_com_melhores
from .perfil import (
    correlacoes,
    descritivas,
    pares_correlacao,
    resumo_qualidade,
    tipos_colunas,
)
from .preparo import padronizar, reduzir_pca

__version__ = "0.2.0"

__all__ = [
    "ALVO_PULSAR",
    "COLUNAS_IRIS",
    "COVARIANCIAS",
    "FEATURES_PULSAR",
    "MODELOS",
    "ResultadoOtimizacao",
    "ajustar",
    "alinhar_rotulos",
    "avaliar",
    "carregar_pulsar",
    "comparar_modelos",
    "correlacoes",
    "descritivas",
    "holdout",
    "iris",
    "kmeans_baseline",
    "melhor_por",
    "metricas",
    "otimizar_gmm",
    "padronizar",
    "pares_correlacao",
    "perfil_anomalias",
    "pontuar",
    "reduzir_pca",
    "resumo_binario",
    "resumo_qualidade",
    "tipos_colunas",
    "treinar_com_melhores",
    "validar_pulsar",
    "varredura_contaminacao",
    "varredura_gmm",
    "varredura_vizinhos",
    "__version__",
]
