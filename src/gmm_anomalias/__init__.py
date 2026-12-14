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
from .preparo import padronizar, reduzir_pca

__version__ = "0.1.0"

__all__ = [
    "ALVO_PULSAR",
    "COLUNAS_IRIS",
    "COVARIANCIAS",
    "FEATURES_PULSAR",
    "MODELOS",
    "ajustar",
    "alinhar_rotulos",
    "avaliar",
    "carregar_pulsar",
    "comparar_modelos",
    "holdout",
    "iris",
    "kmeans_baseline",
    "melhor_por",
    "metricas",
    "padronizar",
    "perfil_anomalias",
    "pontuar",
    "reduzir_pca",
    "resumo_binario",
    "validar_pulsar",
    "varredura_contaminacao",
    "varredura_gmm",
    "varredura_vizinhos",
    "__version__",
]
