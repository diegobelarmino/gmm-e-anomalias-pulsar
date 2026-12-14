"""Pré-processamento compartilhado pelas duas partes."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def padronizar(matriz: np.ndarray) -> np.ndarray:
    """Z-score por coluna.

    No Iris, as quatro medidas estão na mesma unidade, mas têm escalas diferentes;
    no Pulsar, as oito estatísticas têm ordens de grandeza bem distintas (perfil
    integrado na casa de 100, curtose perto de 0).
    """
    if matriz.ndim != 2:
        raise ValueError("A matriz precisa ser 2-D.")
    return StandardScaler().fit_transform(matriz)


def reduzir_pca(
    matriz_padronizada: np.ndarray, n_componentes: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """PCA com ``n_componentes``; devolve coordenadas e razão de variância explicada."""
    if n_componentes < 1 or n_componentes > min(matriz_padronizada.shape):
        raise ValueError("n_componentes fora do intervalo válido.")
    modelo = PCA(n_components=n_componentes, random_state=42)
    return modelo.fit_transform(matriz_padronizada), modelo.explained_variance_ratio_
