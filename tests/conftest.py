from pathlib import Path

import pytest

from gmm_anomalias.dados import (
    ALVO_PULSAR,
    COLUNAS_IRIS,
    FEATURES_PULSAR,
    carregar_pulsar,
    iris,
)
from gmm_anomalias.preparo import padronizar

RAIZ = Path(__file__).resolve().parents[1]
PULSAR = RAIZ / "data" / "pulsar.csv"


@pytest.fixture(scope="session")
def flores():
    return iris()


@pytest.fixture(scope="session")
def x_iris(flores):
    return padronizar(flores[list(COLUNAS_IRIS)].to_numpy(dtype=float))


@pytest.fixture(scope="session")
def y_iris(flores):
    return flores["target"].to_numpy()


@pytest.fixture(scope="session")
def pulsar():
    return carregar_pulsar(PULSAR)


@pytest.fixture(scope="session")
def x_pulsar(pulsar):
    return padronizar(pulsar[list(FEATURES_PULSAR)].to_numpy(dtype=float))


@pytest.fixture(scope="session")
def y_pulsar(pulsar):
    return pulsar[ALVO_PULSAR].to_numpy()
