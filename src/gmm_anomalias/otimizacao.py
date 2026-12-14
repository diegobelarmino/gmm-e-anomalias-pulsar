"""Otimização de hiperparâmetros do GMM com Optuna (objetivo: minimizar BIC)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import optuna
import pandas as pd
from sklearn.mixture import GaussianMixture

from .gmm import COVARIANCIAS

optuna.logging.set_verbosity(optuna.logging.WARNING)

N_INIT_PADRAO = 3
MIN_COMPONENTES = 1
MAX_COMPONENTES = 10
REG_COVAR_MIN = 1e-6
REG_COVAR_MAX = 1e-2


@dataclass(frozen=True, slots=True)
class ResultadoOtimizacao:
    """Resultado de um estudo Optuna para o GMM."""

    tabela: pd.DataFrame
    melhores_parametros: dict[str, object]
    melhor_valor: float
    melhor_trial: int
    n_trials: int
    semente: int
    direcao: str = "minimize"

    def resumo(self) -> dict[str, object]:
        """Dicionário leve com o essencial do estudo."""
        return {
            "melhor_valor": self.melhor_valor,
            "melhor_trial": self.melhor_trial,
            "n_trials": self.n_trials,
            "semente": self.semente,
            "direcao": self.direcao,
            **self.melhores_parametros,
        }


def _tabela_do_estudo(study: optuna.Study) -> pd.DataFrame:
    linhas = []
    melhor_ate_aqui = np.inf
    for trial in study.trials:
        valor = float(trial.value) if trial.value is not None else np.nan
        if np.isfinite(valor):
            melhor_ate_aqui = min(melhor_ate_aqui, valor)
        componentes = trial.params.get("n_components", trial.user_attrs.get("n_components"))
        linhas.append(
            {
                "trial": int(trial.number),
                "n_components": int(componentes),
                "covariance_type": str(trial.params["covariance_type"]),
                "reg_covar": float(trial.params["reg_covar"]),
                "bic": valor,
                "melhor_ate_aqui": float(melhor_ate_aqui),
            }
        )
    return pd.DataFrame(linhas)


def otimizar_gmm(
    matriz: np.ndarray,
    n_components: int | None = None,
    n_trials: int = 60,
    semente: int = 42,
) -> ResultadoOtimizacao:
    """Busca hiperparâmetros do GMM com Optuna minimizando o BIC.

    - ``n_components=None``: busca livre de ``n_components`` em 1..10 (o BIC decide k).
    - ``n_components=3``: k fixado pelo domínio; otimiza covariância e ``reg_covar``.
    - Espaço comum: ``covariance_type`` em full/tied/diag/spherical e ``reg_covar``
      log-uniforme em 1e-6..1e-2.
    """
    if matriz.ndim != 2:
        raise ValueError("A matriz precisa ser 2-D.")
    if n_trials < 1:
        raise ValueError("n_trials precisa ser >= 1.")
    if n_components is not None and n_components < 1:
        raise ValueError("n_components precisa ser >= 1.")

    def objetivo(trial: optuna.Trial) -> float:
        if n_components is None:
            k = trial.suggest_int("n_components", MIN_COMPONENTES, MAX_COMPONENTES)
        else:
            k = int(n_components)
            trial.set_user_attr("n_components", k)
        covariancia = trial.suggest_categorical("covariance_type", list(COVARIANCIAS))
        reg_covar = trial.suggest_float("reg_covar", REG_COVAR_MIN, REG_COVAR_MAX, log=True)
        modelo = GaussianMixture(
            n_components=int(k),
            covariance_type=covariancia,
            reg_covar=reg_covar,
            random_state=semente,
            n_init=N_INIT_PADRAO,
        )
        modelo.fit(matriz)
        return float(modelo.bic(matriz))

    sampler = optuna.samplers.TPESampler(seed=semente)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objetivo, n_trials=n_trials)

    params = dict(study.best_params)
    if n_components is not None:
        params["n_components"] = int(n_components)
    tabela = _tabela_do_estudo(study)
    if n_components is not None:
        tabela["n_components"] = int(n_components)

    return ResultadoOtimizacao(
        tabela=tabela,
        melhores_parametros=params,
        melhor_valor=float(study.best_value),
        melhor_trial=int(study.best_trial.number),
        n_trials=int(n_trials),
        semente=int(semente),
        direcao="minimize",
    )


def treinar_com_melhores(
    matriz: np.ndarray,
    resultado: ResultadoOtimizacao,
    semente: int = 42,
) -> GaussianMixture:
    """Treina o GMM final com os melhores hiperparâmetros encontrados pelo Optuna."""
    params = resultado.melhores_parametros
    modelo = GaussianMixture(
        n_components=int(params["n_components"]),
        covariance_type=str(params["covariance_type"]),
        reg_covar=float(params["reg_covar"]),
        random_state=semente,
        n_init=N_INIT_PADRAO,
    )
    return modelo.fit(matriz)
