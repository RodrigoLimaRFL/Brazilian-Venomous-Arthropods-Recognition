"""Divisão treino/validação/teste por observador, mais o teste doméstico.

- `test_casa`: todas as fotos de contexto doméstico. Os observadores que têm alguma
  foto doméstica ficam somente neste split; suas fotos não domésticas são descartadas
  (não podem ir para os demais splits sem vazamento).
- `train` / `validation` / `test`: as fotos dos demais observadores, divididas por
  observador conforme as proporções (ex.: 70/15/15).
- A atribuição é gulosa e estratificada por classe: os observadores são visitados em
  ordem aleatória (semente fixa) e entram no split se isso aproximar a contagem de
  cada classe da meta (proporção x total da classe).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

SPLITS = ("train", "validation", "test", "test_casa")


def selecionar_observadores(contagens: pd.DataFrame, metas: pd.Series, rng: np.random.Generator) -> set:
    """Seleciona observadores (linhas de `contagens`, colunas = classes) cuja soma
    aproxima `metas`, minimizando o erro absoluto total por classe."""
    metas = metas.reindex(contagens.columns, fill_value=0).to_numpy(dtype=float)
    atual = np.zeros_like(metas)
    escolhidos = set()
    ordem = rng.permutation(len(contagens))
    valores = contagens.to_numpy(dtype=float)
    for i in ordem:
        novo = atual + valores[i]
        if np.abs(novo - metas).sum() < np.abs(atual - metas).sum():
            atual = novo
            escolhidos.add(contagens.index[i])
    return escolhidos


@dataclass
class RelatorioSplit:
    tabela: pd.DataFrame  # classes x splits (contagens)
    descartadas: int  # fotos não domésticas de observadores do test_casa
    observadores_casa: int

    def __str__(self) -> str:
        sem_casa = self.tabela.index[(self.tabela["test_casa"] == 0) & (self.tabela.index != "TOTAL")]
        linhas = [
            self.tabela.to_string(),
            "",
            f"Observadores no test_casa: {self.observadores_casa}",
            f"Fotos não domésticas descartadas desses observadores: {self.descartadas}",
        ]
        if len(sem_casa):
            linhas.append("Classes sem nenhuma foto no test_casa: " + ", ".join(sem_casa))
        return "\n".join(linhas)


def dividir(df: pd.DataFrame, proporcoes: dict[str, float], seed: int = 42) -> tuple[pd.DataFrame, RelatorioSplit]:
    """Adiciona a coluna `split` (train / validation / test / test_casa).

    `proporcoes` tem as chaves train, validation e test (somando 1) e vale para as
    fotos não domésticas.
    """
    rng = np.random.default_rng(seed)
    df = df.copy()

    obs_casa = set(df.loc[df["domestico"], "observador_id"])
    descartar = df["observador_id"].isin(obs_casa) & ~df["domestico"]
    df = df[~descartar].copy()
    df["split"] = pd.Series(pd.NA, index=df.index, dtype="object")
    df.loc[df["domestico"], "split"] = "test_casa"

    def atribuir(nome: str, fracao: float) -> None:
        resto = df[df["split"].isna()]
        cont = resto.groupby(["observador_id", "classe"]).size().unstack(fill_value=0)
        escolhidos = selecionar_observadores(cont, resto.groupby("classe").size() * fracao, rng)
        df.loc[df["split"].isna() & df["observador_id"].isin(escolhidos), "split"] = nome

    p_train, p_val, p_test = proporcoes["train"], proporcoes["validation"], proporcoes["test"]
    atribuir("test", p_test)
    atribuir("validation", p_val / (p_train + p_val))
    df.loc[df["split"].isna(), "split"] = "train"

    tabela = df.groupby(["classe", "split"]).size().unstack(fill_value=0).reindex(columns=SPLITS, fill_value=0)
    tabela.loc["TOTAL"] = tabela.sum()
    rel = RelatorioSplit(tabela=tabela, descartadas=int(descartar.sum()), observadores_casa=len(obs_casa))
    _checar_vazamento(df)
    return df.reset_index(drop=True), rel


def _checar_vazamento(df: pd.DataFrame) -> None:
    por_obs = df.groupby("observador_id")["split"].nunique()
    if (por_obs > 1).any():
        raise AssertionError("Observador presente em mais de um split")
    if (df["domestico"] != (df["split"] == "test_casa")).any():
        raise AssertionError("test_casa deve conter exatamente as fotos domésticas")
