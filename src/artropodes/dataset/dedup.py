"""Remoção de imagens duplicadas por hash perceptual (pHash).

Pares candidatos são os de distância de Hamming <= `distancia_max` entre os pHashes
de 64 bits. Como fotos diferentes de um animal pequeno sobre fundo liso (ex.: parede)
costumam ter pHashes quase iguais, cada candidato é confirmado pela correlação de
Pearson entre as imagens em tons de cinza reduzidas a 64x64 (>= `correlacao_min`).
Os pares confirmados formam grupos (componentes conexas); de cada grupo:
  - se todas as imagens têm a mesma classe, mantém-se uma (preferindo a doméstica e,
    depois, a de menor observation_id);
  - se as classes divergem, o rótulo é ambíguo e o grupo inteiro é descartado.
"""

from __future__ import annotations

import logging

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

log = logging.getLogger(__name__)


def phash(arquivo: str) -> int:
    with Image.open(arquivo) as img:
        return int(str(imagehash.phash(img.convert("RGB"))), 16)


def pares_proximos(hashes: np.ndarray, distancia_max: int, bloco: int = 512) -> list[tuple[int, int]]:
    """Pares (i, j), i < j, com distância de Hamming <= distancia_max."""
    h = hashes.astype(np.uint64)
    pares = []
    for ini in range(0, len(h), bloco):
        a = h[ini : ini + bloco, None]
        dist = np.bitwise_count(a ^ h[None, :])
        ii, jj = np.nonzero(dist <= distancia_max)
        ii = ii + ini
        sel = ii < jj
        pares.extend(zip(ii[sel].tolist(), jj[sel].tolist()))
    return pares


def _vetor(arquivo: str) -> np.ndarray:
    with Image.open(arquivo) as img:
        v = np.asarray(img.convert("L").resize((64, 64), Image.BILINEAR), dtype=np.float32).ravel()
    v = v - v.mean()
    n = np.linalg.norm(v)
    return v / n if n else v


def confirmar_pares(arquivos, pares, correlacao_min: float) -> list[tuple[int, int]]:
    """Mantém os pares cujas imagens têm correlação >= correlacao_min."""
    cache: dict[int, np.ndarray] = {}

    def vetor(i):
        if i not in cache:
            cache[i] = _vetor(arquivos[i])
        return cache[i]

    return [(i, j) for i, j in pares if float(vetor(i) @ vetor(j)) >= correlacao_min]


def _componentes(n: int, pares) -> np.ndarray:
    pai = list(range(n))

    def raiz(x):
        while pai[x] != x:
            pai[x] = pai[pai[x]]
            x = pai[x]
        return x

    for i, j in pares:
        ri, rj = raiz(i), raiz(j)
        if ri != rj:
            pai[max(ri, rj)] = min(ri, rj)
    return np.array([raiz(i) for i in range(n)])


def deduplicar(df: pd.DataFrame, distancia_max: int = 4, correlacao_min: float = 0.95) -> pd.DataFrame:
    df = df.reset_index(drop=True).copy()
    if "phash" not in df:
        df["phash"] = [format(phash(a), "016x") for a in tqdm(df["arquivo"], desc="phash")]
    hashes = np.array([int(h, 16) for h in df["phash"]], dtype=np.uint64)
    candidatos = pares_proximos(hashes, distancia_max)
    pares = confirmar_pares(df["arquivo"].tolist(), candidatos, correlacao_min)
    df["_grupo"] = _componentes(len(df), pares)

    manter = []
    descartadas_ambiguas = 0
    for _, g in df.groupby("_grupo", sort=False):
        if len(g) == 1:
            manter.append(g.index[0])
        elif g["classe"].nunique() > 1:
            descartadas_ambiguas += len(g)
        else:
            melhor = g.sort_values(["domestico", "observation_id"], ascending=[False, True]).index[0]
            manter.append(melhor)
    out = df.loc[sorted(manter)].drop(columns="_grupo").reset_index(drop=True)
    log.info(
        "Dedup: %d -> %d imagens (%d candidatos por pHash, %d confirmados, "
        "%d descartadas por rótulos conflitantes)",
        len(df), len(out), len(candidatos), len(pares), descartadas_ambiguas,
    )
    return out
