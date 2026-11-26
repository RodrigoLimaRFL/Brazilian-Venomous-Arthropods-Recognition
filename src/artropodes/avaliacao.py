"""Avaliação final do sistema completo (detector -> recorte -> classificador -> rejeição).

Cada imagem do teste recebe uma resposta: uma das 16 classes ou "não identificado" (sem
detecção, energia acima do limiar ou classe prevista "outro"). Para a classe verdadeira
"outro", a resposta certa é "não identificado". Nada aqui é ajustado: o limiar da rejeição
(data/classificador/rejeicao.json) e o alfa da combinação de espécie
(data/classificador/combinacao.json) vieram da validação.

Saídas em resultados/avaliacao_final/: métricas gerais, por classe, matriz de confusão, tipos
de erro envolvendo peçonhentos e top-1/top-5 de espécie, por split (test_casa é o principal).

    python -m artropodes.avaliacao --splits test_casa test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from artropodes.classificacao import combinacao as cb
from artropodes.classificacao import rejeicao as rj
from artropodes.classificacao import treino as t
from artropodes.classificacao.zero_shot import PASTA

RESULTADOS = Path("resultados/avaliacao_final")
NI = rj.NAO_IDENTIFICADO


def respostas(rec: pd.DataFrame, split: str, classes: list[str], saidas: dict, limiar: float) -> pd.DataFrame:
    """Uma linha por imagem do split: classe verdadeira, prevista sem e com rejeição e o motivo."""
    d = rec[rec["split"] == split].reset_index(drop=True)
    pos = {int(p): i for i, p in enumerate(saidas["photo_id"])}
    tem = d["recorte"].notna().to_numpy()
    lg = np.zeros((len(d), len(classes)))
    lg[tem] = saidas["classe"][[pos[int(p)] for p in d.loc[tem, "photo_id"]]]
    bruta = np.where(tem, np.asarray(classes, dtype=object)[lg.argmax(1)], NI)
    e = np.where(tem, rj.energia(lg), np.nan)
    final = np.where(tem, rj.decidir(lg, classes, limiar), NI)
    motivo = np.select([~tem, bruta == "outro", final == NI], ["sem_deteccao", "outro", "energia"], "")
    return d[["photo_id", "classe", "peconhento", "especie"]].assign(
        prevista_sem_rejeicao=bruta, prevista=final, energia=e, motivo=motivo)


def acerto(verd: pd.Series, prev: pd.Series) -> np.ndarray:
    return ((verd == prev) | ((verd == "outro") & (prev.isin([NI, "outro"])))).to_numpy()


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    m = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - m, c + m)


def por_classe(r: pd.DataFrame, col: str) -> pd.DataFrame:
    ok = acerto(r["classe"], r[col])
    linhas = []
    for c, g in r.groupby("classe"):
        alvo = NI if c == "outro" else c
        previstas = (r[col] == alvo) if c != "outro" else r[col].isin([NI, "outro"])
        linhas.append({"classe": c, "peconhento": bool(g["peconhento"].iloc[0]), "imagens": len(g),
                       "recall": ok[g.index].mean(),
                       "precisao": ok[previstas.to_numpy() & (r["classe"] == c).to_numpy()].sum() / max(previstas.sum(), 1),
                       "nao_identificado": (g[col] == NI).mean() if c != "outro" else np.nan})
    return pd.DataFrame(linhas)


def tipos_de_erro(r: pd.DataFrame, pec_classes: set[str], col: str = "prevista") -> pd.DataFrame:
    """Contagem dos tipos de resposta, separando o que envolve peçonhentos (sem pesos)."""
    pv = r[col]
    prev_pec = pv.isin(pec_classes)
    verd_pec = r["peconhento"].astype(bool)
    ok = acerto(r["classe"], pv)
    tipos = {
        "peconhento_correto": verd_pec & ok,
        "peconhento_como_outro_peconhento": verd_pec & ~ok & prev_pec,
        "peconhento_como_inofensivo": verd_pec & ~prev_pec & (pv != NI),
        "peconhento_nao_identificado": verd_pec & (pv == NI),
        "inofensivo_correto": ~verd_pec & ok,
        "inofensivo_como_peconhento": ~verd_pec & prev_pec,
        "inofensivo_como_outro_inofensivo": ~verd_pec & ~ok & ~prev_pec & (pv != NI),
        "inofensivo_nao_identificado": ~verd_pec & ~ok & (pv == NI),
    }
    return pd.DataFrame({"tipo": list(tipos), "imagens": [int(v.sum()) for v in tipos.values()]})


def gerais(r: pd.DataFrame, pec_classes: set[str], col: str) -> dict:
    ok = acerto(r["classe"], r[col])
    pc = por_classe(r, col)
    pec = r["peconhento"].astype(bool).to_numpy()
    k, n = int((ok & pec).sum()), int(pec.sum())
    alvo = (r["classe"] != "outro").to_numpy()
    return {"imagens": len(r), "acuracia": ok.mean(), "acuracia_sem_outro": ok[alvo].mean(),
            "recall_medio_classes": pc.loc[pc["classe"] != "outro", "recall"].mean(),
            "recall_medio_peconhentas": pc.loc[pc["peconhento"], "recall"].mean(),
            "recall_peconhentas_agregado": k / n, "ic95_inf": wilson(k, n)[0], "ic95_sup": wilson(k, n)[1],
            "peconhentos": n,
            "peconhento_como_inofensivo": int((pec & ~r[col].isin(pec_classes) & (r[col] != NI)).sum()),
            "nao_identificado": (r[col] == NI).mean()}


def especies(rec: pd.DataFrame, split: str, alfa: float) -> pd.DataFrame:
    """Top-1/top-5 de espécie nas imagens peçonhentas/distratoras com recorte e espécie conhecida."""
    r = t.rotulos(rec)
    idx = {e: i for i, e in enumerate(r["especies"])}
    n_treino = r["esp"].set_index("especie")["n_treino"].reindex(r["especies"]).to_numpy()
    d = rec[(rec["split"] == split) & rec["recorte"].notna() & (rec["classe"] != "outro") & rec["especie"].isin(idx)]
    y = d["especie"].map(idx).to_numpy()
    a, b = cb.similaridades(d["photo_id"], np.load(cb.SAIDAS), np.load(PASTA / "embeddings_bioclip2.npz", allow_pickle=True))
    tabs = []
    for nome, s in (("original", b), ("ajustado", a), ("combinado", alfa * a + (1 - alfa) * b)):
        top5 = cb.top_k(s)
        f = cb.por_faixa(top5, y, n_treino)
        tot = cb.por_faixa(top5, y, np.full_like(n_treino, 100)).iloc[[-1]].rename(index={"100+": "total"})
        tabs.append(pd.concat([f, tot]).assign(modelo=nome))
    return pd.concat(tabs).rename_axis("faixa").reset_index()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", nargs="+", default=["test_casa", "test"])
    args = p.parse_args(argv)
    rec = pd.read_parquet(PASTA / "recortes.parquet")
    classes = t.rotulos(rec)["classes"]
    pec_classes = set(rec.loc[rec["peconhento"].astype(bool), "classe"].unique())
    saidas = np.load(cb.SAIDAS, allow_pickle=True)
    limiar = json.loads((t.DESTINO / "rejeicao.json").read_text())["limiar"]
    alfa = json.loads((t.DESTINO / "combinacao.json").read_text())["alfa"]
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    linhas = []
    for split in args.splits:
        r = respostas(rec, split, classes, saidas, limiar)
        r.to_csv(RESULTADOS / f"respostas_{split}.csv", index=False)
        for col, nome in (("prevista_sem_rejeicao", "sem_rejeicao"), ("prevista", "sistema")):
            linhas.append({"split": split, "versao": nome, **gerais(r, pec_classes, col)})
        pc = por_classe(r, "prevista").merge(por_classe(r, "prevista_sem_rejeicao")[["classe", "recall"]],
                                             on="classe", suffixes=("", "_sem_rejeicao"))
        pc.to_csv(RESULTADOS / f"por_classe_{split}.csv", index=False)
        cm = pd.crosstab(r["classe"], r["prevista"])
        cm.to_csv(RESULTADOS / f"matriz_confusao_{split}.csv")
        te = tipos_de_erro(r, pec_classes).merge(tipos_de_erro(r, pec_classes, "prevista_sem_rejeicao"),
                                                 on="tipo", suffixes=("", "_sem_rejeicao"))
        te.to_csv(RESULTADOS / f"tipos_de_erro_{split}.csv", index=False)
        mot = r.loc[r["prevista"] == NI].groupby(["motivo", r["classe"] == "outro"]).size()
        esp = especies(rec, split, alfa)
        esp.to_csv(RESULTADOS / f"especies_{split}.csv", index=False)
        print(f"\n===== {split}\n", pc.round(3).to_string(index=False), "\n\n", te.to_string(index=False),
              "\n\nmotivo do não identificado (classe verdadeira é outro?):\n", mot.to_string(),
              "\n\n", esp.round(3).to_string(index=False))
    g = pd.DataFrame(linhas)
    g.to_csv(RESULTADOS / "metricas_gerais.csv", index=False)
    print("\n", g.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
