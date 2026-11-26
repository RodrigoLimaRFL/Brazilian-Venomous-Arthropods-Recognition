"""Combinação do BioCLIP 2 ajustado com o original na cabeça de espécie.

O ajuste fino melhora as espécies com exemplos de treino, mas piora as que têm poucos ou
nenhum (o modelo se afasta do que sabia). Na cabeça de espécie, a pontuação passa a ser

    s = alfa * cos(z_ajustado, texto) + (1 - alfa) * cos(z_original, texto)

com os mesmos embeddings de texto dos nomes científicos. As cabeças de grupo e de classe não
mudam. O alfa é escolhido na validação pela média do top-1 entre as faixas de número de
exemplos de treino (0, 1–4, 5–19, 20–99, 100+), para que as espécies raras pesem tanto quanto
as comuns.

Modelo ajustado: época 10 (a última; data/classificador/ultimo.pt). A diferença de recall
das peçonhentas entre as épocas (98,3% a 99,0%) é ruído, e a época 10 acerta mais espécies.

    python -m artropodes.classificacao.combinacao saidas    # .venv-det (GPU)
    python -m artropodes.classificacao.combinacao ajustar
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from artropodes.classificacao import treino as t
from artropodes.classificacao.zero_shot import FAIXAS_TREINO, PASTA

DESTINO, RESULTADOS = t.DESTINO, t.RESULTADOS
PESOS = DESTINO / "ultimo.pt"
SAIDAS = DESTINO / "saidas_epoca10.npz"
ALFAS = np.round(np.arange(0, 1.0001, 0.05), 2)
ROTULOS_FAIXA = ["0", "1–4", "5–19", "20–99", "100+"]


def saidas(rec: pd.DataFrame, splits=("validation", "test", "test_casa")) -> None:
    """Embedding ajustado e logits de grupo e de classe de todos os recortes dos `splits`."""
    import torch
    from torch.utils.data import DataLoader

    r = t.rotulos(rec)
    z = np.load(PASTA / "embeddings_bioclip2.npz", allow_pickle=True)
    modelo, pre = t.construir(len(r["grupos"]), len(r["classes"]), z["texto"].astype(np.float32), "cuda")
    ck = torch.load(PESOS, map_location="cuda")
    faltam = modelo.load_state_dict(ck["estado"], strict=False)
    assert not faltam.unexpected_keys and all(k.startswith("visual.") for k in faltam.missing_keys)
    modelo.eval()
    _, t_val = t.transformacoes(pre)
    sel = rec[rec["split"].isin(splits) & rec["recorte"].notna()].reset_index(drop=True)
    zeros = np.zeros(len(sel), int)
    dl = DataLoader(t.Recortes(sel["recorte"], zeros, zeros, zeros, t_val), batch_size=64, num_workers=4)
    emb, lg, lc = [], [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for x, *_ in dl:
            zi = modelo.visual(x.to("cuda"))
            lg.append(modelo.grupo(zi).float().cpu()); lc.append(modelo.classe(zi).float().cpu())
            emb.append(torch.nn.functional.normalize(zi.float(), dim=-1).cpu())
    np.savez_compressed(SAIDAS, photo_id=sel["photo_id"].to_numpy(), epoca=ck["epoca"],
                        imagem=torch.cat(emb).numpy().astype(np.float16),
                        grupo=torch.cat(lg).numpy(), classe=torch.cat(lc).numpy())


def similaridades(photo_ids, ft: dict, zs: dict) -> tuple[np.ndarray, np.ndarray]:
    """Cossenos com os textos das espécies: (ajustado, original), na ordem de `photo_ids`."""
    txt = zs["texto"].astype(np.float32)
    pf = {int(p): i for i, p in enumerate(ft["photo_id"])}
    pz = {int(p): i for i, p in enumerate(zs["photo_id"])}
    a = ft["imagem"][[pf[int(p)] for p in photo_ids]].astype(np.float32) @ txt.T
    b = zs["imagem"][[pz[int(p)] for p in photo_ids]].astype(np.float32) @ txt.T
    return a, b


def top_k(s: np.ndarray, k: int = 5) -> np.ndarray:
    idx = np.argpartition(-s, k, axis=1)[:, :k]
    return np.take_along_axis(idx, np.argsort(-np.take_along_axis(s, idx, 1), axis=1), 1)


def por_faixa(top5: np.ndarray, y: np.ndarray, n_treino: np.ndarray) -> pd.DataFrame:
    faixa = pd.cut(n_treino[y], FAIXAS_TREINO, right=False, labels=ROTULOS_FAIXA)
    d = pd.DataFrame({"faixa": faixa, "top1": top5[:, 0] == y, "top5": (top5 == y[:, None]).any(axis=1)})
    return d.groupby("faixa", observed=False).agg(imagens=("top1", "size"), top1=("top1", "mean"),
                                                  top5=("top5", "mean"))


def ajustar(rec: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    r = t.rotulos(rec)
    tab = r["tabela"]
    va = (tab["split"] == "validation").to_numpy() & (r["y_especie"] >= 0)
    y = r["y_especie"][va]
    n_treino = r["esp"].set_index("especie")["n_treino"].reindex(r["especies"]).to_numpy()
    a, b = similaridades(tab.loc[va, "photo_id"], np.load(SAIDAS), np.load(PASTA / "embeddings_bioclip2.npz",
                                                                               allow_pickle=True))
    linhas = []
    for alfa in ALFAS:
        f = por_faixa(top_k(alfa * a + (1 - alfa) * b), y, n_treino)
        geral = por_faixa(top_k(alfa * a + (1 - alfa) * b), y, np.full_like(n_treino, 100))
        linhas.append({"alfa": alfa, "media_faixas_top1": f["top1"].mean(), "top1": geral["top1"].iloc[-1],
                       "top5": geral["top5"].iloc[-1],
                       **{f"top1_{k}": v for k, v in f["top1"].items()},
                       **{f"top5_{k}": v for k, v in f["top5"].items()}})
    tab_alfa = pd.DataFrame(linhas)
    melhor = float(tab_alfa.loc[tab_alfa["media_faixas_top1"].idxmax(), "alfa"])
    return melhor, tab_alfa


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("etapa", choices=["saidas", "ajustar"])
    args = p.parse_args(argv)
    rec = pd.read_parquet(PASTA / "recortes.parquet")
    if args.etapa == "saidas":
        saidas(rec)
        return
    melhor, tab = ajustar(rec)
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    tab.to_csv(RESULTADOS / "combinacao_alfa_validacao.csv", index=False)
    (DESTINO / "combinacao.json").write_text(json.dumps({"alfa": melhor, "epoca": 10}), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(tab.round(3).to_string(index=False))
    print("alfa escolhido:", melhor)


if __name__ == "__main__":
    main()
