"""Linha de base zero-shot do BioCLIP 2 na identificação de espécies das classes-alvo.

Antes do ajuste fino: cada recorte é comparado com o texto "a photo of <ordem> <família>
<espécie>." de todas as espécies das classes-alvo (as de todos os conjuntos, inclusive as
que não têm exemplo de treino). Mede top-1 e top-5 da espécie e o acerto da classe obtida
pela espécie prevista, separando as espécies pelo número de exemplos de treino.

Os embeddings das imagens ficam salvos em data/recortes/embeddings_bioclip2.npz e são
reaproveitados no ajuste fino.

    python -m artropodes.classificacao.zero_shot embeddings   # .venv-det (GPU)
    python -m artropodes.classificacao.zero_shot avaliar --split validation
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PASTA = Path("data/recortes")
RESULTADOS = Path("resultados/classificador")
MODELO = "hf-hub:imageomics/bioclip-2"
FAIXAS_TREINO = [0, 1, 5, 20, 100, np.inf]  # exemplos de treino da espécie: [0], [1,5), ...


def especies_alvo(rec: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por espécie das classes-alvo, com o número de exemplos de treino."""
    alvo = rec[(rec["classe"] != "outro") & rec["especie"].notna()]
    esp = alvo.groupby("especie").agg(classe=("classe", "first"), ordem=("ordem", "first"),
                                      familia=("familia", "first")).reset_index()
    n = alvo[alvo["split"] == "train"].groupby("especie").size()
    esp["n_treino"] = esp["especie"].map(n).fillna(0).astype(int)
    return esp


def textos(esp: pd.DataFrame) -> list[str]:
    return [f"a photo of {r.ordem} {r.familia} {r.especie}." for r in esp.itertuples()]


def _carregar(dispositivo):
    import open_clip

    modelo, _, pre = open_clip.create_model_and_transforms(MODELO)
    return modelo.to(dispositivo).eval(), pre, open_clip.get_tokenizer(MODELO)


def embeddings(rec: pd.DataFrame, lote: int = 64) -> None:
    import torch
    from PIL import Image
    from tqdm import tqdm

    disp = "cuda" if torch.cuda.is_available() else "cpu"
    modelo, pre, tok = _carregar(disp)
    rec = rec[rec["recorte"].notna()].reset_index(drop=True)
    saidas = []
    with torch.no_grad(), torch.autocast(disp, dtype=torch.float16):
        for i in tqdm(range(0, len(rec), lote), desc="imagens"):
            x = torch.stack([pre(Image.open(c).convert("RGB")) for c in rec["recorte"].iloc[i:i + lote]]).to(disp)
            saidas.append(torch.nn.functional.normalize(modelo.encode_image(x).float(), dim=-1).cpu().numpy())
        esp = especies_alvo(pd.read_parquet(PASTA / "recortes.parquet"))
        t = [modelo.encode_text(tok(textos(esp.iloc[i:i + 256])).to(disp)).float()
             for i in range(0, len(esp), 256)]
        txt = torch.nn.functional.normalize(torch.cat(t), dim=-1).cpu().numpy()
    np.savez_compressed(PASTA / "embeddings_bioclip2.npz", photo_id=rec["photo_id"].to_numpy(),
                        imagem=np.concatenate(saidas).astype(np.float16), especie=esp["especie"].to_numpy(),
                        texto=txt.astype(np.float16))


def avaliar(rec: pd.DataFrame, split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    z = np.load(PASTA / "embeddings_bioclip2.npz", allow_pickle=True)
    esp = especies_alvo(rec).set_index("especie").loc[z["especie"]].reset_index()
    pos = {int(p): i for i, p in enumerate(z["photo_id"])}
    alvo = rec[(rec["split"] == split) & (rec["classe"] != "outro") & rec["especie"].notna() & rec["photo_id"].isin(pos)]
    img = z["imagem"][[pos[p] for p in alvo["photo_id"]]].astype(np.float32)
    sim = img @ z["texto"].astype(np.float32).T
    top5 = np.argsort(-sim, axis=1)[:, :5]
    idx = {e: i for i, e in enumerate(esp["especie"])}
    verd = alvo["especie"].map(idx).to_numpy()
    res = alvo[["photo_id", "classe", "especie"]].assign(
        prevista=esp["especie"].to_numpy()[top5[:, 0]], top1=top5[:, 0] == verd,
        top5=(top5 == verd[:, None]).any(axis=1),
        classe_ok=esp["classe"].to_numpy()[top5[:, 0]] == alvo["classe"].to_numpy(),
        n_treino=alvo["especie"].map(esp.set_index("especie")["n_treino"]).to_numpy())
    res["faixa_treino"] = pd.cut(res["n_treino"], FAIXAS_TREINO, right=False,
                                 labels=["0", "1–4", "5–19", "20–99", "100+"])
    resumo = lambda g: pd.Series({"imagens": len(g), "especies": g["especie"].nunique(),  # noqa: E731
                                  "top1": g["top1"].mean(), "top5": g["top5"].mean(),
                                  "classe_pela_especie": g["classe_ok"].mean()})
    por_faixa = res.groupby("faixa_treino", observed=False).apply(resumo)
    por_faixa.loc["total"] = resumo(res)
    por_classe = res.groupby("classe").apply(resumo)
    return por_faixa, por_classe


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("etapa", choices=["embeddings", "avaliar"])
    p.add_argument("--split", default="validation")
    args = p.parse_args(argv)
    rec = pd.read_parquet(PASTA / "recortes.parquet")
    if args.etapa == "embeddings":
        embeddings(rec)
        return
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    por_faixa, por_classe = avaliar(rec, args.split)
    por_faixa.to_csv(RESULTADOS / f"zero_shot_especies_{args.split}_por_faixa.csv")
    por_classe.to_csv(RESULTADOS / f"zero_shot_especies_{args.split}_por_classe.csv")
    pd.set_option("display.width", 200)
    print(por_faixa.round(3).to_string(), "\n")
    print(por_classe.round(3).to_string())


if __name__ == "__main__":
    main()
