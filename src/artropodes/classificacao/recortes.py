"""Recortes do artrópode da observação para o classificador.

Uma imagem pode ter vários artrópodes (a presa da aranha, um inseto ao fundo), mas a classe
do iNaturalist é a do animal observado. Regra: o animal da observação é a **maior caixa**
da imagem; as demais não entram no classificador.

Origem das caixas:
  - train e validation: caixas consolidadas (data/anotacao/preanotacao/caixas_finais.parquet);
    imagem sem caixas (nenhum artrópode visível) fica de fora;
  - test e test_casa: caixas do detector final (YOLO11m) com confiança >= LIMIAR, como o
    sistema vai rodar; imagem sem detecção fica registrada como `sem_deteccao` e sem recorte.

O recorte ganha uma margem de MARGEM do lado da caixa em cada direção (limitada à imagem).

Etapas:
    python -m artropodes.classificacao.recortes detectar   # .venv-det: YOLO11m nos testes
    python -m artropodes.classificacao.recortes recortar
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from artropodes.anotacao.preanotacao import COLS

PASTA_PRE = Path("data/anotacao/preanotacao")
PASTA_YOLO = Path("data/yolo/final")
PASTA = Path("data/recortes")
DETECTOR = PASTA_YOLO / "yolo11m" / "weights" / "best.pt"
LIMIAR = 0.37  # melhor F1 do YOLO11m na validação (resultados/detector/comparacao.csv)
MARGEM = 0.10
SPLITS_TESTE = ("test", "test_casa")


def maior_caixa(caixas: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por imagem: a caixa de maior área."""
    area = (caixas["x2"] - caixas["x1"]) * (caixas["y2"] - caixas["y1"])
    return caixas.assign(_a=area).sort_values(["photo_id", "_a"], ascending=[True, False]) \
        .drop_duplicates("photo_id").drop(columns="_a").reset_index(drop=True)


def com_margem(x1, y1, x2, y2, largura, altura, margem=MARGEM):
    mx, my = (x2 - x1) * margem, (y2 - y1) * margem
    return (max(0, int(x1 - mx)), max(0, int(y1 - my)), min(int(largura), int(round(x2 + mx))),
            min(int(altura), int(round(y2 + my))))


def caixas_escolhidas(imagens: pd.DataFrame, consolidadas: pd.DataFrame, detectadas: pd.DataFrame,
                      limiar: float = LIMIAR) -> pd.DataFrame:
    """Uma linha por imagem com a caixa escolhida e a origem; imagens de teste sem detecção
    entram com sem_deteccao=True e caixa vazia."""
    teste = imagens["split"].isin(SPLITS_TESTE)
    ids_tv = set(imagens.loc[~teste, "photo_id"])
    ids_te = set(imagens.loc[teste, "photo_id"])
    tv = maior_caixa(consolidadas[consolidadas["photo_id"].isin(ids_tv)])
    tv = tv.assign(origem_caixa="consolidada")
    det = detectadas[detectadas["photo_id"].isin(ids_te) & (detectadas["score"] >= limiar)]
    te = maior_caixa(det).assign(origem_caixa="yolo11m")
    faltam = sorted(ids_te - set(te["photo_id"]))
    sem = pd.DataFrame({"photo_id": faltam, "origem_caixa": "yolo11m"})
    out = pd.concat([tv, te, sem], ignore_index=True)
    out["sem_deteccao"] = out["x1"].isna()
    n = (consolidadas.groupby("photo_id").size().reindex(ids_tv).dropna().astype(int).to_dict()
         | det.groupby("photo_id").size().to_dict())
    out["n_caixas_imagem"] = out["photo_id"].map(n).fillna(0).astype(int)
    return out[["photo_id", *COLS, "score", "origem_caixa", "n_caixas_imagem", "sem_deteccao"]]


def recortar(escolha: pd.DataFrame, df: pd.DataFrame, destino: Path) -> pd.DataFrame:
    from PIL import Image
    from tqdm import tqdm

    meta = df.set_index("photo_id")
    caminhos = []
    for r in tqdm(escolha.itertuples(), total=len(escolha), desc="recortes"):
        if r.sem_deteccao:
            caminhos.append(None)
            continue
        m = meta.loc[r.photo_id]
        saida = destino / m["split"] / f"{r.photo_id}.jpg"
        if not saida.exists():
            saida.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(m["arquivo"]) as im:
                im = im.convert("RGB")
                im.crop(com_margem(r.x1, r.y1, r.x2, r.y2, *im.size)).save(saida, quality=95)
        caminhos.append(saida.as_posix())
    return escolha.assign(recorte=caminhos)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("etapa", choices=["detectar", "recortar"])
    p.add_argument("--final", default="data/metadados/final.parquet")
    args = p.parse_args(argv)
    df = pd.read_parquet(args.final)
    imagens = pd.read_parquet(PASTA_PRE / "imagens_finais.parquet")
    det_path = PASTA_YOLO / "previsoes_yolo11m_testes.parquet"

    if args.etapa == "detectar":
        from artropodes.anotacao.pseudorotulos import prever

        ids = imagens.loc[imagens["split"].isin(SPLITS_TESTE), "photo_id"]
        prever(DETECTOR, df.set_index("photo_id").loc[ids, "arquivo"]).to_parquet(det_path, index=False)
        return

    escolha = caixas_escolhidas(imagens, pd.read_parquet(PASTA_PRE / "caixas_finais.parquet"),
                                pd.read_parquet(det_path))
    rec = recortar(escolha, df, PASTA)
    cols = ["photo_id", "split", "classe", "grupo", "peconhento", "papel", "ordem", "familia", "genero",
            "especie", "taxon_nome", "taxon_rank"]
    rec = rec.merge(df[cols], on="photo_id", how="left")
    rec.to_parquet(PASTA / "recortes.parquet", index=False)
    tab = rec.groupby("split").agg(imagens=("photo_id", "size"), sem_deteccao=("sem_deteccao", "sum"),
                                   varias_caixas=("n_caixas_imagem", lambda x: int((x > 1).sum())))
    print(tab.to_string())


if __name__ == "__main__":
    main()
