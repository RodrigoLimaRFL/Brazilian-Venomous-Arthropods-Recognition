"""Detector final de artrópodes (YOLO, classe única) treinado nos rótulos consolidados.

Rótulos: data/anotacao/preanotacao/caixas_finais.parquet (etapa `consolidar` da
pré-anotação). Imagem sem caixas = nenhum artrópode visível (entra como fundo).

Conjuntos:
  - treino: split train; validação: split validation;
  - as 200 imagens do gabarito (caixas desenhadas do zero) ficam fora do treino e da
    validação, para comparar os modelos numa referência independente da pré-anotação;
  - test e test_casa não são usados aqui (ficam para a avaliação final).

Comparação dos tamanhos (mesmas épocas, imagem 640, lote e semente): AP50, AP75,
AP50-95 e o ponto de melhor F1, no gabarito e na validação.
Na rodada final, o YOLO11m (lote 16 no limite dos 8 GB da GPU) travou o computador duas
vezes e foi retomado da época 15 com lote 8 e 2 workers (`train(resume=True, batch=8,
workers=2)`); o Ultralytics acumula gradientes até o lote nominal de 64, então cada passo do
otimizador continua vendo 64 imagens.

Etapas (treinar e prever no ambiente .venv-det):
    python -m artropodes.deteccao.detector montar
    python -m artropodes.deteccao.detector treinar --modelo yolo11s.pt yolo11m.pt
    python -m artropodes.deteccao.detector prever  --modelo yolo11s.pt yolo11m.pt
    python -m artropodes.deteccao.detector avaliar --modelo yolo11s.pt yolo11m.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from artropodes.anotacao import metricas as m
from artropodes.anotacao.gabarito import carregar_export
from artropodes.anotacao.pseudorotulos import _ligar, linhas_yolo, prever

PASTA_PRE = Path("data/anotacao/preanotacao")
PASTA = Path("data/yolo/final")
RESULTADOS = Path("resultados/detector")
IOUS_COCO = np.round(np.arange(0.5, 0.96, 0.05), 2)
EPOCAS, LOTE, IMAGEM = 40, 16, 640


def conjuntos(imagens: pd.DataFrame) -> dict[str, list[int]]:
    fora = imagens["situacao"] == "gabarito"
    return {
        "train": sorted(int(x) for x in imagens.loc[(imagens["split"] == "train") & ~fora, "photo_id"]),
        "val": sorted(int(x) for x in imagens.loc[(imagens["split"] == "validation") & ~fora, "photo_id"]),
        "gabarito": sorted(int(x) for x in imagens.loc[fora, "photo_id"]),
    }


def montar(df: pd.DataFrame, imagens: pd.DataFrame, caixas: pd.DataFrame, cj: dict, destino: Path) -> Path:
    """Dataset no formato do Ultralytics; imagem sem caixas ganha arquivo de rótulo vazio."""
    arquivo = df.set_index("photo_id")["arquivo"]
    img = imagens.set_index("photo_id")
    por_img = dict(tuple(caixas.groupby("photo_id")))
    vazio = caixas.iloc[0:0]
    for sub in ("train", "val"):
        (destino / "images" / sub).mkdir(parents=True, exist_ok=True)
        (destino / "labels" / sub).mkdir(parents=True, exist_ok=True)
        for pid in cj[sub]:
            r = img.loc[pid]
            _ligar(Path(arquivo[pid]), destino / "images" / sub / f"{pid}.jpg")
            linhas = linhas_yolo(por_img.get(pid, vazio), r["largura_img"], r["altura_img"])
            (destino / "labels" / sub / f"{pid}.txt").write_text("".join(f"{x}\n" for x in linhas), encoding="utf-8")
    yaml = destino / "dataset.yaml"
    yaml.write_text(f"path: {destino.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
                    "names:\n  0: artropode\n", encoding="utf-8")
    return yaml


def treinar(yaml: Path, modelo: str, destino: Path, epocas: int = EPOCAS, lote: int = LOTE) -> Path:
    from ultralytics import YOLO

    nome = Path(modelo).stem
    YOLO(modelo).train(data=str(yaml), epochs=epocas, imgsz=IMAGEM, batch=lote, patience=10, seed=0,
                       workers=4, project=str(destino.resolve()), name=nome, exist_ok=True, plots=True)
    return destino / nome / "weights" / "best.pt"


# ----------------------------------------------------------------------------- avaliação

def metricas(pred: pd.DataFrame, ref: pd.DataFrame, ids) -> dict:
    """AP50, AP75, AP50-95 e o ponto de melhor F1 de `pred` contra `ref` nas imagens `ids`."""
    ids = set(ids)
    pred = pred[pred["photo_id"].isin(ids)]
    ref = ref[ref["photo_id"].isin(ids)].dropna(subset=["x1"])
    n = len(ref)
    aps = {float(t): m.average_precision(m.precisao_recall(m.casar(pred, ref, t), n)) for t in IOUS_COCO}
    melhor = m.melhor_limiar(m.casar(pred, ref, 0.5), n)
    return {"imagens": len(ids), "caixas": n, "ap50": aps[0.5], "ap75": aps[0.75],
            "ap50_95": float(np.mean(list(aps.values()))),
            **{k: melhor[k] for k in ("limiar", "precisao", "recall", "f1", "iou_medio")}}


def recall_por_classe(pred: pd.DataFrame, ref: pd.DataFrame, ids, classe: pd.Series, limiar: float) -> pd.Series:
    """Recall (IoU >= 0,5) por classe da imagem, no limiar dado."""
    ids = set(ids)
    pred = pred[pred["photo_id"].isin(ids) & (pred["score"] >= limiar)]
    ref = ref[ref["photo_id"].isin(ids)].dropna(subset=["x1"])
    p_img = dict(tuple(pred.groupby("photo_id")))
    linhas = []
    for pid, r in ref.groupby("photo_id"):
        r = r.reset_index(drop=True)
        tp = set()
        if pid in p_img:
            c = m.casar_imagem(p_img[pid], r)
            tp = set(c.loc[c["status"] == "tp", "gold_idx"].astype(int))
        linhas += [{"classe": classe.get(pid), "achada": int(i in tp)} for i in range(len(r))]
    return pd.DataFrame(linhas).groupby("classe")["achada"].mean()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("etapa", choices=["montar", "treinar", "prever", "avaliar"])
    p.add_argument("--modelo", nargs="+", default=["yolo11s.pt"])
    p.add_argument("--final", default="data/metadados/final.parquet")
    p.add_argument("--gabarito", default="data/anotacao/gabarito/export.json")
    p.add_argument("--epocas", type=int, default=EPOCAS)
    p.add_argument("--lote", type=int, default=LOTE)
    args = p.parse_args(argv)
    df = pd.read_parquet(args.final)
    imagens = pd.read_parquet(PASTA_PRE / "imagens_finais.parquet")
    caixas = pd.read_parquet(PASTA_PRE / "caixas_finais.parquet")

    if args.etapa == "montar":
        cj = conjuntos(imagens)
        yaml = montar(df, imagens, caixas, cj, PASTA)
        (PASTA / "conjuntos.json").write_text(json.dumps(cj), encoding="utf-8")
        n_cx = imagens.set_index("photo_id")["n_caixas"]
        vazias = {s: int((n_cx.loc[cj[s]] == 0).sum()) for s in ("train", "val")}
        print({k: len(v) for k, v in cj.items()}, "| sem caixas:", vazias, "->", yaml)
        return

    cj = json.loads((PASTA / "conjuntos.json").read_text(encoding="utf-8"))
    if args.etapa == "treinar":
        for mod in args.modelo:
            print("pesos:", treinar(PASTA / "dataset.yaml", mod, PASTA, args.epocas, args.lote), flush=True)
        return
    if args.etapa == "prever":
        ids = cj["gabarito"] + cj["val"]
        arquivos = df.set_index("photo_id").loc[ids, "arquivo"]
        for mod in args.modelo:
            nome = Path(mod).stem
            prever(PASTA / nome / "weights" / "best.pt", arquivos).to_parquet(PASTA / f"previsoes_{nome}.parquet",
                                                                             index=False)
        return

    # avaliar
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    gold = carregar_export(args.gabarito)
    val_ref = caixas[caixas["photo_id"].isin(set(cj["val"]))]
    gdino = pd.read_parquet("data/anotacao/gabarito/previsoes_grounding-dino-base.parquet")
    gdino = gdino[gdino["estrategia"] == "especifico"].dropna(subset=["score"])
    classe = imagens.set_index("photo_id")["classe"]
    linhas, recalls = [], {}
    for mod in args.modelo:
        nome = Path(mod).stem
        pred = pd.read_parquet(PASTA / f"previsoes_{nome}.parquet")
        for ref_nome, ref, ids in (("gabarito", gold, cj["gabarito"]), ("validação", val_ref, cj["val"])):
            r = metricas(pred, ref, ids)
            linhas.append({"modelo": nome, "referencia": ref_nome, **r})
            if ref_nome == "validação":
                recalls[nome] = recall_por_classe(pred, ref, ids, classe, r["limiar"])
    linhas.append({"modelo": "grounding-dino-base", "referencia": "gabarito",
                   **metricas(gdino, gold, cj["gabarito"])})
    tab = pd.DataFrame(linhas)
    tab.to_csv(RESULTADOS / "comparacao.csv", index=False)
    rc = pd.DataFrame(recalls)
    rc.to_csv(RESULTADOS / "recall_por_classe_validacao.csv")
    pd.set_option("display.width", 200)
    print(tab.round(3).to_string(index=False))
    print(rc.round(3).to_string())


if __name__ == "__main__":
    main()
