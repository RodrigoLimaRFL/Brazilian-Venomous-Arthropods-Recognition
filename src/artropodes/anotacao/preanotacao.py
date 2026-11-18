"""Pré-anotação do dataset inteiro com o Grounding DINO (base) e fila de revisão.

Configuração escolhida na comparação com o gabarito (resultados/comparacao_detectores):
  - Grounding DINO (base), prompt com o termo da classe (estratégia "especifico");
  - imagem aceita automaticamente se tem ao menos uma caixa com confiança >= 0,65; as
    caixas aceitas são as com confiança >= 0,65 (no gabarito: 81% das imagens, 95,1% corretas);
  - as demais vão para revisão no Label Studio, com as caixas de confiança >= 0,36
    (limiar de melhor F1) já desenhadas como sugestão;
  - as imagens do gabarito usam as caixas marcadas à mão.

Etapas:
    # 1. detecção (ambiente .venv-det; retoma de onde parou)
    python -m artropodes.anotacao.preanotacao detectar
    # 2. decisão e tarefas de revisão (qualquer ambiente)
    python -m artropodes.anotacao.preanotacao revisao
    # 3. depois da revisão no Label Studio: junta as caixas revisadas às aceitas
    python -m artropodes.anotacao.preanotacao consolidar
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

import pandas as pd

from artropodes.anotacao.gabarito import carregar_export, tarefas_label_studio

MODELO = "grounding-dino-base"
ESTRATEGIA = "especifico"
LIMIAR_ACEITE = 0.65
LIMIAR_SUGESTAO = 0.36
ORDEM_SPLITS = ("train", "validation", "test", "test_casa")
COLS = ["x1", "y1", "x2", "y2"]


# ----------------------------------------------------------------------------- 1. detecção

def detectar(df: pd.DataFrame, pasta: Path, lote: int = 500) -> None:
    """Roda o detector em todas as imagens, gravando uma parte a cada `lote` imagens.
    Imagens sem nenhuma caixa ganham uma linha com score vazio (para saber que foram
    processadas). Partes já gravadas são puladas, então a execução pode ser retomada."""
    import torch
    from PIL import Image
    from tqdm import tqdm

    from artropodes.anotacao.deteccao import CLASSES, pos_processar, termos

    partes = pasta / "partes"
    partes.mkdir(parents=True, exist_ok=True)
    feitas = set()
    for f in partes.glob("parte_*.parquet"):
        feitas |= set(pd.read_parquet(f, columns=["photo_id"])["photo_id"])
    df = df.assign(_o=df["split"].map({s: i for i, s in enumerate(ORDEM_SPLITS)}))
    pendentes = df[~df["photo_id"].isin(feitas)].sort_values(["_o", "classe", "photo_id"])
    print(f"{len(feitas)} imagens já processadas, {len(pendentes)} pendentes")
    if pendentes.empty:
        return

    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    det = CLASSES[MODELO](MODELO, dispositivo)
    n_partes = len(list(partes.glob("parte_*.parquet")))
    barra = tqdm(total=len(pendentes), desc="Grounding DINO")
    for inicio in range(0, len(pendentes), lote):
        linhas = []
        for r in pendentes.iloc[inicio:inicio + lote].itertuples():
            img = Image.open(r.arquivo).convert("RGB")
            caixas, scores, _ = pos_processar(*det.detectar(img, termos(r.classe, ESTRATEGIA)))
            base = {"photo_id": r.photo_id, "largura_img": img.size[0], "altura_img": img.size[1]}
            for (x1, y1, x2, y2), s in zip(caixas.tolist(), scores.tolist()):
                linhas.append({**base, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": s})
            if len(scores) == 0:
                linhas.append({**base, "x1": None, "y1": None, "x2": None, "y2": None, "score": None})
            barra.update()
        destino = partes / f"parte_{n_partes:04d}.parquet"
        pd.DataFrame(linhas).to_parquet(destino.with_suffix(".tmp"), index=False)
        destino.with_suffix(".tmp").replace(destino)  # parte só conta quando gravada por inteiro
        n_partes += 1
    barra.close()


def carregar_previsoes(pasta: Path) -> pd.DataFrame:
    partes = sorted((pasta / "partes").glob("parte_*.parquet"))
    if not partes:
        raise FileNotFoundError(f"nenhuma parte em {pasta / 'partes'}; rode a etapa 'detectar'")
    return pd.concat([pd.read_parquet(f) for f in partes], ignore_index=True)


# ----------------------------------------------------------------------------- 2. decisão

def decidir(df: pd.DataFrame, prev: pd.DataFrame, gold: pd.DataFrame | None = None,
            limiar_aceite: float = LIMIAR_ACEITE, limiar_sugestao: float = LIMIAR_SUGESTAO):
    """Situação de cada imagem e caixas propostas.

    Retorna (imagens, caixas):
      imagens: photo_id, classe, split, situacao ("gabarito" | "aceita" | "revisar"),
               n_caixas, score_max, largura_img, altura_img
      caixas:  photo_id, x1..y2, score, grupo, origem ("gabarito" | "automatica" | "sugestao")
    """
    gold = gold if gold is not None else pd.DataFrame(columns=["photo_id", *COLS, "grupo"])
    ids_gold = set(gold["photo_id"])
    tam = prev.groupby("photo_id")[["largura_img", "altura_img"]].first()
    validas = prev.dropna(subset=["score"])
    score_max = validas.groupby("photo_id")["score"].max()

    aceitas_ids = set(score_max[score_max >= limiar_aceite].index) - ids_gold
    proc = set(prev["photo_id"])
    img = df[["photo_id", "classe", "split"]].copy()
    img["situacao"] = "revisar"
    img.loc[img["photo_id"].isin(aceitas_ids), "situacao"] = "aceita"
    img.loc[img["photo_id"].isin(ids_gold), "situacao"] = "gabarito"
    img.loc[~img["photo_id"].isin(proc | ids_gold), "situacao"] = "nao_processada"
    img["score_max"] = img["photo_id"].map(score_max)
    img = img.join(tam, on="photo_id")

    nao_gold = validas[~validas["photo_id"].isin(ids_gold)]
    auto = nao_gold[nao_gold["photo_id"].isin(aceitas_ids) & (nao_gold["score"] >= limiar_aceite)]
    sug = nao_gold[~nao_gold["photo_id"].isin(aceitas_ids) & (nao_gold["score"] >= limiar_sugestao)]
    g = gold.dropna(subset=["x1"])
    caixas = pd.concat([
        g[["photo_id", *COLS, "grupo"]].assign(score=1.0, origem="gabarito"),
        auto[["photo_id", *COLS, "score"]].assign(grupo=False, origem="automatica"),
        sug[["photo_id", *COLS, "score"]].assign(grupo=False, origem="sugestao"),
    ], ignore_index=True)
    caixas["grupo"] = caixas["grupo"].astype(bool)
    n = caixas[caixas["origem"] != "sugestao"].groupby("photo_id").size()
    img["n_caixas"] = img["photo_id"].map(n).fillna(0).astype(int)
    return img.reset_index(drop=True), caixas


def tarefas_revisao(df: pd.DataFrame, imagens: pd.DataFrame, caixas: pd.DataFrame, raiz: Path) -> list[dict]:
    """Tarefas do Label Studio para as imagens a revisar, com as sugestões do detector
    como `predictions` (caixas já desenhadas; o revisor corrige e envia)."""
    rev = imagens[imagens["situacao"] == "revisar"]
    base = df.set_index("photo_id").loc[rev["photo_id"]].reset_index()
    tarefas = tarefas_label_studio(base, raiz)
    sug = dict(tuple(caixas[caixas["origem"] == "sugestao"].groupby("photo_id")))
    tam = imagens.set_index("photo_id")[["largura_img", "altura_img"]]
    for t in tarefas:
        pid = t["data"]["photo_id"]
        w, h = (int(v) for v in tam.loc[pid])
        resultado = []
        for c in sug.get(pid, pd.DataFrame(columns=[*COLS, "score"])).itertuples():
            resultado.append({
                "id": uuid.uuid4().hex[:10], "type": "rectanglelabels", "from_name": "caixa", "to_name": "image",
                "original_width": w, "original_height": h, "image_rotation": 0, "score": float(c.score),
                "value": {"x": c.x1 / w * 100, "y": c.y1 / h * 100, "width": (c.x2 - c.x1) / w * 100,
                          "height": (c.y2 - c.y1) / h * 100, "rotation": 0, "rectanglelabels": ["artrópode"]},
            })
        smax = max((r["score"] for r in resultado), default=0.0)
        t["predictions"] = [{"model_version": f"{MODELO}/{ESTRATEGIA}", "score": smax, "result": resultado}]
    return tarefas


def consolidar(imagens: pd.DataFrame, caixas: pd.DataFrame, revisadas: pd.DataFrame):
    """Junta as revisões (export do Label Studio, via `carregar_export`) às caixas aceitas
    e às do gabarito. Imagem revisada sem caixas = nenhum artrópode visível.

    Retorna (imagens, caixas_finais); em imagens, situacao passa a "revisada" para as
    imagens revisadas, e as que faltam revisar continuam como "revisar"."""
    revisadas = revisadas[revisadas["photo_id"].isin(imagens.loc[imagens["situacao"] == "revisar", "photo_id"])]
    ids_rev = set(revisadas["photo_id"])
    rev = revisadas.dropna(subset=["x1"])
    finais = pd.concat([
        caixas[caixas["origem"].isin(["gabarito", "automatica"])],
        rev[["photo_id", *COLS, "grupo"]].assign(score=1.0, origem="revisada"),
    ], ignore_index=True)
    finais["grupo"] = finais["grupo"].astype(bool)
    img = imagens.copy()
    img.loc[img["photo_id"].isin(ids_rev), "situacao"] = "revisada"
    img["n_caixas"] = img["photo_id"].map(finais.groupby("photo_id").size()).fillna(0).astype(int)
    return img, finais


def resumo(imagens: pd.DataFrame) -> pd.DataFrame:
    tab = imagens.groupby(["split", "situacao"]).size().unstack(fill_value=0)
    tab = tab.reindex([s for s in ORDEM_SPLITS if s in tab.index])
    tab.loc["total"] = tab.sum()
    tab["imagens"] = tab.sum(axis=1)
    if "aceita" in tab:
        tab["% aceita"] = (tab["aceita"] / tab["imagens"] * 100).round(1)
    return tab


# ----------------------------------------------------------------------------- CLI

def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("etapa", choices=["detectar", "revisao", "consolidar"])
    p.add_argument("--export-revisao", default="data/anotacao/preanotacao/export_revisao.json",
                   help="export JSON do projeto de revisão (etapa consolidar)")
    p.add_argument("--final", default="data/metadados/final.parquet")
    p.add_argument("--gabarito", default="data/anotacao/gabarito/export.json")
    p.add_argument("--pasta", default="data/anotacao/preanotacao")
    p.add_argument("--raiz", default=".", help="raiz servida pelo Label Studio (LOCAL_FILES_DOCUMENT_ROOT)")
    p.add_argument("--lote", type=int, default=500)
    args = p.parse_args(argv)
    df = pd.read_parquet(args.final)
    pasta = Path(args.pasta)

    if args.etapa == "detectar":
        detectar(df, pasta, args.lote)
        return

    if args.etapa == "consolidar":
        imagens, caixas = consolidar(pd.read_parquet(pasta / "imagens.parquet"),
                                     pd.read_parquet(pasta / "caixas.parquet"), carregar_export(args.export_revisao))
        imagens.to_parquet(pasta / "imagens_finais.parquet", index=False)
        caixas.to_parquet(pasta / "caixas_finais.parquet", index=False)
        print(resumo(imagens).to_string())
        return

    prev = carregar_previsoes(pasta)
    gold = carregar_export(args.gabarito) if Path(args.gabarito).exists() else None
    imagens, caixas = decidir(df, prev, gold)
    imagens.to_parquet(pasta / "imagens.parquet", index=False)
    caixas.to_parquet(pasta / "caixas.parquet", index=False)
    tarefas = tarefas_revisao(df, imagens, caixas, Path(args.raiz))
    (pasta / "tarefas_revisao.json").write_text(json.dumps(tarefas, ensure_ascii=False), encoding="utf-8")
    tab = resumo(imagens)
    tab.to_csv(pasta / "resumo.csv")
    print(tab.to_string())
    print(f"{len(tarefas)} tarefas de revisão -> {pasta / 'tarefas_revisao.json'}")


if __name__ == "__main__":
    main()
