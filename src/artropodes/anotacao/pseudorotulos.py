"""Pseudo-rotulagem com um YOLO treinado nas caixas aceitas (rodada 1).

Para não revisar à mão todas as imagens de train/validation que o Grounding DINO não
aceitou, um YOLO é treinado com as caixas já confiáveis (aceitas automaticamente) e
usado como segundo detector nessas imagens. A regra de aceite é calibrada nas imagens da
fila de revisão que já foram revisadas (mesmo tipo de imagem difícil) e conferida no
gabarito, que fica fora do treino. As imagens não aceitas voltam para a revisão, agora com
as caixas do YOLO como sugestão.

Conjuntos:
  - treino do YOLO: imagens "aceita" de train (treino) e validation (validação), sem o gabarito;
  - calibração: imagens de train/validation da fila de revisão já revisadas;
  - pendentes: imagens de train/validation da fila de revisão ainda não revisadas;
  - gabarito: 200 imagens marcadas à mão (comparação YOLO x Grounding DINO).

Etapas (as que usam GPU rodam no ambiente .venv-det):
    python -m artropodes.anotacao.pseudorotulos montar  --export-revisao <exports...>
    python -m artropodes.anotacao.pseudorotulos treinar
    python -m artropodes.anotacao.pseudorotulos prever
    python -m artropodes.anotacao.pseudorotulos calibrar --export-revisao <exports...>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from artropodes.anotacao import metricas as m
from artropodes.anotacao.gabarito import carregar_export
from artropodes.anotacao.preanotacao import (
    COLS, ESTRATEGIA, LIMIAR_SUGESTAO, MODELO, carregar_previsoes, carregar_revisoes, tarefas_revisao,
)

PASTA_PRE = Path("data/anotacao/preanotacao")
PASTA_YOLO = Path("data/yolo/r1")
RESULTADOS = Path("resultados/pseudorotulos_r1")
SPLITS_TREINO = {"train": "train", "validation": "val"}
LIMIARES = np.round(np.arange(0.05, 0.96, 0.01), 2)
IOU_ACORDO = 0.8
ACURACIA_ALVO = 0.95
MIN_ACEITAS = 30
AUDITORIA_POR_CLASSE = 10


# ----------------------------------------------------------------------------- conjuntos

def conjuntos(imagens: pd.DataFrame, revisadas: pd.DataFrame) -> dict[str, set]:
    tv = imagens["split"].isin(SPLITS_TREINO)
    fila = imagens[tv & (imagens["situacao"] == "revisar")]
    feitas = set(revisadas["photo_id"])
    return {
        "treino": set(imagens.loc[tv & (imagens["situacao"] == "aceita"), "photo_id"]),
        "calibracao": set(fila["photo_id"]) & feitas,
        "pendentes": set(fila["photo_id"]) - feitas,
        "gabarito": set(imagens.loc[imagens["situacao"] == "gabarito", "photo_id"]),
    }


def linhas_yolo(caixas: pd.DataFrame, largura: float, altura: float) -> list[str]:
    """Caixas em pixels -> linhas "classe cx cy w h" normalizadas (classe única 0)."""
    out = []
    for c in caixas.itertuples():
        x1, x2 = np.clip([c.x1, c.x2], 0, largura)
        y1, y2 = np.clip([c.y1, c.y2], 0, altura)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        out.append(f"0 {(x1 + x2) / 2 / largura:.6f} {(y1 + y2) / 2 / altura:.6f} "
                   f"{(x2 - x1) / largura:.6f} {(y2 - y1) / altura:.6f}")
    return out


def _ligar(origem: Path, destino: Path) -> None:
    """Hardlink (não ocupa espaço); cópia se o sistema de arquivos não permitir."""
    if destino.exists():
        return
    try:
        os.link(origem, destino)
    except OSError:
        shutil.copy2(origem, destino)


def montar(df: pd.DataFrame, imagens: pd.DataFrame, caixas: pd.DataFrame, ids_treino: set,
           destino: Path) -> Path:
    """Dataset no formato do Ultralytics: images/{train,val} e labels/{train,val}."""
    arquivo = df.set_index("photo_id")["arquivo"]
    img = imagens[imagens["photo_id"].isin(ids_treino)].set_index("photo_id")
    por_img = dict(tuple(caixas[caixas["origem"] == "automatica"].groupby("photo_id")))
    for pid, r in img.iterrows():
        sub = SPLITS_TREINO[r["split"]]
        (destino / "images" / sub).mkdir(parents=True, exist_ok=True)
        (destino / "labels" / sub).mkdir(parents=True, exist_ok=True)
        _ligar(Path(arquivo[pid]), destino / "images" / sub / f"{pid}.jpg")
        linhas = linhas_yolo(por_img[pid], r["largura_img"], r["altura_img"])
        (destino / "labels" / sub / f"{pid}.txt").write_text("\n".join(linhas) + "\n", encoding="utf-8")
    yaml = destino / "dataset.yaml"
    yaml.write_text(f"path: {destino.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
                    "names:\n  0: artropode\n", encoding="utf-8")
    return yaml


# ----------------------------------------------------------------------------- treino e previsão

def treinar(yaml: Path, modelo: str, epocas: int, lote: int, destino: Path) -> Path:
    from ultralytics import YOLO

    YOLO(modelo).train(data=str(yaml), epochs=epocas, imgsz=640, batch=lote, patience=10, seed=0,
                       workers=4, project=str(destino.resolve()), name="treino", exist_ok=True, plots=True)
    return destino / "treino" / "weights" / "best.pt"


def prever(pesos: Path, arquivos: pd.Series, lote: int = 32) -> pd.DataFrame:
    """Previsões do YOLO (confiança >= 0,05, no máximo 30 caixas) para photo_id -> arquivo."""
    from tqdm import tqdm
    from ultralytics import YOLO

    modelo = YOLO(str(pesos))
    linhas = []
    itens = list(arquivos.items())
    for i in tqdm(range(0, len(itens), lote), desc="YOLO"):
        bloco = itens[i:i + lote]
        res = modelo.predict([a for _, a in bloco], conf=0.05, iou=0.6, max_det=30, imgsz=640, verbose=False)
        for (pid, _), r in zip(bloco, res):
            for (x1, y1, x2, y2), s in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                linhas.append({"photo_id": pid, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": s})
    return pd.DataFrame(linhas, columns=["photo_id", *COLS, "score"])


# ----------------------------------------------------------------------------- regra de aceite

def caixas_regra(regra: str, limiar: float, yolo: pd.DataFrame, gdino: pd.DataFrame):
    """Caixas aceitas numa imagem pela regra, ou None (vai para revisão)."""
    a = yolo[yolo["score"] >= limiar]
    if regra == "yolo":
        return a if not a.empty else None
    return m.concordancia(a, gdino[gdino["score"] >= limiar], IOU_ACORDO)


def calibrar(yolo: pd.DataFrame, gdino: pd.DataFrame, referencia: pd.DataFrame, ids,
             limiares=LIMIARES) -> pd.DataFrame:
    """Cobertura e acurácia das regras nas imagens `ids`, contra a `referencia` (revisão
    humana; imagem sem caixas = nenhum artrópode, e aceitar qualquer caixa nela é erro)."""
    ref = dict(tuple(referencia.dropna(subset=["x1"]).groupby("photo_id")))
    y_img, g_img = dict(tuple(yolo.groupby("photo_id"))), dict(tuple(gdino.groupby("photo_id")))
    vazio = yolo.iloc[0:0]
    linhas = []
    for regra in ("yolo", "yolo+gdino"):
        for t in limiares:
            aceitas = corretas = 0
            for pid in ids:
                c = caixas_regra(regra, t, y_img.get(pid, vazio), g_img.get(pid, vazio))
                if c is None:
                    continue
                aceitas += 1
                corretas += pid in ref and m.imagem_correta(c, ref[pid])
            linhas.append({"regra": regra, "limiar": float(t), "aceitas": aceitas,
                           "cobertura": aceitas / len(ids), "acuracia": corretas / aceitas if aceitas else np.nan})
    return pd.DataFrame(linhas)


def escolher(cal: pd.DataFrame, alvo: float = ACURACIA_ALVO) -> pd.Series:
    ok = cal[(cal["acuracia"] >= alvo) & (cal["aceitas"] >= MIN_ACEITAS)]
    if ok.empty:
        raise ValueError(f"nenhuma regra atinge {alvo:.0%} de acurácia com {MIN_ACEITAS}+ imagens")
    return ok.sort_values(["cobertura", "acuracia"], ascending=False).iloc[0]


def wilson(acertos: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = acertos / n
    centro = (p + z * z / (2 * n)) / (1 + z * z / n)
    meia = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centro - meia, centro + meia)


def aplicar(regra: str, limiar: float, yolo: pd.DataFrame, gdino: pd.DataFrame, ids) -> pd.DataFrame:
    y_img, g_img = dict(tuple(yolo.groupby("photo_id"))), dict(tuple(gdino.groupby("photo_id")))
    vazio = yolo.iloc[0:0]
    partes = []
    for pid in ids:
        c = caixas_regra(regra, limiar, y_img.get(pid, vazio), g_img.get(pid, vazio))
        if c is not None:
            partes.append(c.assign(photo_id=pid)[["photo_id", *COLS, "score"]])
    return pd.concat(partes, ignore_index=True) if partes else pd.DataFrame(columns=["photo_id", *COLS, "score"])


def amostra_auditoria(pseudo: pd.DataFrame, imagens: pd.DataFrame, n: int = AUDITORIA_POR_CLASSE,
                      seed: int = 0) -> list:
    """Até `n` imagens aceitas pelo YOLO por classe, para conferência humana."""
    cls = imagens.set_index("photo_id")["classe"]
    ids = pd.Series(pseudo["photo_id"].unique())
    por_classe = ids.groupby(ids.map(cls))
    return sorted(int(x) for _, g in por_classe for x in g.sample(min(n, len(g)), random_state=seed))


# ----------------------------------------------------------------------------- CLI

def _comparar_no_gabarito(yolo: pd.DataFrame, gdino: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for nome, p in (("YOLO (rodada 1)", yolo), ("Grounding DINO (base)", gdino)):
        p = p[p["photo_id"].isin(set(gold["photo_id"]))]
        c = m.casar(p, gold, 0.5)
        melhor = m.melhor_limiar(c, len(gold), LIMIARES)
        linhas.append({"modelo": nome, "ap50": m.average_precision(m.precisao_recall(c, len(gold))),
                       "ap75": m.average_precision(m.precisao_recall(m.casar(p, gold, 0.75), len(gold))),
                       **{k: melhor[k] for k in ("limiar", "precisao", "recall", "f1")},
                       "top1": m.acerto_top1(p, gold)})
    return pd.DataFrame(linhas)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("etapa", choices=["montar", "treinar", "prever", "calibrar"])
    p.add_argument("--export-revisao", nargs="+", default=[str(PASTA_PRE / "export_revisao.json")])
    p.add_argument("--final", default="data/metadados/final.parquet")
    p.add_argument("--gabarito", default="data/anotacao/gabarito/export.json")
    p.add_argument("--modelo", default="yolo11s.pt")
    p.add_argument("--epocas", type=int, default=40)
    p.add_argument("--lote", type=int, default=16)
    p.add_argument("--raiz", default=".")
    args = p.parse_args(argv)
    df = pd.read_parquet(args.final)
    imagens = pd.read_parquet(PASTA_PRE / "imagens.parquet")
    pesos = PASTA_YOLO / "treino" / "weights" / "best.pt"

    if args.etapa == "montar":
        revisadas = carregar_revisoes(args.export_revisao)
        cj = conjuntos(imagens, revisadas)
        yaml = montar(df, imagens, pd.read_parquet(PASTA_PRE / "caixas.parquet"), cj["treino"], PASTA_YOLO)
        (PASTA_YOLO / "conjuntos.json").write_text(json.dumps({k: sorted(int(x) for x in v) for k, v in cj.items()}),
                                                   encoding="utf-8")
        print({k: len(v) for k, v in cj.items()}, "->", yaml)
        return

    cj = {k: set(v) for k, v in json.loads((PASTA_YOLO / "conjuntos.json").read_text(encoding="utf-8")).items()}
    if args.etapa == "treinar":
        print("pesos:", treinar(PASTA_YOLO / "dataset.yaml", args.modelo, args.epocas, args.lote, PASTA_YOLO))
        return
    if args.etapa == "prever":
        ids = cj["calibracao"] | cj["pendentes"] | cj["gabarito"]
        arquivos = df.set_index("photo_id").loc[sorted(ids), "arquivo"]
        prever(pesos, arquivos).to_parquet(PASTA_YOLO / "previsoes_yolo.parquet", index=False)
        return

    # calibrar: escolhe a regra, aplica às pendentes e gera auditoria e fila de revisão
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    yolo = pd.read_parquet(PASTA_YOLO / "previsoes_yolo.parquet")
    gdino = carregar_previsoes(PASTA_PRE).dropna(subset=["score"])[["photo_id", *COLS, "score"]]
    revisadas = carregar_revisoes(args.export_revisao)
    cal_ids = sorted(cj["calibracao"])
    cal = calibrar(yolo, gdino, revisadas[revisadas["photo_id"].isin(cj["calibracao"])], cal_ids)
    cal.to_csv(RESULTADOS / "calibracao.csv", index=False)
    escolha = escolher(cal)
    acertos = int(round(escolha["acuracia"] * escolha["aceitas"]))
    ic = wilson(acertos, int(escolha["aceitas"]))

    gold = carregar_export(args.gabarito).dropna(subset=["x1"])
    comp = _comparar_no_gabarito(yolo, gdino, gold)
    comp.to_csv(RESULTADOS / "gabarito_yolo_vs_gdino.csv", index=False)

    pend = sorted(cj["pendentes"])
    pseudo = aplicar(escolha["regra"], escolha["limiar"], yolo, gdino, pend)
    pseudo.to_parquet(PASTA_PRE / "pseudo_r1.parquet", index=False)
    aceitas = set(pseudo["photo_id"])

    # sugestões para quem volta à revisão: do detector com maior AP50 no gabarito (independente;
    # na calibração o Grounding DINO sai favorecido, pois o revisor partiu das caixas dele)
    restantes = [x for x in pend if x not in aceitas]
    versao = f"yolo-r1/{args.modelo}"
    ap = comp.set_index("modelo")["ap50"]
    if ap["YOLO (rodada 1)"] > ap["Grounding DINO (base)"]:
        ref_cal = revisadas[revisadas["photo_id"].isin(cj["calibracao"])].dropna(subset=["x1"])
        lim_sug = m.melhor_limiar(m.casar(yolo[yolo["photo_id"].isin(cj["calibracao"])], ref_cal),
                                  len(ref_cal), LIMIARES)["limiar"]
        sug, fonte = yolo[yolo["score"] >= lim_sug].assign(grupo=False, origem="sugestao"), versao
    else:
        lim_sug = LIMIAR_SUGESTAO
        sug, fonte = pd.read_parquet(PASTA_PRE / "caixas.parquet"), f"{MODELO}/{ESTRATEGIA}"
    tarefas = tarefas_revisao(df, imagens, sug, Path(args.raiz), ids=restantes, versao=fonte)
    (PASTA_PRE / "tarefas_revisao_treino_r2.json").write_text(json.dumps(tarefas, ensure_ascii=False), encoding="utf-8")
    # auditoria: imagens aceitas pelo YOLO, com as caixas aceitas como sugestão
    aud = amostra_auditoria(pseudo, imagens)
    img_aud = imagens.assign(situacao=np.where(imagens["photo_id"].isin(aud), "revisar", "x"))
    t_aud = tarefas_revisao(df, img_aud, pseudo.assign(grupo=False, origem="sugestao"), Path(args.raiz),
                            ids=aud, versao=versao)
    (PASTA_PRE / "tarefas_auditoria_r1.json").write_text(json.dumps(t_aud, ensure_ascii=False), encoding="utf-8")

    cls = imagens.set_index("photo_id")["classe"]
    por_classe = pd.DataFrame({"pendentes": pd.Series(pend).map(cls).value_counts(),
                               "aceitas_yolo": pd.Series(sorted(aceitas)).map(cls).value_counts()}).fillna(0).astype(int)
    por_classe["% aceitas"] = (por_classe["aceitas_yolo"] / por_classe["pendentes"] * 100).round(1)
    por_classe.to_csv(RESULTADOS / "pendentes_por_classe.csv")
    resumo = {
        "conjuntos": {k: len(v) for k, v in cj.items()},
        "regra": escolha["regra"], "limiar": float(escolha["limiar"]),
        "calibracao": {"cobertura": float(escolha["cobertura"]), "acuracia": float(escolha["acuracia"]),
                       "acuracia_ic95": [float(x) for x in ic], "aceitas": int(escolha["aceitas"])},
        "pendentes": {"total": len(pend), "aceitas_yolo": len(aceitas), "revisar": len(restantes)},
        "sugestoes": fonte, "limiar_sugestao": float(lim_sug), "auditoria": len(aud),
    }
    (RESULTADOS / "resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(resumo, ensure_ascii=False, indent=1))
    print(comp.round(3).to_string(index=False))
    print(por_classe.to_string())


if __name__ == "__main__":
    main()
