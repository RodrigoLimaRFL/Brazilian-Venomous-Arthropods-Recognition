"""O que a revisão humana mudou nas caixas sugeridas pelo detector.

Compara, em cada tarefa de um export do Label Studio, as caixas da pré-anotação (a
`prediction` de onde a anotação partiu) com as caixas enviadas pelo revisor. O Label
Studio mantém o `id` da região quando a caixa sugerida é mantida ou mexida, então:

  - mantida:    região da sugestão presente, com as mesmas coordenadas;
  - ajustada:   região da sugestão presente, com coordenadas alteradas;
  - removida:   região da sugestão ausente da anotação. Subdividida em "duplicata" (IoU
                >= 0,5 com uma caixa final), "dentro de grupo" (>= 80% da área dentro de uma
                caixa final marcada como grupo) e "falso positivo" (o resto);
  - adicionada: região da anotação que não veio da sugestão. Subdividida em "imagem sem
                sugestão" e "imagem com sugestão" (artrópode que o detector deixou passar).

Uso (vários exports em ordem cronológica: se a imagem aparece em mais de um, vale o último):
    python -m artropodes.anotacao.estatisticas_revisao --splits test test_casa
        --export data/anotacao/preanotacao/export_revisao_2026-11-24.json
                 data/anotacao/preanotacao/export_revisao_teste.json
        --saida resultados/revisao_teste
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from artropodes.anotacao.metricas import COLS, FRACAO_DENTRO_GRUPO, _fracao_dentro, iou

IOU_DUPLICATA = 0.5
TOLERANCIA = 1e-6  # em pontos percentuais: abaixo disso a caixa não foi mexida
FAIXAS_SCORE = [0.36, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
EVENTOS = ["mantida", "ajustada", "removida", "adicionada"]


def _caixa(r: dict) -> list[float]:
    v, w, h = r["value"], r["original_width"], r["original_height"]
    x1, y1 = v["x"] / 100 * w, v["y"] / 100 * h
    return [x1, y1, x1 + v["width"] / 100 * w, y1 + v["height"] / 100 * h]


def _mexida(a: dict, b: dict) -> bool:
    return any(abs(a["value"][k] - b["value"][k]) > TOLERANCIA for k in ("x", "y", "width", "height"))


def eventos(tarefas: list[dict]) -> pd.DataFrame:
    """Uma linha por caixa (sugerida e/ou final) com o evento da revisão."""
    linhas = []
    for t in tarefas:
        anots = [a for a in t.get("annotations", []) if not a.get("was_cancelled")]
        if not anots:
            continue
        a = max(anots, key=lambda a: a.get("updated_at") or "")
        sug = {r["id"]: r for r in (a.get("prediction") or {}).get("result", []) if r["type"] == "rectanglelabels"}
        res = a["result"]
        fin = {r["id"]: r for r in res if r["type"] == "rectanglelabels"}
        grupos = {r["id"] for r in res if r["type"] == "choices" and "grupo" in r["value"].get("choices", [])}
        d = t["data"]
        base = {"photo_id": int(d["photo_id"]), "split": d.get("split"), "classe": d.get("classe"),
                "grupo_taxon": d.get("grupo"), "n_sugeridas": len(sug), "n_finais": len(fin),
                "tempo_s": a.get("lead_time")}
        cx_fin = np.array([_caixa(r) for r in fin.values()]).reshape(-1, 4)
        cx_grp = np.array([_caixa(r) for i, r in fin.items() if i in grupos]).reshape(-1, 4)
        for i, r in sug.items():
            c = _caixa(r)
            linha = {**base, "score": r.get("score"), **dict(zip(COLS, c))}
            if i in fin:
                mexida = _mexida(r, fin[i])
                linha.update(evento="ajustada" if mexida else "mantida", grupo=i in grupos,
                             iou_ajuste=float(iou([c], [_caixa(fin[i])])[0, 0]),
                             razao_area=_area(_caixa(fin[i])) / _area(c))
            else:
                motivo = "falso positivo"
                if len(cx_fin) and iou([c], cx_fin).max() >= IOU_DUPLICATA:
                    motivo = "duplicata"
                elif len(cx_grp) and _fracao_dentro(np.array([c]), cx_grp).max() >= FRACAO_DENTRO_GRUPO:
                    motivo = "dentro de grupo"
                linha.update(evento="removida", motivo=motivo, grupo=False)
            linhas.append(linha)
        for i, r in fin.items():
            if i not in sug:
                linhas.append({**base, **dict(zip(COLS, _caixa(r))), "evento": "adicionada", "grupo": i in grupos,
                               "motivo": "imagem com sugestão" if sug else "imagem sem sugestão"})
        if not sug and not fin:
            linhas.append({**base, "evento": None, "grupo": False})  # sem sugestão e confirmada vazia
    return pd.DataFrame(linhas)


def _area(c) -> float:
    return max(c[2] - c[0], 0) * max(c[3] - c[1], 0)


def por_imagem(ev: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por imagem, com a contagem de cada evento e o tipo de alteração."""
    cont = pd.crosstab(ev["photo_id"], ev["evento"]).reindex(columns=EVENTOS, fill_value=0)
    info = ev.groupby("photo_id")[["split", "classe", "grupo_taxon", "n_sugeridas", "n_finais", "tempo_s"]].first()
    img = info.join(cont).fillna({e: 0 for e in EVENTOS})
    img["n_grupo"] = ev.groupby("photo_id")["grupo"].sum().astype(int)
    # grupo marcado numa caixa sugerida (nas adicionadas, a marcação já faz parte da adição)
    em_sugerida = ev["grupo"].astype(bool) & ev["evento"].isin(["mantida", "ajustada"])
    img["grupo_marcado"] = ev[em_sugerida].groupby("photo_id").size().reindex(img.index, fill_value=0)
    mud = img[["ajustada", "removida", "adicionada", "grupo_marcado"]] > 0
    nomes = np.array(["ajuste", "remoção", "adição", "grupo"])
    img["tipo"] = [("só " + nomes[m][0]) if m.sum() == 1 else ("mista" if m.any() else "sem alteração")
                   for m in mud.to_numpy()]
    return img.reset_index()


def resumo(ev: pd.DataFrame, img: pd.DataFrame, por: str = "split") -> pd.DataFrame:
    """Contagens de caixas e de imagens por `por` (split ou grupo taxonômico), com total."""
    def bloco(e, i):
        sug = e[e["evento"].isin(["mantida", "ajustada", "removida"])]
        rem = e[e["evento"] == "removida"]["motivo"].value_counts()
        adi = e[e["evento"] == "adicionada"]["motivo"].value_counts()
        aj = e[e["evento"] == "ajustada"]
        n = lambda ev_: int((e["evento"] == ev_).sum())  # noqa: E731
        return {
            "imagens": len(i),
            "caixas sugeridas": len(sug),
            "mantidas": n("mantida"), "ajustadas": n("ajustada"), "removidas": n("removida"),
            "adicionadas": n("adicionada"),
            "caixas finais": n("mantida") + n("ajustada") + n("adicionada"),
            "% sugeridas mantidas": 100 * n("mantida") / max(len(sug), 1),
            "% sugeridas ajustadas": 100 * n("ajustada") / max(len(sug), 1),
            "% sugeridas removidas": 100 * n("removida") / max(len(sug), 1),
            "removidas: falso positivo": int(rem.get("falso positivo", 0)),
            "removidas: duplicata": int(rem.get("duplicata", 0)),
            "removidas: dentro de grupo": int(rem.get("dentro de grupo", 0)),
            "adicionadas: imagem sem sugestão": int(adi.get("imagem sem sugestão", 0)),
            "adicionadas: imagem com sugestão": int(adi.get("imagem com sugestão", 0)),
            "IoU mediano do ajuste": float(aj["iou_ajuste"].median()) if len(aj) else np.nan,
            "caixas marcadas grupo": int(e["grupo"].sum()),
            "caixas sugeridas marcadas grupo": int((e["grupo"].astype(bool) & e["evento"].isin(["mantida", "ajustada"])).sum()),
            "imagens sem alteração": int((i["tipo"] == "sem alteração").sum()),
            "imagens só com ajuste": int((i["tipo"] == "só ajuste").sum()),
            "imagens só com remoção": int((i["tipo"] == "só remoção").sum()),
            "imagens só com adição": int((i["tipo"] == "só adição").sum()),
            "imagens só com marcação de grupo": int((i["tipo"] == "só grupo").sum()),
            "imagens com alteração mista": int((i["tipo"] == "mista").sum()),
            "imagens sem sugestão": int((i["n_sugeridas"] == 0).sum()),
            "imagens finais sem caixas": int((i["n_finais"] == 0).sum()),
            "tempo total (h)": i["tempo_s"].sum() / 3600,
        }
    tab = {k: bloco(ev[ev[por] == k], img[img[por] == k]) for k in sorted(img[por].dropna().unique())}
    tab["total"] = bloco(ev, img)
    return pd.DataFrame(tab)


def por_score(ev: pd.DataFrame) -> pd.DataFrame:
    """Destino das caixas sugeridas por faixa de confiança do detector."""
    sug = ev[ev["evento"].isin(["mantida", "ajustada", "removida"])].copy()
    rotulos = [f"{a:.2f}–{b:.2f}" for a, b in zip(FAIXAS_SCORE, FAIXAS_SCORE[1:])]
    sug["faixa"] = pd.cut(sug["score"], FAIXAS_SCORE, labels=rotulos, right=False)
    tab = pd.crosstab(sug["faixa"], sug["evento"], dropna=False).reindex(columns=["mantida", "ajustada", "removida"], fill_value=0)
    tab["total"] = tab.sum(axis=1)
    tab["% removida"] = 100 * tab["removida"] / tab["total"].where(tab["total"] > 0)
    return tab


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", nargs="+", default=["data/anotacao/preanotacao/export_revisao_teste.json"])
    p.add_argument("--splits", nargs="+", default=None, help="só estes conjuntos (padrão: todos)")
    p.add_argument("--saida", default="resultados/revisao_teste")
    args = p.parse_args(argv)

    tarefas = {}
    for caminho in args.export:  # o export posterior substitui o anterior para a mesma imagem
        for t in json.loads(Path(caminho).read_text(encoding="utf-8")):
            if args.splits is None or t["data"].get("split") in args.splits:
                tarefas[int(t["data"]["photo_id"])] = t
    ev = eventos(list(tarefas.values()))
    img = por_imagem(ev)
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    tab_split, tab_taxon, tab_score = resumo(ev, img, "split"), resumo(ev, img, "grupo_taxon"), por_score(ev)
    tab_split.to_csv(saida / "resumo_por_split.csv", float_format="%.2f")
    tab_taxon.to_csv(saida / "resumo_por_grupo_taxonomico.csv", float_format="%.2f")
    tab_score.to_csv(saida / "sugestoes_por_score.csv", float_format="%.2f")
    pd.set_option("display.width", 200)
    print(tab_split.round(2).to_string(), "\n")
    print(tab_score.round(1).to_string(), "\n")
    print(tab_taxon.loc[["imagens", "caixas sugeridas", "ajustadas", "removidas", "adicionadas",
                         "caixas marcadas grupo"]].to_string())


if __name__ == "__main__":
    main()
