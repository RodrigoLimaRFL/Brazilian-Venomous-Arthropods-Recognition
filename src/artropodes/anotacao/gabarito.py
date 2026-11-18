"""Amostra do gabarito de caixas delimitadoras e tarefas para o Label Studio.

O gabarito (~200 imagens marcadas à mão) serve para comparar detectores pré-treinados
e calibrar a regra de aceitação automática das caixas. A amostra é estratificada por
classe e retirada só de train/validation, para que nenhuma decisão use os conjuntos
de teste.

Uso:
    python -m artropodes.anotacao.gabarito [--n 200] [--saida data/anotacao/gabarito]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

SPLITS_PERMITIDOS = ("train", "validation")


def amostrar(df: pd.DataFrame, n: int, seed: int = 42, splits=SPLITS_PERMITIDOS) -> pd.DataFrame:
    """Amostra estratificada: o mesmo número de imagens por classe; classes com menos
    imagens que a cota entram inteiras, e a sobra é redistribuída entre as demais."""
    base = df[df["split"].isin(splits)]
    disponiveis = base.groupby("classe").size().sort_values()
    cotas: dict[str, int] = {}
    restante, classes = n, list(disponiveis.index)
    while classes:
        cota = restante // len(classes)
        pequenas = [c for c in classes if disponiveis[c] <= cota]
        if not pequenas:
            extras = restante - cota * len(classes)
            # a sobra da divisão vai para as classes com mais imagens disponíveis
            for i, c in enumerate(sorted(classes, key=lambda c: -disponiveis[c])):
                cotas[c] = cota + (1 if i < extras else 0)
            break
        for c in pequenas:
            cotas[c] = int(disponiveis[c])
            restante -= cotas[c]
            classes.remove(c)
    partes = [
        base[base["classe"] == c].sample(k, random_state=seed)
        for c, k in cotas.items()
    ]
    return pd.concat(partes).sort_values(["classe", "photo_id"]).reset_index(drop=True)


def caminho_relativo(arquivo: str, raiz: Path) -> str:
    return Path(arquivo).resolve().relative_to(raiz.resolve()).as_posix()


def tarefas_label_studio(amostra: pd.DataFrame, raiz: Path) -> list[dict]:
    """Tarefas com as imagens servidas pelo armazenamento local do Label Studio
    (LOCAL_FILES_DOCUMENT_ROOT = raiz do projeto)."""
    return [
        {
            "data": {
                "image": f"/data/local-files/?d={caminho_relativo(r.arquivo, raiz)}",
                "photo_id": int(r.photo_id),
                "observation_id": int(r.observation_id),
                "classe": r.classe,
                "grupo": r.grupo,
                "split": r.split,
                "observation_url": r.observation_url,
            }
        }
        for r in amostra.itertuples()
    ]


def carregar_export(caminho: str | Path) -> pd.DataFrame:
    """Lê o export JSON do Label Studio: uma linha por caixa, em pixels da imagem original,
    com a coluna `grupo` (aglomerado). Usa a anotação enviada mais recente de cada tarefa;
    tarefas sem nenhuma caixa aparecem com coordenadas vazias (NaN)."""
    linhas = []
    for t in json.loads(Path(caminho).read_text(encoding="utf-8")):
        anots = [a for a in t.get("annotations", []) if not a.get("was_cancelled")]
        if not anots:
            continue
        res = max(anots, key=lambda a: a.get("updated_at") or "")["result"]
        grupos = {r["id"] for r in res if r["type"] == "choices" and "grupo" in r["value"].get("choices", [])}
        base = {"photo_id": int(t["data"]["photo_id"]), "classe": t["data"]["classe"]}
        rects = [r for r in res if r["type"] == "rectanglelabels"]
        for r in rects:
            v, w, h = r["value"], r["original_width"], r["original_height"]
            x1, y1 = v["x"] / 100 * w, v["y"] / 100 * h
            linhas.append({**base, "x1": x1, "y1": y1, "x2": x1 + v["width"] / 100 * w,
                           "y2": y1 + v["height"] / 100 * h, "grupo": r["id"] in grupos})
        if not rects:
            linhas.append({**base, "x1": None, "y1": None, "x2": None, "y2": None, "grupo": False})
    return pd.DataFrame(linhas)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--final", default="data/metadados/final.parquet")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--saida", default="data/anotacao/gabarito")
    p.add_argument("--raiz", default=".", help="raiz servida pelo Label Studio (LOCAL_FILES_DOCUMENT_ROOT)")
    args = p.parse_args(argv)

    amostra = amostrar(pd.read_parquet(args.final), args.n, args.seed)
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    amostra.drop(columns=["fontes_domesticas"], errors="ignore").to_csv(saida / "amostra.csv", index=False)
    tarefas = tarefas_label_studio(amostra, Path(args.raiz))
    (saida / "tarefas.json").write_text(json.dumps(tarefas, ensure_ascii=False, indent=1), encoding="utf-8")
    print(amostra.groupby("classe").size().to_string())
    print(f"{len(amostra)} imagens -> {saida / 'tarefas.json'}")


if __name__ == "__main__":
    main()
