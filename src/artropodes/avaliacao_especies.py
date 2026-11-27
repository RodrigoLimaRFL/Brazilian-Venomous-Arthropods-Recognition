"""Avaliação adicional da espécie: por classe, confusões e espécies de importância médica.

Mesmo recorte da avaliação de espécie em artropodes.avaliacao: imagens do split com recorte,
classe diferente de "outro" e espécie entre as 864 do vocabulário. A espécie é avaliada no
recorte, independentemente da classe prevista e da rejeição. Os três modelos são comparados:
BioCLIP 2 original, ajustado e a combinação usada no sistema (alfa da validação).

Espécies de importância médica: só as que a tabela de risco (configs/risco.yaml) cita a partir
do Guia de Animais Peçonhentos do Brasil (MS, 2024): Tityus serrulatus, T. bahiensis,
T. stigmurus e T. obscurus (guia, p. 12-13), o gênero Apis (guia, p. 13) e, nas formigas,
o gênero Solenopsis e Paraponera clavata (guia, p. 120-121).

Saídas em resultados/avaliacao_final/, por split:
  especies_por_classe_<split>.csv        top-1/top-5 por classe e modelo, e onde caem os erros
  especies_confusoes_<split>.csv         pares (verdadeira -> prevista) mais frequentes
  especies_importancia_medica_<split>.csv  acerto, precisão e gênero nas espécies acima

    python -m artropodes.avaliacao_especies --splits test test_casa
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from artropodes.avaliacao import RESULTADOS, wilson
from artropodes.classificacao import combinacao as cb
from artropodes.classificacao import treino as t
from artropodes.classificacao.zero_shot import PASTA

# (nome exibido, prefixo do nome científico). Prefixo terminado em espaço = gênero inteiro.
IMPORTANCIA_MEDICA = [
    ("Tityus serrulatus", "Tityus serrulatus"),
    ("Tityus bahiensis", "Tityus bahiensis"),
    ("Tityus stigmurus", "Tityus stigmurus"),
    ("Tityus obscurus", "Tityus obscurus"),
    ("Apis (gênero)", "Apis "),
    ("Solenopsis (gênero)", "Solenopsis "),
    ("Paraponera clavata", "Paraponera clavata"),
]


def genero(especie: str) -> str:
    return especie.split()[0]


def dados(rec: pd.DataFrame, split: str):
    """Recortes avaliados, rótulos, vocabulário de espécies e top-5 de cada modelo."""
    r = t.rotulos(rec)
    especies = r["especies"]
    idx = {e: i for i, e in enumerate(especies)}
    d = rec[(rec["split"] == split) & rec["recorte"].notna() & (rec["classe"] != "outro")
            & rec["especie"].isin(idx)].reset_index(drop=True)
    y = d["especie"].map(idx).to_numpy()
    alfa = json.loads((t.DESTINO / "combinacao.json").read_text())["alfa"]
    a, b = cb.similaridades(d["photo_id"], np.load(cb.SAIDAS),
                            np.load(PASTA / "embeddings_bioclip2.npz", allow_pickle=True))
    top5 = {"original": cb.top_k(b), "ajustado": cb.top_k(a), "combinado": cb.top_k(alfa * a + (1 - alfa) * b)}
    classe_esp = r["esp"].set_index("especie")["classe"].reindex(especies).to_numpy()
    return d, y, np.asarray(especies, dtype=object), classe_esp, top5


def por_classe(classe: np.ndarray, y: np.ndarray, top5: dict, especies: np.ndarray,
               classe_esp: np.ndarray) -> pd.DataFrame:
    """Top-1/top-5 por classe e modelo; para os erros de top-1 do modelo combinado, a fração
    em que a espécie prevista é do mesmo gênero e da mesma classe."""
    gen = np.array([genero(e) for e in especies], dtype=object)
    linhas = []
    for c in sorted(set(classe)):
        m = classe == c
        lin = {"classe": c, "imagens": int(m.sum()), "especies_presentes": int(len(set(y[m])))}
        for nome, t5 in top5.items():
            lin[f"top1_{nome}"] = float((t5[m, 0] == y[m]).mean())
            lin[f"top5_{nome}"] = float((t5[m] == y[m, None]).any(axis=1).mean())
        p = top5["combinado"][m, 0]
        erro = p != y[m]
        lin["erros_combinado"] = int(erro.sum())
        lin["erros_mesmo_genero"] = float((gen[p[erro]] == gen[y[m][erro]]).mean()) if erro.any() else np.nan
        lin["erros_mesma_classe"] = float((classe_esp[p[erro]] == c).mean()) if erro.any() else np.nan
        lin["genero_top1_combinado"] = float((gen[p] == gen[y[m]]).mean())
        linhas.append(lin)
    return pd.DataFrame(linhas)


def confusoes(y: np.ndarray, pred: np.ndarray, especies: np.ndarray, classe_esp: np.ndarray,
              n: int = 30) -> pd.DataFrame:
    """Pares (verdadeira -> prevista) mais frequentes entre os erros de top-1."""
    erro = pred != y
    c = pd.DataFrame({"verdadeira": especies[y[erro]], "prevista": especies[pred[erro]]})
    tot = pd.Series(especies[y]).value_counts()
    c = c.value_counts().rename("imagens").reset_index()
    c["imagens_da_verdadeira"] = c["verdadeira"].map(tot).astype(int)
    c["fracao_da_verdadeira"] = c["imagens"] / c["imagens_da_verdadeira"]
    c["mesmo_genero"] = [genero(a) == genero(b) for a, b in zip(c["verdadeira"], c["prevista"])]
    cl = dict(zip(especies, classe_esp))
    c["classe_verdadeira"] = c["verdadeira"].map(cl)
    c["classe_prevista"] = c["prevista"].map(cl)
    return c.head(n)


def importancia_medica(y: np.ndarray, top5: dict, especies: np.ndarray, alvos=IMPORTANCIA_MEDICA) -> pd.DataFrame:
    """Por táxon: imagens, top-1/top-5 (acerto da espécie, ou do gênero quando o táxon é um
    gênero), acerto do gênero, precisão do top-1 e a previsão errada mais comum."""
    nomes = pd.Series(especies)
    linhas = []
    for exibido, prefixo in alvos:
        no_taxon = nomes.str.startswith(prefixo).to_numpy()
        m = no_taxon[y]
        lin = {"taxon": exibido, "imagens": int(m.sum())}
        for nome, t5 in top5.items():
            p = t5[:, 0]
            acerto = no_taxon[p[m]] if prefixo.endswith(" ") else (p[m] == y[m])
            em5 = (no_taxon[t5[m]].any(axis=1) if prefixo.endswith(" ") else (t5[m] == y[m, None]).any(axis=1))
            lin[f"top1_{nome}"] = float(acerto.mean()) if m.any() else np.nan
            lin[f"top5_{nome}"] = float(em5.mean()) if m.any() else np.nan
        p = top5["combinado"][:, 0]
        acerto = no_taxon[p[m]] if prefixo.endswith(" ") else (p[m] == y[m])
        k = int(acerto.sum())
        lin["ic95_inf_combinado"], lin["ic95_sup_combinado"] = wilson(k, int(m.sum())) if m.any() else (np.nan, np.nan)
        gen_alvo = genero(prefixo.strip())
        lin["genero_top1_combinado"] = (float(np.mean([genero(e) == gen_alvo for e in especies[p[m]]]))
                                        if m.any() else np.nan)
        previstas = no_taxon[p]  # imagens cujo top-1 cai no táxon
        lin["previstas_combinado"] = int(previstas.sum())
        lin["precisao_combinado"] = float(m[previstas].mean()) if previstas.any() else np.nan
        erradas = especies[p[m][~acerto]]
        lin["erro_mais_comum"] = pd.Series(erradas).mode().iloc[0] if len(erradas) else ""
        linhas.append(lin)
    return pd.DataFrame(linhas)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", nargs="+", default=["test", "test_casa"])
    args = p.parse_args(argv)
    rec = pd.read_parquet(PASTA / "recortes.parquet")
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for split in args.splits:
        d, y, especies, classe_esp, top5 = dados(rec, split)
        tabs = {
            "especies_por_classe": por_classe(d["classe"].to_numpy(), y, top5, especies, classe_esp),
            "especies_confusoes": confusoes(y, top5["combinado"][:, 0], especies, classe_esp),
            "especies_importancia_medica": importancia_medica(y, top5, especies),
        }
        for nome, tab in tabs.items():
            tab.to_csv(RESULTADOS / f"{nome}_{split}.csv", index=False)
            print(f"\n== {nome} ({split})\n{tab.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
