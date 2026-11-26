"""Rejeição de entradas fora da distribuição pelo energy score (Liu et al., 2020).

A partir dos logits da cabeça de classe (BioCLIP 2 ajustado, época 10), a energia é

    E(x) = -T * logsumexp(logits / T),   T = 1

e quanto menor, mais confiante. O sistema responde "não identificado" quando:
  - a energia é maior que o limiar (confiança baixa);
  - a classe prevista é "outro" (o animal não pertence a nenhuma classe-alvo);
  - o detector não encontrou artrópode (sem recorte).

O limiar é o mais rigoroso (que rejeita mais) em que o recall médio das classes peçonhentas na
validação cai no máximo 1 ponto percentual em relação a não rejeitar nada. Uma imagem
peçonhenta rejeitada conta como erro no recall.

    python -m artropodes.classificacao.rejeicao ajustar
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from artropodes.classificacao import treino as t
from artropodes.classificacao.combinacao import SAIDAS
from artropodes.classificacao.zero_shot import PASTA

DESTINO, RESULTADOS = t.DESTINO, t.RESULTADOS
TEMPERATURA = 1.0
PERDA_MAXIMA = 0.01  # queda máxima do recall médio das peçonhentas na validação
NAO_IDENTIFICADO = "nao_identificado"


def energia(logits: np.ndarray, temperatura: float = TEMPERATURA) -> np.ndarray:
    return -temperatura * logsumexp(np.asarray(logits, float) / temperatura, axis=1)


def recall_medio(y: np.ndarray, p: np.ndarray, aceita: np.ndarray, classes_idx) -> float:
    """Recall médio das `classes_idx`: acerto só conta se a imagem foi aceita."""
    ok = (p == y) & aceita
    return float(np.nanmean([ok[y == i].mean() if (y == i).any() else np.nan for i in classes_idx]))


def curva(y: np.ndarray, logits: np.ndarray, peconhentas, outro: int) -> pd.DataFrame:
    """Métricas na validação para cada limiar candidato (as próprias energias, do maior ao menor)."""
    e, p = energia(logits), logits.argmax(1)
    pec, ppec = np.isin(y, peconhentas), np.isin(p, peconhentas)
    linhas = []
    for lim in np.r_[np.inf, np.sort(np.unique(e))[::-1]]:
        aceita = e <= lim
        linhas.append({"limiar": lim, "rejeitadas": float((~aceita).mean()),
                       "recall_peconhentas": recall_medio(y, p, aceita, peconhentas),
                       "acc_aceitas": float((p == y)[aceita].mean()) if aceita.any() else np.nan,
                       "peconhentas_rejeitadas": int((pec & ~aceita).sum()),
                       "peconhentas_aceitas_como_inofensivas": int((pec & aceita & ~ppec).sum()),
                       "erros_rejeitados": float(((p != y) & ~aceita).sum() / max((p != y).sum(), 1)),
                       "nao_identificado": float((~aceita | (p == outro)).mean())})
    return pd.DataFrame(linhas)


def escolher(c: pd.DataFrame, perda_maxima: float = PERDA_MAXIMA) -> float:
    """O menor limiar em que o recall das peçonhentas não cai mais que `perda_maxima`."""
    base = c.loc[np.isinf(c["limiar"]), "recall_peconhentas"].iloc[0]
    ok = c[c["recall_peconhentas"] >= base - perda_maxima - 1e-12]
    return float(ok["limiar"].min())


def decidir(logits: np.ndarray, classes: list[str], limiar: float) -> np.ndarray:
    """Classe prevista, ou "não identificado" se a energia passa do limiar ou a classe é "outro"."""
    prev = np.asarray(classes, dtype=object)[np.asarray(logits).argmax(1)]
    return np.where((energia(logits) > limiar) | (prev == "outro"), NAO_IDENTIFICADO, prev)


def logits_validacao(rec: pd.DataFrame) -> tuple[dict, np.ndarray, np.ndarray]:
    r = t.rotulos(rec)
    s = np.load(SAIDAS, allow_pickle=True)
    pos = {int(p): i for i, p in enumerate(s["photo_id"])}
    va = (r["tabela"]["split"] == "validation").to_numpy()
    ids = r["tabela"].loc[va, "photo_id"].astype(int)
    return r, r["y_classe"][va], s["classe"][[pos[p] for p in ids]]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("etapa", choices=["ajustar"])
    p.parse_args(argv)
    r, y, logits = logits_validacao(pd.read_parquet(PASTA / "recortes.parquet"))
    c = curva(y, logits, r["peconhentas"], r["classes"].index("outro"))
    limiar = escolher(c)
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    c.to_csv(RESULTADOS / "rejeicao_curva_validacao.csv", index=False)
    (DESTINO / "rejeicao.json").write_text(json.dumps(
        {"limiar": limiar, "temperatura": TEMPERATURA, "perda_maxima": PERDA_MAXIMA, "epoca": 10}), encoding="utf-8")
    e, prev = energia(logits), logits.argmax(1)
    aceita = e <= limiar
    por_classe = pd.DataFrame([{"classe": cl, "peconhenta": i in r["peconhentas"], "imagens": int((y == i).sum()),
                                "recall_sem_rejeicao": float((prev[y == i] == i).mean()),
                                "recall_com_rejeicao": float(((prev == i) & aceita)[y == i].mean()),
                                "rejeitadas": float((~aceita)[y == i].mean())}
                               for i, cl in enumerate(r["classes"])])
    por_classe.to_csv(RESULTADOS / "rejeicao_por_classe_validacao.csv", index=False)
    pd.set_option("display.width", 200)
    print(c[np.isinf(c["limiar"]) | (c["limiar"] == limiar)].round(4).to_string(index=False), "\n")
    print(por_classe.round(3).to_string(index=False))
    print("limiar escolhido:", round(limiar, 3))


if __name__ == "__main__":
    main()
