"""Erros dos rótulos da pré-anotação em função da confiança do Grounding DINO.

Para cada imagem, os rótulos são os da pré-anotação: as caixas com confiança >= 0,65 se a
imagem tem alguma (aceite automático), senão as com confiança >= 0,36 (sugestões). Os
erros são contados contra duas referências:
  - gabarito: 200 imagens desenhadas do zero (cobre toda a faixa de confiança);
  - revisões: imagens da fila de revisão corrigidas no Label Studio (confiança < 0,65).

Tipos de erro (casamento com IoU >= 0,5, marcação de grupo tratada como caixa comum):
  - caixa a mais: caixa do rótulo sem artrópode correspondente na referência;
  - artrópode sem caixa: caixa da referência que o rótulo não cobre.

Regressão de Poisson (ligação log) do número de erros por imagem contra a confiança
máxima do Grounding DINO na imagem, ajustada separadamente para cada referência, só onde
a pré-anotação tem caixas (confiança >= 0,36).

Uso:
    python -m artropodes.anotacao.erros_confianca
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator

from artropodes.anotacao import metricas as m
from artropodes.anotacao.gabarito import carregar_export
from artropodes.anotacao.preanotacao import (
    COLS, ESTRATEGIA, LIMIAR_ACEITE, LIMIAR_SUGESTAO, carregar_previsoes, carregar_revisoes,
)
from artropodes.graficos import AZUL, LARANJA, LARGURA_TEXTO, SUPERFICIE, TEXTO_SEC, configurar_fonte, numero

TIPOS = {"n_erros": "Todos os erros", "n_fp": "Caixas a mais", "n_fn": "Artrópodes sem caixa"}
FONTES = {"gabarito": ("Gabarito (200 imagens)", AZUL), "revisao": ("Revisões", LARANJA)}
# faixas alinhadas aos limiares da pré-anotação (nenhuma faixa atravessa 0,36 ou 0,65)
FAIXAS = [0, 0.2, 0.36, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.0]
MIN_POR_FAIXA = 5
# abaixo de 0,36 a pré-anotação não tem caixas (rótulo = "nenhum artrópode"): outro regime,
# fora da regressão
X_MIN_AJUSTE = 0.36


def rotulos_preanotacao(pred: pd.DataFrame) -> pd.DataFrame:
    """Caixas que a pré-anotação atribui a cada imagem (regra de aceite + sugestões)."""
    smax = pred.groupby("photo_id")["score"].transform("max")
    lim = np.where(smax >= LIMIAR_ACEITE, LIMIAR_ACEITE, LIMIAR_SUGESTAO)
    return pred[pred["score"] >= lim]


def erros_por_imagem(pred: pd.DataFrame, ref: pd.DataFrame, ids) -> pd.DataFrame:
    """Uma linha por imagem: confiança máxima do detector e contagem de cada tipo de erro."""
    smax = pred.groupby("photo_id")["score"].max()
    rot = rotulos_preanotacao(pred)
    p_img, r_img = dict(tuple(rot.groupby("photo_id"))), dict(tuple(ref.groupby("photo_id")))
    vp, vr = rot.iloc[0:0], ref.iloc[0:0]
    linhas = []
    for pid in ids:
        p = p_img.get(pid, vp)
        r = r_img.get(pid, vr).dropna(subset=["x1"]).reset_index(drop=True)
        c = m.casar_imagem(p, r, usar_grupo=False)
        tp = int((c["status"] == "tp").sum()) if len(c) else 0
        fp = int((c["status"] == "fp").sum()) if len(c) else 0
        linhas.append({"photo_id": pid, "score_max": float(smax.get(pid, 0.0)), "n_fp": fp, "n_fn": len(r) - tp})
    d = pd.DataFrame(linhas)
    d["n_erros"] = d["n_fp"] + d["n_fn"]
    return d


def poisson(x: np.ndarray, y: np.ndarray, iteracoes: int = 50) -> dict:
    """Regressão de Poisson log(mu) = b0 + b1 x por IRLS. Erros-padrão de Wald corrigidos
    pela sobredispersão (quase-Poisson: covariância multiplicada por max(1, dispersão))."""
    X = np.column_stack([np.ones_like(x), x])
    b = np.array([math.log(max(y.mean(), 1e-6)), 0.0])
    for _ in range(iteracoes):
        mu = np.exp(X @ b)
        z = X @ b + (y - mu) / mu
        W = mu
        novo = np.linalg.solve(X.T @ (W[:, None] * X), X.T @ (W * z))
        if np.max(np.abs(novo - b)) < 1e-10:
            b = novo
            break
        b = novo
    mu = np.exp(X @ b)
    dispersao = float(np.sum((y - mu) ** 2 / mu) / (len(y) - 2))
    cov = np.linalg.inv(X.T @ (mu[:, None] * X)) * max(1.0, dispersao)
    ep = np.sqrt(np.diag(cov))

    def desvio(mu_):
        termo = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu_), 0.0)
        return 2 * np.sum(termo - (y - mu_))

    dev, dev0 = desvio(mu), desvio(np.full_like(y, y.mean(), dtype=float))
    zb = b[1] / ep[1]
    return {"b0": b[0], "b1": b[1], "ep_b0": ep[0], "ep_b1": ep[1], "cov": cov,
            "p_b1": math.erfc(abs(zb) / math.sqrt(2)),
            "razao_por_0.1": math.exp(0.1 * b[1]),
            "razao_por_0.1_ic": (math.exp(0.1 * (b[1] - 1.96 * ep[1])), math.exp(0.1 * (b[1] + 1.96 * ep[1]))),
            "desvio_explicado": 1 - dev / dev0 if dev0 > 0 else np.nan,
            "dispersao": dispersao,
            "n": len(y), "x_min": float(x.min()), "x_max": float(x.max())}


def curva(aj: dict, xs: np.ndarray):
    X = np.column_stack([np.ones_like(xs), xs])
    eta = X @ np.array([aj["b0"], aj["b1"]])
    ep = np.sqrt(np.einsum("ij,jk,ik->i", X, aj["cov"], X))
    return np.exp(eta), np.exp(eta - 1.96 * ep), np.exp(eta + 1.96 * ep)


def faixas(d: pd.DataFrame, col: str) -> pd.DataFrame:
    """Média de erros por imagem em faixas de confiança, com IC 95% (aproximação normal)."""
    f = pd.cut(d["score_max"].clip(0, 0.9999), FAIXAS, right=False)
    g = d.groupby(f, observed=True)[col].agg(["mean", "std", "size"])
    g = g[g["size"] >= MIN_POR_FAIXA]
    g["centro"] = d.groupby(f, observed=True)["score_max"].mean().loc[g.index]
    meia = 1.96 * g["std"].fillna(0) / np.sqrt(g["size"])
    g["lo"], g["hi"] = (g["mean"] - meia).clip(lower=0), g["mean"] + meia
    return g


def grafico(dados: dict, ajustes: dict, col: str, saida: Path) -> None:
    fig, ax = plt.subplots(figsize=(LARGURA_TEXTO, 3.4))
    for fonte, d in dados.items():
        nome, cor = FONTES[fonte]
        aj = ajustes[(fonte, col)]
        xs = np.linspace(aj["x_min"], aj["x_max"], 200)
        mu, lo, hi = curva(aj, xs)
        ax.fill_between(xs, lo, hi, color=cor, alpha=0.14, linewidth=0)
        ax.plot(xs, mu, color=cor, linewidth=2, solid_capstyle="round", label=f"{nome}: regressão de Poisson")
        g = faixas(d, col)
        ax.errorbar(g["centro"], g["mean"], yerr=[g["mean"] - g["lo"], g["hi"] - g["mean"]], fmt="o",
                    color=cor, ecolor=cor, elinewidth=1, capsize=0, markersize=5,
                    markeredgecolor=SUPERFICIE, markeredgewidth=1, label=f"{nome}: média por faixa (IC 95%)")
    for lim, texto in ((LIMIAR_SUGESTAO, "sugestão"), (LIMIAR_ACEITE, "aceite automático")):
        ax.axvline(lim, color=TEXTO_SEC, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.text(lim + 0.008, 0.98, f"{texto} ({numero(lim, 2)})", transform=ax.get_xaxis_transform(),
                fontsize=8.5, color=TEXTO_SEC, va="top")
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.xaxis.set_major_formatter(lambda v, _: numero(v, 1))
    ax.yaxis.set_major_formatter(lambda v, _: numero(v, 1))
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Confiança máxima do Grounding DINO na imagem")
    ax.set_ylabel(f"{TIPOS[col]} por imagem")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, columnspacing=1.6, handlelength=1.6, fontsize=8.5)
    fig.savefig(saida.with_suffix(".pdf"))
    fig.savefig(saida.with_suffix(".png"), dpi=200)
    plt.close(fig)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gabarito", default="data/anotacao/gabarito/export.json")
    p.add_argument("--previsoes-gabarito", default="data/anotacao/gabarito/previsoes_grounding-dino-base.parquet")
    p.add_argument("--export-revisao", nargs="+", default=["data/anotacao/preanotacao/export_revisao_2026-11-24.json",
                                                         "data/anotacao/preanotacao/export_revisao_teste.json"])
    p.add_argument("--saida", default="resultados/erros_vs_confianca")
    args = p.parse_args(argv)

    gold = carregar_export(args.gabarito)
    pg = pd.read_parquet(args.previsoes_gabarito)
    pg = pg[pg["estrategia"] == ESTRATEGIA].dropna(subset=["score"])[["photo_id", *COLS, "score"]]
    pasta = Path("data/anotacao/preanotacao")
    imagens = pd.read_parquet(pasta / "imagens.parquet")
    rev = carregar_revisoes(args.export_revisao)
    rev = rev[rev["photo_id"].isin(imagens.loc[imagens["situacao"] == "revisar", "photo_id"])]
    pr = carregar_previsoes(pasta).dropna(subset=["score"])[["photo_id", *COLS, "score"]]
    dados = {"gabarito": erros_por_imagem(pg, gold, sorted(gold["photo_id"].unique())),
             "revisao": erros_por_imagem(pr, rev, sorted(rev["photo_id"].unique()))}

    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    configurar_fonte()
    ajustes, linhas = {}, []
    for col in TIPOS:
        for fonte, d in dados.items():
            d = d[d["score_max"] >= X_MIN_AJUSTE]
            aj = poisson(d["score_max"].to_numpy(float), d[col].to_numpy(float))
            ajustes[(fonte, col)] = aj
            linhas.append({"tipo": TIPOS[col], "referencia": fonte, "imagens": aj["n"],
                           "erros_por_imagem": d[col].mean(), "b0": aj["b0"], "b1": aj["b1"],
                           "ep_b1": aj["ep_b1"], "p_b1": aj["p_b1"], "razao_por_0.1": aj["razao_por_0.1"],
                           "razao_ic_lo": aj["razao_por_0.1_ic"][0], "razao_ic_hi": aj["razao_por_0.1_ic"][1],
                           "desvio_explicado": aj["desvio_explicado"], "dispersao": aj["dispersao"],
                           "prev_0.36": math.exp(aj["b0"] + 0.36 * aj["b1"]),
                           "prev_0.65": math.exp(aj["b0"] + 0.65 * aj["b1"]),
                           "prev_0.90": math.exp(aj["b0"] + 0.90 * aj["b1"])})
        grafico(dados, ajustes, col, saida / f"erros_{col.removeprefix('n_')}")
    tab = pd.DataFrame(linhas)
    tab.to_csv(saida / "regressao_poisson.csv", index=False, float_format="%.4f")
    pd.concat([d.assign(referencia=f) for f, d in dados.items()]).to_csv(saida / "erros_por_imagem.csv", index=False)
    pd.set_option("display.width", 250)
    print(tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
