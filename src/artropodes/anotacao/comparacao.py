"""Comparação dos detectores zero-shot com o gabarito: tabelas e gráficos.

Entradas (geradas por `gabarito` e `deteccao`):
  data/anotacao/gabarito/export.json         gabarito exportado do Label Studio
  data/anotacao/gabarito/previsoes_*.parquet previsões dos detectores
  data/anotacao/gabarito/tempos_*.csv        tempo de inferência

Saídas:
  resultados/comparacao_detectores/*.csv, resumo.md e tabelas.tex
  latex/images/deteccao_*.pdf

Uso:
    python -m artropodes.anotacao.comparacao
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MultipleLocator

from artropodes.anotacao import metricas as m
from artropodes.anotacao.gabarito import carregar_export
from artropodes.graficos import (
    AMARELO, AZUL, LARANJA, LARGURA_TEXTO, ORDEM, SUPERFICIE, TEXTO, TEXTO_SEC, VERDE_AGUA,
    configurar_fonte, numero, rotulos_classes,
)

NOMES = {
    "grounding-dino-base": "Grounding DINO (base)",
    "owlv2-base": "OWLv2 (base)",
    "owlv2-large": "OWLv2 (large)",
    "sam3": "SAM 3",
}
CORES = {"grounding-dino-base": AZUL, "owlv2-large": LARANJA, "owlv2-base": VERDE_AGUA, "sam3": AMARELO}
ESTRATEGIAS = {"especifico": "termo da classe", "especifico+generico": "termo da classe + genéricos"}
LIMIARES = np.round(np.arange(0.05, 0.96, 0.01), 2)
IOU_ACORDO = 0.8


# ----------------------------------------------------------------------------- métricas

def avaliar_config(pred: pd.DataFrame, gold: pd.DataFrame, n_boot: int = 1000) -> dict:
    n_gold = len(gold)
    c50 = m.casar(pred, gold, 0.5)
    c75 = m.casar(pred, gold, 0.75)
    ap50 = m.average_precision(m.precisao_recall(c50, n_gold))
    ap75 = m.average_precision(m.precisao_recall(c75, n_gold))
    melhor = m.melhor_limiar(c50, n_gold, LIMIARES)
    top1 = m.acerto_top1(pred, gold)

    # Intervalos de confiança (bootstrap sobre imagens) para AP50 e F1 no limiar escolhido
    rng = np.random.default_rng(0)
    ids = gold["photo_id"].unique()
    por_img_c = dict(tuple(c50.groupby("photo_id")))
    n_por_img = gold.groupby("photo_id").size()
    aps, f1s = [], []
    for _ in range(n_boot):
        amostra = rng.choice(ids, len(ids), replace=True)
        cs = pd.concat([por_img_c[i] for i in amostra if i in por_img_c], ignore_index=True)
        ng = int(n_por_img.loc[amostra].sum())
        aps.append(m.average_precision(m.precisao_recall(cs, ng)))
        f1s.append(m.no_limiar(cs, ng, melhor["limiar"])["f1"])
    return {
        "ap50": ap50, "ap50_ic": tuple(np.percentile(aps, [2.5, 97.5])),
        "ap75": ap75,
        **{k: melhor[k] for k in ("limiar", "precisao", "recall", "f1", "iou_medio")},
        "f1_ic": tuple(np.percentile(f1s, [2.5, 97.5])),
        "top1": top1, "casadas": c50,
    }


def recall_por_classe(casadas: pd.DataFrame, gold: pd.DataFrame, limiar: float) -> pd.Series:
    tp = casadas[(casadas["status"] == "tp") & (casadas["score"] >= limiar)]
    achadas = tp[["photo_id"]].merge(gold[["photo_id", "classe"]].drop_duplicates(), on="photo_id").groupby("classe").size()
    total = gold.groupby("classe").size()
    return (achadas.reindex(total.index, fill_value=0) / total).reindex(ORDEM).dropna()


def regra_aceitacao(pred_a, pred_b, gold, limiares=LIMIARES) -> pd.DataFrame:
    """Cobertura (fração de imagens aceitas automaticamente) e acurácia das aceitas para
    a regra "os dois modelos concordam (IoU >= 0,8) com confiança >= limiar".
    Com pred_b=None, a regra é de um modelo só: aceita as caixas com confiança >= limiar."""
    gold_img = dict(tuple(gold.groupby("photo_id")))
    a_img = dict(tuple(pred_a.groupby("photo_id")))
    b_img = dict(tuple(pred_b.groupby("photo_id"))) if pred_b is not None else {}
    vazio = pred_a.iloc[0:0]
    linhas = []
    for t in limiares:
        aceitas = corretas = 0
        for pid, g in gold_img.items():
            a = a_img.get(pid, vazio)
            a = a[a["score"] >= t]
            if pred_b is None:
                caixas = a if not a.empty else None
            else:
                b = b_img.get(pid, vazio)
                caixas = m.concordancia(a, b[b["score"] >= t], IOU_ACORDO)
            if caixas is None:
                continue
            aceitas += 1
            corretas += m.imagem_correta(caixas, g)
        linhas.append({"limiar": float(t), "cobertura": aceitas / len(gold_img),
                       "acuracia": corretas / aceitas if aceitas else np.nan, "aceitas": aceitas})
    return pd.DataFrame(linhas)


def melhor_ponto(regra: pd.DataFrame, acuracia_min: float) -> pd.Series | None:
    ok = regra[(regra["acuracia"] >= acuracia_min) & (regra["aceitas"] >= 10)]
    return ok.loc[ok["cobertura"].idxmax()] if not ok.empty else None


# ----------------------------------------------------------------------------- gráficos

def grafico_pr(curvas: dict, avaliacoes: dict, saida: Path) -> None:
    fig, eixos = plt.subplots(1, 2, figsize=(LARGURA_TEXTO, 3.1), sharey=True)
    for ax, (estr, titulo) in zip(eixos, ESTRATEGIAS.items()):
        for modelo in NOMES:
            if (modelo, estr) not in curvas:
                continue
            c, av = curvas[(modelo, estr)], avaliacoes[(modelo, estr)]
            ax.plot(c["recall"] * 100, c["precisao"] * 100, color=CORES[modelo], linewidth=2,
                    solid_capstyle="round", label=NOMES[modelo])
            ax.scatter([av["recall"] * 100], [av["precisao"] * 100], s=36, color=CORES[modelo],
                       edgecolor=SUPERFICIE, linewidth=1.5, zorder=3)
        ax.set_title(titulo.capitalize(), fontsize=10, color=TEXTO)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 102)
        ax.xaxis.set_major_locator(MultipleLocator(20))
        ax.yaxis.set_major_locator(MultipleLocator(20))
        pct = FuncFormatter(lambda v, _: f"{numero(v)}%")
        ax.xaxis.set_major_formatter(pct)
        ax.yaxis.set_major_formatter(pct)
        ax.grid(axis="both")
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Recall (IoU $\\geq$ 0,5)")
    eixos[0].set_ylabel("Precisão")
    h, l = eixos[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=len(l), loc="lower left", bbox_to_anchor=(0.06, 0.98), handlelength=1.6,
               columnspacing=1.6)
    fig.savefig(saida)
    plt.close(fig)


def grafico_recall_classes(recalls: pd.DataFrame, saida: Path) -> None:
    classes = [c for c in ORDEM if c in recalls.index]
    y = np.arange(len(classes))
    # cada modelo numa sub-linha, para que valores iguais não se sobreponham;
    # com mais modelos, a figura cresce para manter os pontos separados
    n = len(recalls.columns)
    fig, ax = plt.subplots(figsize=(LARGURA_TEXTO, 5.2 if n <= 3 else 6.8))
    deslocamentos = np.linspace(-0.33, 0.33, n) if n > 1 else [0.0]
    for modelo, dy in zip(recalls.columns, deslocamentos):
        ax.scatter(recalls.loc[classes, modelo] * 100, y + dy, s=30 if n <= 3 else 24, color=CORES[modelo], edgecolor=SUPERFICIE,
                   linewidth=1.2, zorder=3, label=NOMES[modelo])
    for i in y[:-1]:
        ax.axhline(i + 0.5, color="#f0efec", linewidth=0.8, zorder=0)
    rotulos_classes(ax, classes, y)
    ax.invert_yaxis()
    ax.set_xlim(-2, 104)
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{numero(v)}%"))
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("Recall por classe (IoU $\\geq$ 0,5, no limiar de melhor F1)")
    ax.legend(ncol=len(recalls.columns), loc="lower left", bbox_to_anchor=(0, 1.0), handletextpad=0.3,
              columnspacing=1.6)
    fig.savefig(saida)
    plt.close(fig)


def fronteira(regra: pd.DataFrame) -> pd.DataFrame:
    """Pontos de operação não dominados: nenhum outro limiar tem cobertura e acurácia
    maiores ao mesmo tempo."""
    r = regra.dropna(subset=["acuracia"]).sort_values(["cobertura", "acuracia"], ascending=False)
    melhor, manter = -1.0, []
    for i, linha in r.iterrows():
        if linha["acuracia"] > melhor:
            manter.append(i)
            melhor = linha["acuracia"]
    return r.loc[manter].sort_values("cobertura")


def grafico_regras(regras: dict, saida: Path) -> None:
    cores = [AZUL, LARANJA, VERDE_AGUA, AMARELO]
    fig, ax = plt.subplots(figsize=(LARGURA_TEXTO, 3.4))
    for cor, (nome, r) in zip(cores, regras.items()):
        f = fronteira(r[r["aceitas"] >= 10])
        ax.plot(f["cobertura"] * 100, f["acuracia"] * 100, color=cor, linewidth=2, solid_capstyle="round",
                solid_joinstyle="round", marker="o", markersize=4.5, markeredgecolor=SUPERFICIE,
                markeredgewidth=1, label=nome)
    ax.axhline(95, color=TEXTO_SEC, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.text(2, 94.7, "95% de imagens corretas", fontsize=9, color=TEXTO_SEC, va="top")
    pct = FuncFormatter(lambda v, _: f"{numero(v)}%")
    ax.xaxis.set_major_formatter(pct)
    ax.yaxis.set_major_formatter(pct)
    ax.set_xlim(0, 100)
    ax.set_ylim(85, 100.8)
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.grid(axis="both")
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Cobertura: imagens aceitas automaticamente")
    ax.set_ylabel("Imagens aceitas corretas")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, columnspacing=1.6, handlelength=1.6)
    fig.savefig(saida)
    plt.close(fig)


# ----------------------------------------------------------------------------- tabelas

def pct(v, casas=1):
    return "–" if pd.isna(v) else f"{numero(v * 100, casas)}%"


def ic(par, casas=1):
    return f"[{numero(par[0] * 100, casas)}; {numero(par[1] * 100, casas)}]"


def tabela_latex(df: pd.DataFrame, legenda: str, rotulo: str, alinhamento: str) -> str:
    cab = " & ".join(df.columns) + r" \\"
    corpo = "\n".join("    " + " & ".join(str(v) for v in linha) + r" \\" for linha in df.itertuples(index=False))
    return (
        "\\begin{table}[htb]\n  \\centering\n"
        f"  \\caption{{{legenda}}}\n  \\label{{{rotulo}}}\n  \\footnotesize\n"
        f"  \\begin{{tabular}}{{{alinhamento}}}\n    \\toprule\n    {cab}\n    \\midrule\n{corpo}\n"
        "    \\bottomrule\n  \\end{tabular}\n  \\fonte{Elaborado pelo autor.}\n\\end{table}\n"
    ).replace("%", "\\%")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default="data/anotacao/gabarito")
    p.add_argument("--saida", default="resultados/comparacao_detectores")
    p.add_argument("--figuras", default="latex/images")
    args = p.parse_args(argv)

    base, saida, figs = Path(args.dir), Path(args.saida), Path(args.figuras)
    saida.mkdir(parents=True, exist_ok=True)
    gold_todos = carregar_export(base / "export.json")
    gold = gold_todos.dropna(subset=["x1"]).reset_index(drop=True)
    pred = pd.concat([pd.read_parquet(f) for f in sorted(base.glob("previsoes_*.parquet"))], ignore_index=True)
    pred = pred.drop_duplicates(subset=["photo_id", "modelo", "estrategia", "x1", "y1", "x2", "y2"])
    # o arquivo de tempos mais recente prevalece (medições refeitas substituem as antigas)
    tempos = pd.concat([pd.read_csv(f) for f in sorted(base.glob("tempos_*.csv"), key=lambda f: f.stat().st_mtime)]).drop_duplicates(
        subset=["modelo", "estrategia"], keep="last").set_index(["modelo", "estrategia"])["segundos_por_imagem"]
    modelos = [mod for mod in NOMES if mod in set(pred["modelo"])]
    configurar_fonte()

    # 1. Desempenho geral
    avaliacoes, curvas, linhas = {}, {}, []
    for mod in modelos:
        for estr in ESTRATEGIAS:
            pr = pred[(pred["modelo"] == mod) & (pred["estrategia"] == estr)]
            av = avaliar_config(pr, gold)
            avaliacoes[(mod, estr)] = av
            curvas[(mod, estr)] = m.precisao_recall(av["casadas"], len(gold))
            linhas.append({"modelo": mod, "estrategia": estr, **{k: v for k, v in av.items() if k != "casadas"},
                           "segundos_por_imagem": tempos.get((mod, estr), np.nan)})
    geral = pd.DataFrame(linhas)
    geral.to_csv(saida / "desempenho_geral.csv", index=False)

    # Melhor estratégia de cada modelo (maior AP50)
    melhor_estr = {mod: max(ESTRATEGIAS, key=lambda e: avaliacoes[(mod, e)]["ap50"]) for mod in modelos}

    # 2. Recall por classe
    recalls = pd.DataFrame({
        mod: recall_por_classe(avaliacoes[(mod, e)]["casadas"], gold, avaliacoes[(mod, e)]["limiar"])
        for mod, e in melhor_estr.items()
    })
    n_classe = gold.groupby("classe").size()
    recalls.assign(caixas_gabarito=n_classe).to_csv(saida / "recall_por_classe.csv")

    # 3. Regra de aceitação automática
    def so(mod):
        e = melhor_estr[mod]
        return pred[(pred["modelo"] == mod) & (pred["estrategia"] == e)]

    regras = {}
    for a, b in combinations(modelos, 2):
        regras[f"{NOMES[a]} + {NOMES[b]}"] = regra_aceitacao(so(a), so(b), gold)
    melhor_unico = max(modelos, key=lambda mod: avaliacoes[(mod, melhor_estr[mod])]["ap50"])
    regras[f"{NOMES[melhor_unico]} sozinho"] = regra_aceitacao(so(melhor_unico), None, gold)
    pontos = []
    for nome, r in regras.items():
        r.assign(regra=nome).to_csv(saida / f"regra_{len(pontos)}.csv", index=False)
        for alvo in (0.95, 0.90):
            pt = melhor_ponto(r, alvo)
            pontos.append({"regra": nome, "acuracia_minima": alvo,
                           **({} if pt is None else pt[["limiar", "cobertura", "acuracia", "aceitas"]].to_dict())})
    pontos = pd.DataFrame(pontos)
    pontos.to_csv(saida / "regra_aceitacao.csv", index=False)
    # as 4 regras com maior cobertura a 95% vão para o gráfico
    ordem_regras = (pontos[pontos["acuracia_minima"] == 0.95].sort_values("cobertura", ascending=False)["regra"]
                    .tolist() if "cobertura" in pontos else list(regras))
    regras_graf = {k: regras[k] for k in ordem_regras[:4]}

    # Gráficos
    figs.mkdir(parents=True, exist_ok=True)
    grafico_pr(curvas, avaliacoes, figs / "deteccao_precisao_recall.pdf")
    grafico_recall_classes(recalls, figs / "deteccao_recall_classes.pdf")
    grafico_regras(regras_graf, figs / "deteccao_regra_aceitacao.pdf")

    # Tabelas formatadas (Markdown e LaTeX)
    t1 = pd.DataFrame({
        "Modelo": [NOMES[r.modelo] for r in geral.itertuples()],
        "Termos": [ESTRATEGIAS[r.estrategia] for r in geral.itertuples()],
        "AP50 [IC 95%]": [f"{pct(r.ap50)} {ic(r.ap50_ic)}" for r in geral.itertuples()],
        "AP75": [pct(r.ap75) for r in geral.itertuples()],
        "Limiar": [numero(r.limiar, 2) for r in geral.itertuples()],
        "Precisão": [pct(r.precisao) for r in geral.itertuples()],
        "Recall": [pct(r.recall) for r in geral.itertuples()],
        "F1 [IC 95%]": [f"{pct(r.f1)} {ic(r.f1_ic)}" for r in geral.itertuples()],
        "IoU médio": [numero(r.iou_medio, 2) for r in geral.itertuples()],
        "Top-1": [pct(r.top1) for r in geral.itertuples()],
        "s/imagem": [numero(r.segundos_por_imagem, 2) for r in geral.itertuples()],
    })
    t2 = recalls.map(lambda v: pct(v, 0)).rename(columns=NOMES)
    t2.insert(0, "Caixas", n_classe.reindex(t2.index).astype(int))
    t2.index.name = "Classe"
    t3 = pontos.dropna(subset=["cobertura"]).assign(
        **{"Acurácia mínima": lambda d: d["acuracia_minima"].map(lambda v: pct(v, 0)),
           "Limiar": lambda d: d["limiar"].map(lambda v: numero(v, 2)),
           "Cobertura": lambda d: d["cobertura"].map(pct),
           "Acurácia": lambda d: d["acuracia"].map(pct),
           "Imagens aceitas": lambda d: d["aceitas"].astype(int)},
    ).rename(columns={"regra": "Regra"})[["Regra", "Acurácia mínima", "Limiar", "Cobertura", "Acurácia", "Imagens aceitas"]]

    n_img, n_cx, n_grupo = gold_todos["photo_id"].nunique(), len(gold), int(gold["grupo"].sum())
    resumo = [
        "# Comparação de detectores zero-shot no gabarito\n",
        f"Gabarito: {n_img} imagens, {n_cx} caixas ({n_grupo} de grupo). "
        "Uma previsão é correta com IoU >= 0,5. Limiar escolhido pelo melhor F1 no próprio "
        "gabarito (estimativa otimista); IC 95% por bootstrap sobre imagens.\n",
        "## Desempenho geral\n", t1.to_markdown(index=False), "",
        "Top-1: fração das imagens em que a caixa de maior confiança está correta.\n",
        "## Recall por classe (melhor estratégia de cada modelo)\n", t2.to_markdown(), "",
        "## Regra de aceitação automática\n",
        f"Imagem aceita se os dois modelos concordam em todas as caixas (IoU >= {numero(IOU_ACORDO, 1)}) "
        "com confiança >= limiar; correta se todas as caixas do gabarito foram encontradas e não "
        "há caixa a mais. Cobertura = fração das imagens aceitas sem revisão.\n",
        t3.to_markdown(index=False), "",
    ]
    (saida / "resumo.md").write_text("\n".join(resumo), encoding="utf-8")
    tex = (
        tabela_latex(t1, "Desempenho dos detectores zero-shot no gabarito.", "tab:deteccao_geral", "ll" + "r" * 9)
        + "\n" + tabela_latex(t2.reset_index(), "Recall por classe dos detectores zero-shot.",
                              "tab:deteccao_classes", "l" + "r" * (len(t2.columns)))
        + "\n" + tabela_latex(t3, "Cobertura da regra de aceitação automática.", "tab:deteccao_regra", "llrrrr")
    )
    (saida / "tabelas.tex").write_text(tex, encoding="utf-8")
    print("\n".join(resumo))


if __name__ == "__main__":
    main()
