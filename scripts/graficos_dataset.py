"""Gera os gráficos de estatísticas do dataset usados no draft (latex/images/).

Uso:
    python scripts/graficos_dataset.py [--final data/metadados/final.parquet] [--saida latex/images]

A fonte é a Latin Modern Roman (a mesma do documento, via pacote lmodern), lida dos
arquivos OpenType do MiKTeX/TeX Live. As figuras são geradas na largura do texto do
documento (16 cm), para que o tamanho da fonte no PDF corresponda ao do texto.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

# Paleta categórica (ordem fixa, validada para daltonismo) e tokens de texto/superfície
AZUL, LARANJA, VERDE_AGUA, AMARELO = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
TEXTO, TEXTO_SEC, TEXTO_MUDO = "#0b0b0b", "#52514e", "#8a8984"
GRADE, SUPERFICIE = "#e4e3df", "#ffffff"

LARGURA_TEXTO = 16 / 2.54  # polegadas (A4 com margens de 3 cm e 2 cm)

ROTULOS = {
    "loxosceles": ("Loxosceles", True), "phoneutria": ("Phoneutria", True),
    "latrodectus": ("Latrodectus", True), "tityus": ("Tityus", True),
    "lonomia": (r"$\mathit{Lonomia}$ (larvas)", False), "scolopendra": ("Scolopendra", True),
    "abelhas": ("Abelhas", False), "vespas": ("Vespas", False), "formigas": ("Formigas", False),
    "pholcidae": ("Pholcidae", True), "lycosidae": ("Lycosidae", True), "bothriurus": ("Bothriurus", True),
    "lagartas_nao_urticantes": ("Lagartas não urticantes", False), "diplopoda": ("Diplópodes", False),
    "syrphidae": ("Syrphidae", True), "meliponini": ("Meliponini", True), "outro": ("Outro", False),
}
ORDEM = list(ROTULOS)
PAPEIS = {"alvo": "Alvos (peçonhentos)", "distrator": "Distratores", "outro": "Outro"}
SPLITS = [("train", "Treino", AZUL), ("validation", "Validação", LARANJA),
          ("test", "Teste", VERDE_AGUA), ("test_casa", "Teste doméstico", AMARELO)]


def numero(x: float, casas: int = 0) -> str:
    """Formata no padrão brasileiro: 1.234,5"""
    s = f"{x:,.{casas}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def configurar_fonte() -> str:
    kpse = shutil.which("kpsewhich")
    arquivos = []
    for nome in ("lmroman10-regular.otf", "lmroman10-italic.otf", "lmroman10-bold.otf", "lmroman10-bolditalic.otf"):
        caminho = subprocess.run([kpse, nome], capture_output=True, text=True).stdout.strip() if kpse else ""
        if not caminho:
            raise SystemExit(f"Fonte {nome} não encontrada (instale o pacote lm do TeX).")
        arquivos.append(caminho)
    for a in arquivos:
        font_manager.fontManager.addfont(a)
    familia = font_manager.FontProperties(fname=arquivos[0]).get_name()
    plt.rcParams.update({
        "font.family": familia,
        "font.size": 10,
        "mathtext.fontset": "custom",
        "mathtext.rm": familia,
        "mathtext.it": f"{familia}:italic",
        "mathtext.bf": f"{familia}:bold",
        "axes.unicode_minus": False,
        "text.color": TEXTO,
        "axes.labelcolor": TEXTO_SEC,
        "axes.edgecolor": GRADE,
        "axes.linewidth": 0.8,
        "axes.facecolor": SUPERFICIE,
        "figure.facecolor": SUPERFICIE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": GRADE,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.color": TEXTO_SEC,
        "ytick.color": TEXTO_SEC,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 4,
        "ytick.major.pad": 4,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "pdf.fonttype": 3,  # Type 3: compatível com todos os leitores (OTF/CFF em Type 42 gera PDF inválido)
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })
    return familia


def _rotulos_classes(ax, classes, ypos):
    ax.set_yticks(ypos)
    ax.set_yticklabels([ROTULOS[c][0] for c in classes])
    for tick, c in zip(ax.get_yticklabels(), classes):
        if ROTULOS[c][1] is True:
            tick.set_fontstyle("italic")
        tick.set_color(TEXTO)


def _posicoes_por_papel(df_classes: pd.Series):
    """Posições y (de cima para baixo) com um espaço entre os papéis."""
    ypos, y, anterior = [], 0.0, None
    inicio_grupo = {}
    for c in ORDEM:
        p = df_classes[c]
        if anterior is not None and p != anterior:
            y += 1.1 if p != "outro" else 0.6
        if p not in inicio_grupo:
            inicio_grupo[p] = y
        ypos.append(y)
        y += 1
        anterior = p
    return np.array(ypos), inicio_grupo


def _titulos_grupos(ax, inicio):
    """Título de cada grupo acima da sua primeira classe (exceto "outro", que é uma só)."""
    for p, y0 in inicio.items():
        if p == "outro":
            continue
        ax.text(-0.012, y0 - 0.95, PAPEIS[p], transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=9, fontweight="bold", color=TEXTO)


def grafico_imagens_por_classe(df: pd.DataFrame, saida: Path) -> None:
    cont = df.groupby(["classe", "split"]).size().unstack(fill_value=0).reindex(ORDEM)
    papel = df.groupby("classe")["papel"].first()
    ypos, inicio = _posicoes_por_papel(papel)

    fig, ax = plt.subplots(figsize=(LARGURA_TEXTO, 4.9))
    esquerda = np.zeros(len(ORDEM))
    for split, nome, cor in SPLITS:
        v = cont[split].to_numpy()
        ax.barh(ypos, v, left=esquerda, height=0.62, color=cor, label=nome,
                edgecolor=SUPERFICIE, linewidth=0.8)
        esquerda += v
    for y, total in zip(ypos, esquerda):
        ax.text(total + 70, y, numero(total), va="center", ha="left", fontsize=9, color=TEXTO_SEC)

    _titulos_grupos(ax, inicio)

    _rotulos_classes(ax, ORDEM, ypos)
    ax.invert_yaxis()
    ax.set_ylim(ypos.max() + 0.6, -1.4)
    ax.set_xlim(0, esquerda.max() * 1.1)
    ax.xaxis.set_major_locator(MultipleLocator(1000))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: numero(x)))
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("Número de imagens")
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.2,
              handleheight=0.9, columnspacing=1.6, borderaxespad=0.2)
    fig.savefig(saida / "imagens_por_classe.pdf")
    plt.close(fig)


def grafico_concentracao_observadores(df: pd.DataFrame, saida: Path) -> None:
    por_obs = df.groupby("observador_id").size().sort_values(ascending=False).to_numpy()
    n_obs, n_img = len(por_obs), por_obs.sum()
    x = np.concatenate([[0], np.arange(1, n_obs + 1) / n_obs * 100])
    y = np.concatenate([[0], np.cumsum(por_obs) / n_img * 100])

    fig, ax = plt.subplots(figsize=(LARGURA_TEXTO, 3.3))
    ax.plot([0, 100], [0, 100], color=TEXTO_MUDO, linewidth=0.9, zorder=1)
    ax.plot(x, y, color=AZUL, linewidth=2, solid_capstyle="round", zorder=2)

    # Destaques: 10% mais ativos e início dos observadores com uma única imagem
    k10 = int(round(0.10 * n_obs))
    y10 = np.cumsum(por_obs)[k10 - 1] / n_img * 100
    unicos = int((por_obs == 1).sum())
    xu = (n_obs - unicos) / n_obs * 100
    yu = np.cumsum(por_obs)[n_obs - unicos - 1] / n_img * 100
    for xp, yp in ((10, y10), (xu, yu)):
        ax.scatter([xp], [yp], s=40, color=AZUL, edgecolor=SUPERFICIE, linewidth=1.6, zorder=3)
    ax.annotate(f"10% mais ativos:\n{numero(y10, 1)}% das imagens", (10, y10), xytext=(16, y10 - 13),
                fontsize=9, color=TEXTO, va="top",
                arrowprops=dict(arrowstyle="-", color=TEXTO_MUDO, linewidth=0.8, shrinkA=0, shrinkB=4))
    ax.annotate(f"{numero(unicos)} observadores ({numero(unicos / n_obs * 100, 1)}%)\ncom uma única imagem",
                (xu, yu), xytext=(9, 100.5), fontsize=9, color=TEXTO, va="top",
                arrowprops=dict(arrowstyle="-", color=TEXTO_MUDO, linewidth=0.8, shrinkA=0, shrinkB=4))

    pct = FuncFormatter(lambda v, _: f"{numero(v)}%")
    ax.xaxis.set_major_formatter(pct)
    ax.yaxis.set_major_formatter(pct)
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    ax.grid(axis="both")
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    # Rótulo da diagonal, alinhado à reta (o ângulo depende da proporção do gráfico)
    fig.canvas.draw()
    (x0, y0), (x1, y1) = ax.transData.transform([(0, 0), (100, 100)])
    angulo = np.degrees(np.arctan2(y1 - y0, x1 - x0))
    ax.text(74, 71, "contribuição igual entre observadores", rotation=angulo, rotation_mode="anchor",
            fontsize=9, color=TEXTO_MUDO, ha="center", va="top")
    ax.set_xlabel("Observadores, do que mais contribuiu ao que menos contribuiu (% acumulada)")
    ax.set_ylabel("Imagens (% acumulada)")
    fig.savefig(saida / "concentracao_observadores.pdf")
    plt.close(fig)


def grafico_proporcao_testes(df: pd.DataFrame, saida: Path) -> None:
    teste = df[df["split"] == "test"]["classe"].value_counts(normalize=True).reindex(ORDEM, fill_value=0) * 100
    casa = df[df["split"] == "test_casa"]["classe"].value_counts(normalize=True).reindex(ORDEM, fill_value=0) * 100
    papel = df.groupby("classe")["papel"].first()
    ypos, inicio = _posicoes_por_papel(papel)

    fig, ax = plt.subplots(figsize=(LARGURA_TEXTO, 4.9))
    h = 0.36
    ax.barh(ypos - h / 2 - 0.02, teste.to_numpy(), height=h, color=AZUL, label="Teste (por observador)")
    ax.barh(ypos + h / 2 + 0.02, casa.to_numpy(), height=h, color=LARANJA, label="Teste doméstico")
    # Rótulos seletivos: a classe "outro" (que domina o teste doméstico) e as classes sem imagem doméstica
    i_outro = ORDEM.index("outro")
    for v, dy in ((teste["outro"], -h / 2 - 0.02), (casa["outro"], h / 2 + 0.02)):
        ax.text(v + 0.8, ypos[i_outro] + dy, f"{numero(v, 1)}%", va="center", fontsize=9, color=TEXTO_SEC)
    for c in ORDEM:
        if casa[c] == 0:
            i = ORDEM.index(c)
            ax.text(0.8, ypos[i] + h / 2 + 0.02, "nenhuma imagem doméstica", va="center", fontsize=8.5,
                    color=TEXTO_SEC, fontstyle="italic")

    _titulos_grupos(ax, inicio)

    _rotulos_classes(ax, ORDEM, ypos)
    ax.invert_yaxis()
    ax.set_ylim(ypos.max() + 0.6, -1.4)
    ax.set_xlim(0, 90)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{numero(v)}%"))
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("Proporção das imagens do subconjunto")
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.2,
              handleheight=0.9, columnspacing=1.6, borderaxespad=0.2)
    fig.savefig(saida / "proporcao_testes.pdf")
    plt.close(fig)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--final", default="data/metadados/final.parquet")
    p.add_argument("--saida", default="latex/images")
    args = p.parse_args(argv)
    familia = configurar_fonte()
    df = pd.read_parquet(args.final)
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    grafico_imagens_por_classe(df, saida)
    grafico_concentracao_observadores(df, saida)
    grafico_proporcao_testes(df, saida)
    print(f"Gráficos salvos em {saida} (fonte: {familia})")


if __name__ == "__main__":
    main()
