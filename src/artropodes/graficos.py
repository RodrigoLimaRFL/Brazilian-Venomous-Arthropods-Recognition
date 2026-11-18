"""Estilo comum dos gráficos do projeto (figuras do draft em LaTeX).

Fonte Latin Modern Roman (a mesma do documento, via pacote lmodern), lida dos arquivos
OpenType do MiKTeX/TeX Live; paleta categórica validada para daltonismo; números no
padrão brasileiro. As figuras são geradas na largura do texto do documento (16 cm).
"""

from __future__ import annotations

import shutil
import subprocess

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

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


def rotulos_classes(ax, classes, ypos):
    ax.set_yticks(ypos)
    ax.set_yticklabels([ROTULOS[c][0] for c in classes])
    for tick, c in zip(ax.get_yticklabels(), classes):
        if ROTULOS[c][1] is True:
            tick.set_fontstyle("italic")
        tick.set_color(TEXTO)
