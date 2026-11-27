"""Gera notebooks/demo_colab.ipynb (demonstração do sistema completo no Google Colab).

    python notebooks/construir_demo.py
"""

import json
from pathlib import Path

CELULAS = []


def md(texto):
    CELULAS.append({"cell_type": "markdown", "metadata": {}, "source": texto.strip("\n").splitlines(True)})


def code(texto, **meta):
    CELULAS.append({"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
                    "source": texto.strip("\n").splitlines(True)})


md("""
# Reconhecimento de artrópodes peçonhentos do Brasil: demonstração

Executa o sistema completo ([`RodrigoLimaRFL/artropodes-peconhentos-br-sistema`](https://huggingface.co/RodrigoLimaRFL/artropodes-peconhentos-br-sistema))
sobre fotos do conjunto de teste ([`RodrigoLimaRFL/artropodes-peconhentos-br`](https://huggingface.co/datasets/RodrigoLimaRFL/artropodes-peconhentos-br)):

1. **detecção** do artrópode (YOLO11m) e recorte;
2. **classificação** de grupo, classe e espécie (BioCLIP 2 ajustado);
3. **rejeição** ("não identificado") por *energy score*, com limiar ajustável pela perda máxima de
   *recall* das classes peçonhentas na validação (padrão: 1 ponto percentual);
4. **risco e primeiros socorros**, de uma tabela construída a partir de documentos do Ministério da Saúde.

Por padrão roda **uma foto**. Para rodar um conjunto inteiro, troque `MODO` na célula de parâmetros.

> **Aviso:** este sistema não substitui avaliação médica. Em caso de acidente, procure atendimento médico.

Use um ambiente com GPU: *Ambiente de execução → Alterar o tipo de ambiente de execução → T4 GPU*.
""")

md("## 1. Instalação")
code("""
!pip install -q open_clip_torch ultralytics safetensors datasets
""")

md("""
## 2. Acesso ao Hugging Face

O modelo e o conjunto de dados são **privados**: é preciso um token com acesso a eles. Duas opções:

- guardar o token nos *Secrets* do Colab (ícone de chave, à esquerda) com o nome `HF_TOKEN` e
  liberar o acesso do notebook; ou
- digitar o token na caixa que aparece ao rodar a célula abaixo.
""")
code("""
from huggingface_hub import login, notebook_login

try:
    from google.colab import userdata
    login(token=userdata.get("HF_TOKEN"))
except Exception:
    notebook_login()
""")

md("""
## 3. Parâmetros

- `MODO`: `"uma_foto"` (padrão), `"test"` (teste por observador, 4.067 fotos, cerca de 1,7 GB) ou
  `"test_casa"` (teste doméstico, 3.262 fotos, cerca de 1,3 GB).
- `SPLIT_FOTO` e `INDICE_FOTO`: qual foto usar no modo `"uma_foto"`. Também dá para escolher pela
  classe (`CLASSE_FOTO`, por exemplo `"tityus"`), que tem prioridade sobre o índice.
- `PERDA_MAXIMA`: queda máxima aceita no *recall* médio das peçonhentas na validação ao rejeitar
  (0.01 = 1 ponto percentual). Valores maiores rejeitam mais imagens como "não identificado".
- `LIMITE`: nos modos de conjunto, processa só as primeiras `LIMITE` fotos (`None` = todas).
""")
code("""
MODO = "uma_foto"      #@param ["uma_foto", "test", "test_casa"]
SPLIT_FOTO = "test_casa"  #@param ["test", "test_casa"]
INDICE_FOTO = 0        #@param {type:"integer"}
CLASSE_FOTO = ""       #@param {type:"string"}
PERDA_MAXIMA = 0.01    #@param {type:"number"}
LIMITE = None          # por exemplo 200, para um teste rápido
""", cellView="form")

md("## 4. Carregar o sistema")
code("""
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO_MODELO = "RodrigoLimaRFL/artropodes-peconhentos-br-sistema"
REPO_DADOS = "RodrigoLimaRFL/artropodes-peconhentos-br"

sys.path.insert(0, str(Path(hf_hub_download(REPO_MODELO, "sistema.py")).parent))
from sistema import Sistema, texto, NAO_IDENTIFICADO

sistema = Sistema.from_pretrained(REPO_MODELO)
print("dispositivo:", sistema.disp)
print(f"limiar de energia para perda máxima de {PERDA_MAXIMA:.0%}: {sistema.limiar(PERDA_MAXIMA):.3f}")
""")

md("## 5. Funções de apoio")
code("""
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from datasets import load_dataset

def nome_classe(ds, valor):
    return ds.features["classe"].int2str(valor) if isinstance(valor, int) else valor

def acertou(verdadeira, resposta):
    return resposta == verdadeira or (verdadeira == "outro" and resposta == NAO_IDENTIFICADO)

def mostrar(img, r, titulo="", ax=None):
    ax = ax or plt.subplots(figsize=(7, 7))[1]
    ax.imshow(img)
    if r["caixa"] is not None:
        x1, y1, x2, y2 = r["caixa"]
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=2.5,
                                       ec={True: "#d62728", False: "#1f77b4", None: "#7f7f7f"}[r["risco"]["peconhento"]]))
    ax.set_title(titulo, fontsize=10)
    ax.axis("off")
    return ax
""")

md("## 6. Uma foto")
code("""
if MODO == "uma_foto":
    ds = load_dataset(REPO_DADOS, split=SPLIT_FOTO, streaming=True)
    if CLASSE_FOTO:
        alvo = ds.features["classe"].str2int(CLASSE_FOTO)
        ex = next(iter(ds.filter(lambda e: e["classe"] == alvo)))
    else:
        ex = next(iter(ds.skip(INDICE_FOTO)))
    verdadeira = nome_classe(ds, ex["classe"])
    r = sistema(ex["image"], perda_maxima=PERDA_MAXIMA)

    ok = "acerto" if acertou(verdadeira, r["classe"]) else "erro"
    mostrar(ex["image"], r, f"Verdadeira: {verdadeira} ({ex['taxon_nome']})  |  Sistema: {r['classe']}  [{ok}]")
    plt.show()
    print(texto(r))
    print("\\nDetalhes:", {k: r.get(k) for k in ("classe_prevista", "confianca", "energia", "limiar_rejeicao",
                                               "motivo", "grupo", "confianca_deteccao")})
    print("Espécies mais prováveis:", [(e["especie"], round(e["pontuacao"], 3)) for e in r["especies"]]
          if r.get("especies") else None)
    print(f"\\nFoto: {ex['atribuicao']} ({ex['licenca']}), {ex['observation_url']}")
""")

md("""
## 7. Conjunto inteiro

Roda apenas se `MODO` for `"test"` ou `"test_casa"`. Para a classe verdadeira "outro", a resposta
certa é "não identificado". Ao final, as respostas ficam em `respostas_<split>.csv`.
""")
code("""
if MODO in ("test", "test_casa"):
    from tqdm.auto import tqdm

    ds = load_dataset(REPO_DADOS, split=MODO)
    if LIMITE:
        ds = ds.select(range(min(LIMITE, len(ds))))
    linhas, LOTE = [], 32
    for i in tqdm(range(0, len(ds), LOTE)):
        b = ds[i:i + LOTE]
        for j, r in enumerate(sistema(b["image"], perda_maxima=PERDA_MAXIMA, lote=LOTE)):
            linhas.append({"photo_id": b["photo_id"][j], "classe": nome_classe(ds, b["classe"][j]),
                           "peconhento": b["peconhento"][j], "resposta": r["classe"],
                           "classe_prevista": r["classe_prevista"], "motivo": r["motivo"],
                           "confianca": r.get("confianca"), "energia": r.get("energia"),
                           "especie": b["especie"][j],
                           "especie_prevista": r["especies"][0]["especie"] if r.get("especies") else None})
    res = pd.DataFrame(linhas)
    res["acerto"] = [acertou(v, p) for v, p in zip(res["classe"], res["resposta"])]
    res.to_csv(f"respostas_{MODO}.csv", index=False)
    print(len(res), "fotos processadas")
""")

code("""
if MODO in ("test", "test_casa"):
    pec = res["peconhento"].astype(bool)
    peconhentas = set(sistema.cfg["peconhentas"])
    resp_pec = res["resposta"].isin(peconhentas)
    resumo = {
        "acurácia": res["acerto"].mean(),
        "recall agregado das peçonhentas": res.loc[pec, "acerto"].mean(),
        "peçonhentos dados como inofensivos": int((pec & ~resp_pec & (res["resposta"] != NAO_IDENTIFICADO)).sum()),
        "peçonhentos não identificados": int((pec & (res["resposta"] == NAO_IDENTIFICADO)).sum()),
        "inofensivos dados como peçonhentos": int((~pec & resp_pec).sum()),
        "fração de 'não identificado'": (res["resposta"] == NAO_IDENTIFICADO).mean(),
    }
    display(pd.Series(resumo, name=MODO).to_frame())

    por_classe = res.groupby("classe").agg(fotos=("acerto", "size"), recall=("acerto", "mean"),
                                           peconhenta=("peconhento", "first"))
    display(por_classe.sort_values(["peconhenta", "classe"], ascending=[False, True]).round(3))

    alvo = res[(res["classe"] != "outro") & res["especie"].notna() & res["especie_prevista"].notna()]
    print(f"Espécie top-1 nas fotos das classes-alvo com recorte: {(alvo['especie'] == alvo['especie_prevista']).mean():.1%}")
""")

code("""
if MODO in ("test", "test_casa"):
    ordem = sorted(res["classe"].unique())
    colunas = [c for c in ordem if c != "outro"] + [NAO_IDENTIFICADO]
    cm = pd.crosstab(res["classe"], res["resposta"]).reindex(index=ordem, columns=colunas, fill_value=0)
    prop = cm.div(cm.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(11, 9))
    ax.imshow(prop.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(colunas)), colunas, rotation=60, ha="right")
    ax.set_yticks(range(len(ordem)), ordem)
    for (i, j), v in np.ndenumerate(cm.values):
        if v:
            ax.text(j, i, v, ha="center", va="center", fontsize=7,
                    color="white" if prop.values[i, j] > 0.5 else "black")
    ax.set_xlabel("Resposta do sistema"); ax.set_ylabel("Classe verdadeira")
    ax.set_title(f"Matriz de confusão: {MODO} (cor = proporção da linha; número = fotos)")
    plt.tight_layout(); plt.show()
""")

code("""
if MODO in ("test", "test_casa"):
    # exemplos sorteados: acertos em peçonhentos (linha de cima) e erros envolvendo peçonhentos (de baixo)
    # caixa vermelha = resposta peçonhenta, azul = inofensiva, cinza = não identificado
    erros = res[~res["acerto"] & (res["peconhento"].astype(bool) | res["resposta"].isin(peconhentas))]
    certos = res[res["acerto"] & pec]
    amostra = pd.concat([certos.sample(min(4, len(certos)), random_state=0),
                         erros.sample(min(4, len(erros)), random_state=0)])
    idx = {p: i for i, p in enumerate(ds["photo_id"])}
    fig, axs = plt.subplots(2, 4, figsize=(16, 8))
    for ax, (_, l) in zip(axs.ravel(), amostra.iterrows()):
        img = ds[idx[l["photo_id"]]]["image"]
        r = sistema(img, perda_maxima=PERDA_MAXIMA)
        mostrar(img, r, f"verdadeira: {l['classe']}\\nsistema: {l['resposta']}", ax)
    for ax in axs.ravel()[len(amostra):]:
        ax.axis("off")
    plt.tight_layout(); plt.show()
""")

nb = {"cells": CELULAS, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                     "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                     "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
destino = Path(__file__).with_name("demo_colab.ipynb")
destino.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(destino)
