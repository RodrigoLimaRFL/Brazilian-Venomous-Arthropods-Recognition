"""Monta e publica o sistema completo como um único repositório no Hugging Face.

Conteúdo: sistema.py (código de inferência autocontido), pesos do detector YOLO11m, pesos
ajustados do BioCLIP 2 (últimos blocos, cabeças e embeddings de texto das espécies; o modelo
base é baixado de imageomics/bioclip-2), curva de rejeição da validação, tabela de risco e
config.json com vocabulários e parâmetros.

    python -m artropodes.publicar_sistema montar      # data/sistema_hf/
    python -m artropodes.publicar_sistema publicar    # envia ao Hugging Face (privado)
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from artropodes.sistema import REPO

DESTINO = Path("data/sistema_hf")
DETECTOR = Path("data/yolo/final/yolo11m/weights/best.pt")
CLASSIFICADOR = Path("data/classificador/ultimo.pt")
DATASET = "RodrigoLimaRFL/artropodes-peconhentos-br"


def config() -> dict:
    from artropodes.classificacao import treino as t
    from artropodes.classificacao.zero_shot import MODELO, PASTA, especies_alvo

    rec = pd.read_parquet(PASTA / "recortes.parquet")
    r = t.rotulos(rec)
    esp = especies_alvo(rec)
    assert list(esp["especie"]) == r["especies"]
    rej = json.loads((t.DESTINO / "rejeicao.json").read_text())
    comb = json.loads((t.DESTINO / "combinacao.json").read_text())
    return {
        "detector": {"pesos": "detector_yolo11m.pt", "limiar": 0.37, "conf_nms": 0.05, "iou": 0.6, "max_det": 30,
                     "imgsz": 640, "margem": 0.10},
        "classificador": {"base": MODELO,
                          "pesos": "classificador.safetensors", "n_blocos": t.N_BLOCOS, "epoca": comb["epoca"],
                          "alfa_especie": comb["alfa"]},
        "rejeicao": {"curva": "rejeicao_curva_validacao.csv", "perda_maxima": rej["perda_maxima"],
                     "temperatura": rej["temperatura"]},
        "risco": "risco.yaml",
        "grupos": r["grupos"], "classes": r["classes"],
        "peconhentas": [r["classes"][i] for i in r["peconhentas"]],
        "especies": esp[["especie", "classe", "ordem", "familia"]].to_dict("records"),
    }


def cartao(cfg: dict) -> str:
    g = pd.read_csv("resultados/avaliacao_final/metricas_gerais.csv")
    l = g[(g["split"] == "test_casa") & (g["versao"] == "sistema")].iloc[0]
    pct = lambda x: f"{100 * x:.1f}".replace(".", ",")  # noqa: E731
    return f"""---
license: agpl-3.0
library_name: pytorch
pipeline_tag: image-classification
datasets:
- {DATASET}
base_model:
- imageomics/bioclip-2
tags:
- biology
- arthropods
- venomous-animals
- yolo11
- bioclip
language:
- pt
---

# Reconhecimento de artrópodes peçonhentos do Brasil (sistema completo)

Uma chamada faz todas as etapas, de uma foto à resposta:

1. **Detecção** (YOLO11m): maior caixa com confiança ≥ {cfg['detector']['limiar']}.
2. **Recorte** com {int(cfg['detector']['margem'] * 100)}% de margem.
3. **Classificação** (BioCLIP 2 com os {cfg['classificador']['n_blocos']} últimos blocos ajustados): grupo,
   classe ({len(cfg['classes'])}) e espécie ({len(cfg['especies'])} espécies das classes-alvo; combina o modelo
   ajustado e o original com alfa = {cfg['classificador']['alfa_especie']}).
4. **Rejeição**: responde "não identificado" se não houver detecção, se a classe for "outro" ou se o
   *energy score* passar do limiar. O limiar é ajustável pela `perda_maxima`: a queda máxima aceita no
   recall médio das classes peçonhentas na validação (padrão **{cfg['rejeicao']['perda_maxima']}**, isto é,
   1 ponto percentual). Também é possível passar o `limiar` de energia diretamente.
5. **Risco**: a tabela de consulta construída a partir do *Guia de Animais Peçonhentos do Brasil*
   (Ministério da Saúde, 2024) e do *Manual de diagnóstico e tratamento de acidentes por animais
   peçonhentos* (FUNASA, 2001) é aplicada ao final, com o aviso de que o sistema não substitui
   avaliação médica.

## Uso

```python
from huggingface_hub import hf_hub_download
import sys
sys.path.insert(0, str(__import__("pathlib").Path(hf_hub_download("{REPO}", "sistema.py")).parent))
from sistema import Sistema, texto

s = Sistema.from_pretrained("{REPO}")
r = s("foto.jpg")                       # perda_maxima = 0.01 (padrão)
r = s("foto.jpg", perda_maxima=0.02)    # rejeita mais
print(texto(r))
```

Ou pela linha de comando: `python sistema.py foto.jpg --perda-maxima 0.01`.

Dependências: `torch torchvision open_clip_torch ultralytics huggingface_hub safetensors pyyaml numpy pillow`.
O BioCLIP 2 base é baixado de [imageomics/bioclip-2](https://huggingface.co/imageomics/bioclip-2) (MIT);
este repositório contém só os pesos ajustados.

Cada resposta traz: `classe` (ou `nao_identificado`), `motivo` da rejeição, `classe_prevista`,
`confianca` (softmax), `energia`, `grupo`, as espécies mais prováveis, a caixa detectada e `risco`
(importância em saúde, risco, primeiros socorros, tratamento, fontes e aviso).

## Resultados no teste doméstico ({int(l['imagens'])} imagens, não usado em nenhum ajuste)

| Métrica | Valor |
|---|---:|
| Acurácia (com "outro" → "não identificado") | {pct(l['acuracia'])}% |
| Recall agregado das peçonhentas | {pct(l['recall_peconhentas_agregado'])}% (IC95% {pct(l['ic95_inf'])}–{pct(l['ic95_sup'])}%) |
| Peçonhentos dados como inofensivos | {int(l['peconhento_como_inofensivo'])} de {int(l['peconhentos'])} |

## Licença e limitações

Pesos sob AGPL-3.0 (licença dos pesos da Ultralytics). Os dados de treino
([{DATASET}](https://huggingface.co/datasets/{DATASET})) contêm imagens CC-BY-NC-4.0: uso apenas não
comercial. **O sistema não substitui avaliação médica.** Em caso de acidente, procure atendimento médico.
"""


def montar(destino: Path = DESTINO) -> None:
    import torch
    from safetensors.torch import save_file

    destino.mkdir(parents=True, exist_ok=True)
    cfg = config()
    (destino / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.copy(DETECTOR, destino / cfg["detector"]["pesos"])
    est = torch.load(CLASSIFICADOR, map_location="cpu")["estado"]
    save_file({k: v.contiguous() for k, v in est.items()}, str(destino / cfg["classificador"]["pesos"]))
    shutil.copy("resultados/classificador/rejeicao_curva_validacao.csv", destino / cfg["rejeicao"]["curva"])
    shutil.copy("configs/risco.yaml", destino / cfg["risco"])
    shutil.copy("src/artropodes/sistema.py", destino / "sistema.py")
    (destino / "README.md").write_text(cartao(cfg), encoding="utf-8")


def publicar(destino: Path = DESTINO) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(REPO, private=True, exist_ok=True)
    api.upload_folder(folder_path=str(destino), repo_id=REPO, commit_message="Sistema completo")
    print(f"https://huggingface.co/{REPO}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("etapa", choices=["montar", "publicar"])
    args = p.parse_args(argv)
    montar() if args.etapa == "montar" else publicar()


if __name__ == "__main__":
    main()
