"""Envia os detectores finais (YOLO11m principal, YOLO11s alternativo) ao Hugging Face.

Repositório privado, licença AGPL-3.0 (a dos pesos da Ultralytics), com aviso de que os
dados de treino são CC-BY-NC-4.0. Precisa de login (`hf auth login`).

    python -m artropodes.deteccao.publicar
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from artropodes.deteccao.detector import PASTA, RESULTADOS

REPO = "RodrigoLimaRFL/artropodes-peconhentos-br-detector"
DATASET = "RodrigoLimaRFL/artropodes-peconhentos-br"
MODELOS = {"yolo11m": "principal", "yolo11s": "alternativa leve"}


def _pct(x: float) -> str:
    return f"{100 * x:.1f}".replace(".", ",")


def cartao(comp: pd.DataFrame) -> str:
    linhas = "\n".join(
        f"| {r.modelo} | {r.referencia} | {_pct(r.ap50)} | {_pct(r.ap75)} | {_pct(r.ap50_95)} | "
        f"{_pct(r.precisao)} | {_pct(r.recall)} | {r.limiar:.2f} |".replace(".", ",")
        for r in comp.itertuples())
    return f"""---
license: agpl-3.0
library_name: ultralytics
pipeline_tag: object-detection
datasets:
- {DATASET}
tags:
- yolo11
- object-detection
- arthropods
- venomous-animals
---

# Detector de artrópodes (classe única)

Detector YOLO11 de uma única classe, `artropode`, usado como primeira etapa do sistema de
reconhecimento de artrópodes peçonhentos do Brasil: localiza o animal e gera o recorte que
vai para o classificador.

| Arquivo | Modelo | Uso |
|---|---|---|
| `yolo11m.pt` | YOLO11m | principal |
| `yolo11s.pt` | YOLO11s | alternativa leve |

## Treino

- Dados: splits train (17.819 imagens) e validation (4.061) de `{DATASET}`, com as caixas
  consolidadas da pré-anotação (Grounding DINO aceito com confiança >= 0,65, revisão manual,
  pseudo-rótulos do YOLO da rodada 1 e sugestões do Grounding DINO >= 0,36 nas imagens não
  revisadas). Erro estimado dos rótulos: cerca de 5 a 7% das imagens.
- Aglomerados densos (formigueiro, enxame) têm uma única caixa.
- 40 épocas, imagem 640, semente 0, pesos iniciais do COCO. YOLO11s com lote 16; YOLO11m
  retomado na época 15 com lote 8 (lote nominal de 64 mantido por acumulação de gradientes).
- As 200 imagens do gabarito (caixas desenhadas do zero) ficaram fora do treino e da validação.

## Resultados

AP com IoU 0,5 (AP50), 0,75 (AP75) e média de 0,5 a 0,95 (AP50-95), em %; precisão e recall
no limiar de melhor F1. O gabarito tem 200 imagens e 204 caixas; a validação usa os rótulos
consolidados (com o erro acima).

| Modelo | Referência | AP50 | AP75 | AP50-95 | Precisão | Recall | Limiar |
|---|---|---:|---:|---:|---:|---:|---:|
{linhas}

## Uso

```python
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

modelo = YOLO(hf_hub_download("{REPO}", "yolo11m.pt"))
caixas = modelo.predict("foto.jpg", conf=0.37)[0].boxes
```

## Anotações e artefatos intermediários (backup)

Cópia do que, no projeto, fica em `data/` (fora do git), para reproduzir o trabalho sem
refazer a anotação nem o processamento em GPU:

- `anotacoes/anotacao/`: caixas da pré-anotação e finais (`preanotacao/caixas_finais.parquet`,
  `imagens_finais.parquet`), gabarito de 200 imagens (`gabarito/`) e exports das revisões;
- `anotacoes/label-studio/`: exports JSON de todos os projetos do Label Studio e as tarefas
  importadas (o nome do anotador foi substituído por "anotador"; o banco local não é publicado);
- `intermediarios/classificador/`: checkpoint completo da época 10 (`ultimo.pt`), saídas e
  logits usados na avaliação, `combinacao.json`, `rejeicao.json` e vocabulário;
- `intermediarios/recortes/`: tabela dos recortes e embeddings do BioCLIP 2 original;
- `intermediarios/metadados/`: metadados da coleta, deduplicação e divisão;
- `intermediarios/yolo/`: rodada preliminar (r1, com pesos) e rodada final (previsões,
  conjuntos, logs e gráficos de treino; os pesos finais estão na raiz).

## Licença

Os pesos derivam do YOLO11 da Ultralytics e são distribuídos sob AGPL-3.0. Os dados de
treino vêm do iNaturalist e são majoritariamente CC-BY-NC-4.0: **use apenas para fins não
comerciais** e preserve a atribuição das imagens, armazenada nos metadados do dataset.
"""


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", default=REPO)
    p.add_argument("--so-cartao", action="store_true", help="só grava o cartão em resultados/detector/README_hf.md")
    args = p.parse_args(argv)
    comp = pd.read_csv(RESULTADOS / "comparacao.csv")
    texto = cartao(comp)
    (RESULTADOS / "README_hf.md").write_text(texto, encoding="utf-8")
    if args.so_cartao:
        return

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.repo, repo_type="model", private=True, exist_ok=True)
    for nome in MODELOS:
        api.upload_file(path_or_fileobj=str(PASTA / nome / "weights" / "best.pt"), path_in_repo=f"{nome}.pt",
                        repo_id=args.repo, commit_message=f"Pesos do {nome}")
        api.upload_file(path_or_fileobj=str(PASTA / nome / "results.csv"), path_in_repo=f"treino/{nome}_results.csv",
                        repo_id=args.repo, commit_message=f"Curvas de treino do {nome}")
    for f in ("comparacao.csv", "recall_por_classe_validacao.csv"):
        api.upload_file(path_or_fileobj=str(RESULTADOS / f), path_in_repo=f"resultados/{f}", repo_id=args.repo)
    api.upload_file(path_or_fileobj=texto.encode("utf-8"), path_in_repo="README.md", repo_id=args.repo,
                    commit_message="Cartão do modelo")
    print(f"https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
