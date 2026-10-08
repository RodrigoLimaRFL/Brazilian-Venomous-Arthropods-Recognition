"""Publicação do dataset final no Hugging Face Hub."""

from __future__ import annotations

import logging

import datasets
import pandas as pd
from huggingface_hub import DatasetCard, HfApi

from .config import Config

log = logging.getLogger(__name__)

SPLITS = {"train": "train", "validation": "validation", "test": "test", "test_casa": "test_casa"}

COLUNAS = [
    "image", "classe", "grupo", "papel", "peconhento",
    "taxon_id", "taxon_nome", "taxon_rank", "ordem", "familia", "genero", "especie",
    "estagio_de_vida", "domestico", "fontes_domesticas",
    "observation_id", "observation_url", "photo_id", "photo_url", "licenca", "atribuicao",
    "observador_id", "observador_login", "data_observacao", "largura", "altura", "phash",
]


def montar_dataset(df: pd.DataFrame, cfg: Config) -> datasets.DatasetDict:
    nomes = [c.nome for c in cfg.classes]
    features = datasets.Features({
        "image": datasets.Image(),
        "classe": datasets.ClassLabel(names=nomes),
        "grupo": datasets.Value("string"),
        "papel": datasets.Value("string"),
        "peconhento": datasets.Value("bool"),
        "taxon_id": datasets.Value("int64"),
        "taxon_nome": datasets.Value("string"),
        "taxon_rank": datasets.Value("string"),
        "ordem": datasets.Value("string"),
        "familia": datasets.Value("string"),
        "genero": datasets.Value("string"),
        "especie": datasets.Value("string"),
        "estagio_de_vida": datasets.Value("string"),
        "domestico": datasets.Value("bool"),
        "fontes_domesticas": datasets.Sequence(datasets.Value("string")),
        "observation_id": datasets.Value("int64"),
        "observation_url": datasets.Value("string"),
        "photo_id": datasets.Value("int64"),
        "photo_url": datasets.Value("string"),
        "licenca": datasets.Value("string"),
        "atribuicao": datasets.Value("string"),
        "observador_id": datasets.Value("int64"),
        "observador_login": datasets.Value("string"),
        "data_observacao": datasets.Value("string"),
        "largura": datasets.Value("int32"),
        "altura": datasets.Value("int32"),
        "phash": datasets.Value("string"),
    })
    out = {}
    for split, nome_hf in SPLITS.items():
        parte = df[df["split"] == split].copy()
        parte["image"] = parte["arquivo"]
        parte["fontes_domesticas"] = parte["fontes_domesticas"].apply(list)
        parte = parte[COLUNAS].astype(object).where(parte[COLUNAS].notna(), None)
        out[nome_hf] = datasets.Dataset.from_pandas(parte.reset_index(drop=True), features=features, preserve_index=False)
    return datasets.DatasetDict(out)


def cartao(df: pd.DataFrame, cfg: Config, relatorio_split: str) -> str:
    por_classe = (
        df.groupby(["classe", "grupo", "papel", "split"]).size().unstack(fill_value=0)
        .reindex(columns=list(SPLITS), fill_value=0)
    )
    ordem = {c.nome: i for i, c in enumerate(cfg.classes)}
    por_classe = por_classe.reset_index().sort_values("classe", key=lambda s: s.map(ordem))
    licencas = df["licenca"].value_counts().to_dict()
    proporcoes = "/".join(f"{v:.0%}" for v in cfg.split["proporcoes"].values())
    limites = ", ".join(f"{c.nome}={c.limite}" for c in cfg.classes)
    return f"""---
license: cc-by-nc-4.0
task_categories:
- image-classification
- object-detection
language:
- pt
tags:
- biology
- arthropods
- inaturalist
- venomous
pretty_name: Artrópodes Peçonhentos do Brasil (iNaturalist)
size_categories:
- 10K<n<100K
---

# Artrópodes Peçonhentos do Brasil (iNaturalist)

Conjunto de imagens de artrópodes peçonhentos brasileiros, de espécies distratoras
morfologicamente semelhantes e de uma classe "outro", construído a partir de
observações de ciência cidadã do [iNaturalist](https://www.inaturalist.org/).

Projeto: *Ferramenta de Aprendizado de Máquina para Reconhecimento de Artrópodes
Brasileiros Peçonhentos* (SCC0287 - Mineração de Dados Não Estruturados).

## Construção

- Observações **research grade** no **Brasil** (`place_id=6878`).
- Apenas a **primeira foto** de cada observação, e somente se a licença da foto for
  **CC0, CC-BY ou CC-BY-NC**. A licença e a atribuição de cada imagem estão nas colunas
  `licenca` e `atribuicao`.
- Imagens no tamanho `{cfg.tamanho_foto}` do iNaturalist (lado maior até 1024 px), sem
  redimensionamento/normalização (feitos no treino conforme o modelo).
- Limite de observações **não domésticas** por classe: {limites}. Todas as
  observações domésticas encontradas são incluídas além desse limite.
- Duplicatas removidas por hash perceptual (pHash, distância de Hamming <= {cfg.dedup.get('distancia_max')}),
  confirmadas por correlação >= {cfg.dedup.get('correlacao_min')} entre as imagens reduzidas a 64x64.
- Divisão **por observador**: um mesmo observador nunca aparece em dois splits.
- `train` / `validation` / `test`: fotos não domésticas, divididas por observador em
  {proporcoes}, estratificadas por classe.
- `test_casa`: todas as fotos de **contexto doméstico** (projetos de "casa"/"quintal" do
  iNaturalist e campos de observação do tipo "indoors"). Os observadores dessas fotos
  aparecem só neste split; suas fotos não domésticas são descartadas para evitar
  vazamento. Como há poucas fotos domésticas, este split é menor que os demais.

## Rótulos

Hierárquicos: `grupo` → `genero` → `especie` (com `ordem` e `familia` também). `classe` é
o rótulo da classe do dataset; `papel` indica `alvo` (peçonhento), `distrator` ou `outro`.

## Distribuição

{por_classe.to_markdown(index=False)}

```
{relatorio_split}
```

Licenças das imagens: {licencas}

## Licença e atribuição

Cada imagem mantém a licença original do autor (coluna `licenca`). Como há imagens
CC-BY-NC, o conjunto como um todo só pode ser usado para fins **não comerciais**, e a
atribuição (coluna `atribuicao`) deve ser preservada.
"""


def publicar(df: pd.DataFrame, cfg: Config, relatorio_split: str = "") -> str:
    repo_id = cfg.hub["repo_id"]
    ds = montar_dataset(df, cfg)
    log.info("Enviando %s para %s", {k: len(v) for k, v in ds.items()}, repo_id)
    HfApi().create_repo(repo_id, repo_type="dataset", private=cfg.hub.get("privado", True), exist_ok=True)
    ds.push_to_hub(repo_id, private=cfg.hub.get("privado", True), commit_message="Atualiza o dataset")
    DatasetCard(cartao(df, cfg, relatorio_split)).push_to_hub(repo_id, repo_type="dataset")
    return f"https://huggingface.co/datasets/{repo_id}"
