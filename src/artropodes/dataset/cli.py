"""Linha de comando da montagem do dataset.

Etapas (cada uma lê a saída da anterior em data/metadados):
  contar      -> mostra quantas observações (totais e domésticas) há por classe
  coletar     -> observacoes.parquet (checkpoint por classe em classes/; apague para recoletar)
  baixar      -> baixadas.parquet (+ imagens em data/imagens)
  deduplicar  -> dedup.parquet
  dividir     -> final.parquet + relatorio_split.txt
  publicar    -> envia ao Hugging Face Hub
  tudo        -> coletar, baixar, deduplicar e dividir (publicar é sempre explícito)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from . import collect, dedup, download, publish, split
from .config import Config, carregar
from .inat_client import INatClient

log = logging.getLogger("artropodes")


def _meta(cfg: Config, nome: str) -> Path:
    pasta = Path(cfg.dados["metadados"])
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta / nome


def cmd_contar(cfg: Config, args) -> None:
    client = INatClient()
    linhas = []
    for c in cfg.classes:
        params = collect.parametros_classe(cfg, c)
        total = client.count_observations(**params)
        dom = collect.buscar_domesticas(client, cfg, params)
        if c.outro:
            dom = {k: v for k, v in dom.items() if not collect.excluida_de_outro(v[0], cfg)}
        n_dom = sum(1 for o, _ in dom.values() if collect.foto_principal(o, cfg.licencas, cfg.tamanho_foto))
        linhas.append({"classe": c.nome, "papel": c.papel, "total_api": total, "limite": c.limite, "domesticas": n_dom})
        print(linhas[-1], flush=True)
    df = pd.DataFrame(linhas)
    print(df.to_string(index=False))
    df.to_csv(_meta(cfg, "contagens.csv"), index=False)


def cmd_coletar(cfg: Config, args) -> None:
    df = collect.coletar(INatClient(), cfg, args.classes, checkpoints=_meta(cfg, "classes"))
    df.to_parquet(_meta(cfg, "observacoes.parquet"), index=False)
    print(df.groupby(["classe", "domestico"]).size().unstack(fill_value=0).to_string())


def cmd_baixar(cfg: Config, args) -> None:
    df = pd.read_parquet(_meta(cfg, "observacoes.parquet"))
    out = download.baixar_imagens(df, cfg.dados["imagens"], **cfg.download)
    out.to_parquet(_meta(cfg, "baixadas.parquet"), index=False)


def cmd_deduplicar(cfg: Config, args) -> None:
    df = pd.read_parquet(_meta(cfg, "baixadas.parquet"))
    out = dedup.deduplicar(df, cfg.dedup["distancia_max"])
    out.to_parquet(_meta(cfg, "dedup.parquet"), index=False)


def cmd_dividir(cfg: Config, args) -> None:
    df = pd.read_parquet(_meta(cfg, "dedup.parquet"))
    out, rel = split.dividir(df, cfg.split["proporcoes"], cfg.seed)
    out.to_parquet(_meta(cfg, "final.parquet"), index=False)
    _meta(cfg, "relatorio_split.txt").write_text(str(rel), encoding="utf-8")
    print(rel)


def cmd_publicar(cfg: Config, args) -> None:
    df = pd.read_parquet(_meta(cfg, "final.parquet"))
    rel_path = _meta(cfg, "relatorio_split.txt")
    rel = rel_path.read_text(encoding="utf-8") if rel_path.exists() else ""
    print(publish.publicar(df, cfg, rel))


def cmd_tudo(cfg: Config, args) -> None:
    for etapa in (cmd_coletar, cmd_baixar, cmd_deduplicar, cmd_dividir):
        etapa(cfg, args)


COMANDOS = {
    "contar": cmd_contar,
    "coletar": cmd_coletar,
    "baixar": cmd_baixar,
    "deduplicar": cmd_deduplicar,
    "dividir": cmd_dividir,
    "publicar": cmd_publicar,
    "tudo": cmd_tudo,
}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("comando", choices=COMANDOS)
    p.add_argument("--config", default="configs/dataset.yaml")
    p.add_argument("--classes", nargs="*", help="restringe a coleta a estas classes")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    COMANDOS[args.comando](carregar(args.config), args)


if __name__ == "__main__":
    main()
