"""Coleta dos metadados das observações do iNaturalist para cada classe do dataset.

Para cada classe:
  1. busca as observações de contexto doméstico (projetos/campos configurados);
  2. lista todas as observações que atendem aos filtros (país, qualidade, licença);
  3. mantém todas as domésticas e sorteia (semente fixa) até `limite` observações
     não domésticas; o limite vale só para as não domésticas.

A classe "outro" é amostrada por janelas aleatórias de id dentre os artrópodes do
Brasil (sorteia-se um id entre o menor e o maior e pegam-se as observações seguintes),
descartando no cliente as que atendem aos filtros de alguma outra classe.
(`order_by=random` da API não serve: ela devolve a mesma página em cache.)
Usa-se apenas a primeira foto de cada observação, e somente se a licença dela for aberta.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from .config import Classe, Config
from .inat_client import INatClient

log = logging.getLogger(__name__)

# Anotação "Life Stage" do iNaturalist (controlled_attribute_id = 1)
LIFE_STAGE_ATTR = 1
LIFE_STAGES = {
    2: "adulto",
    3: "teneral",
    4: "pupa",
    5: "ninfa",
    6: "larva",
    7: "ovo",
    8: "juvenil",
    16: "subimago",
}

# Observações tomadas a cada id sorteado na amostragem da classe "outro".
OBS_POR_JANELA = 5
# Janelas seguidas sem nenhuma observação nova antes de desistir.
MAX_JANELAS_SEM_NOVIDADE = 50


def parametros_classe(cfg: Config, classe: Classe) -> dict:
    return {**cfg.filtros_comuns, "photo_license": cfg.licencas, **classe.filtros}


def foto_principal(obs: dict, licencas: Iterable[str], tamanho: str) -> dict | None:
    """Primeira foto da observação, se tiver licença aberta; senão None."""
    fotos = obs.get("photos") or []
    if not fotos:
        return None
    foto = fotos[0]
    if (foto.get("license_code") or "").lower() not in {l.lower() for l in licencas}:
        return None
    url = foto["url"]
    for tam in ("square", "thumb", "small", "medium", "large", "original"):
        url = url.replace(f"/{tam}.", f"/{tamanho}.")
    return {
        "photo_id": foto["id"],
        "photo_url": url,
        "licenca": foto["license_code"].lower(),
        "atribuicao": foto.get("attribution", ""),
    }


def estagio_de_vida(obs: dict) -> str | None:
    for a in obs.get("annotations") or []:
        if a.get("controlled_attribute_id") == LIFE_STAGE_ATTR and a.get("vote_score", 0) >= 0:
            return LIFE_STAGES.get(a.get("controlled_value_id"), str(a.get("controlled_value_id")))
    return None


def tem_anotacao(obs: dict, term_id: int, value_id: int) -> bool:
    return any(
        a.get("controlled_attribute_id") == term_id
        and a.get("controlled_value_id") == value_id
        and a.get("vote_score", 0) >= 0
        for a in obs.get("annotations") or []
    )


def linhagem(obs: dict) -> set[int]:
    taxon = obs.get("taxon") or {}
    ids = set(taxon.get("ancestor_ids") or [])
    if "id" in taxon:
        ids.add(taxon["id"])
    return ids


def _ids(valor) -> set[int]:
    if valor is None:
        return set()
    if isinstance(valor, (list, tuple, set)):
        return {int(v) for v in valor}
    return {int(v) for v in str(valor).split(",")}


def atende_filtros(obs: dict, filtros: dict) -> bool:
    """Reproduz no cliente os filtros taxonômicos/anotação de uma classe."""
    lin = linhagem(obs)
    if not lin & _ids(filtros.get("taxon_id")):
        return False
    if lin & _ids(filtros.get("without_taxon_id")):
        return False
    if "term_id" in filtros:
        valor = filtros.get("term_value_id")
        if valor is None:
            return any(a.get("controlled_attribute_id") == int(filtros["term_id"]) for a in obs.get("annotations") or [])
        return tem_anotacao(obs, int(filtros["term_id"]), int(valor))
    return True


def excluida_de_outro(obs: dict, cfg: Config) -> bool:
    """Uma observação só pode ser 'outro' se não pertencer a nenhuma outra classe."""
    return any(atende_filtros(obs, c.filtros) for c in cfg.classes if not c.outro)


def registro(obs: dict, classe: Classe, foto: dict, fontes_domesticas: set[str]) -> dict:
    taxon = obs.get("taxon") or {}
    user = obs.get("user") or {}
    return {
        "observation_id": obs["id"],
        **foto,
        "classe": classe.nome,
        "grupo": classe.grupo,
        "papel": classe.papel,
        "peconhento": classe.peconhento,
        "taxon_id": taxon.get("id"),
        "taxon_nome": taxon.get("name"),
        "taxon_rank": taxon.get("rank"),
        "estagio_de_vida": estagio_de_vida(obs),
        "observador_id": user.get("id"),
        "observador_login": user.get("login"),
        "data_observacao": obs.get("observed_on"),
        "qualidade": obs.get("quality_grade"),
        "observation_url": obs.get("uri") or f"https://www.inaturalist.org/observations/{obs['id']}",
        "domestico": bool(fontes_domesticas),
        "fontes_domesticas": sorted(fontes_domesticas),
    }


def buscar_domesticas(client: INatClient, cfg: Config, params: dict) -> dict[int, tuple[dict, set[str]]]:
    """Observações domésticas que atendem a `params`, com as fontes que as marcaram."""
    out: dict[int, tuple[dict, set[str]]] = {}

    def add(obs_iter, fonte):
        for obs in obs_iter:
            _, fontes = out.setdefault(obs["id"], (obs, set()))
            fontes.add(fonte)

    projetos = cfg.domestico.projetos
    if projetos:
        for obs in client.iter_observations(**params, project_id=projetos):
            proj = set(obs.get("project_ids") or []) & set(projetos)
            fonte = f"projeto:{min(proj)}" if proj else "projeto"
            _, fontes = out.setdefault(obs["id"], (obs, set()))
            fontes.add(fonte)
    for campo in cfg.domestico.campos:
        for valor in campo["valores"]:
            filtro = {f"field:{campo['nome']}": valor}
            add(client.iter_observations(**params, **filtro), f"campo:{campo['nome']}={valor}")
    return out


def coletar_classe(client: INatClient, cfg: Config, classe: Classe, rng: random.Random) -> list[dict]:
    params = parametros_classe(cfg, classe)
    domesticas = buscar_domesticas(client, cfg, params)
    if classe.outro:
        domesticas = {k: v for k, v in domesticas.items() if not excluida_de_outro(v[0], cfg)}

    registros: dict[int, dict] = {}
    for obs, fontes in domesticas.values():
        foto = foto_principal(obs, cfg.licencas, cfg.tamanho_foto)
        if foto:
            registros[obs["id"]] = registro(obs, classe, foto, fontes)
    n_dom = len(registros)

    vagas = classe.limite
    if classe.outro:
        candidatos = _amostrar_outro(client, cfg, classe, params, set(registros), vagas, rng)
    else:
        candidatos = []
        for obs in client.iter_observations(**params):
            if obs["id"] not in registros:
                foto = foto_principal(obs, cfg.licencas, cfg.tamanho_foto)
                if foto:
                    candidatos.append(registro(obs, classe, foto, set()))
        if vagas is not None and len(candidatos) > vagas:
            candidatos = rng.sample(candidatos, vagas)
    for r in candidatos:
        registros[r["observation_id"]] = r
    log.info("%s: %d domésticas + %d gerais", classe.nome, n_dom, len(registros) - n_dom)
    return list(registros.values())


def _amostrar_outro(client, cfg, classe, params, ja_vistos: set[int], vagas: int | None, rng) -> list[dict]:
    if vagas is None:
        raise ValueError("A classe 'outro' precisa de um limite")
    faixa = client.id_range(**params)
    if faixa is None:
        return []
    vistos = set(ja_vistos)
    out: list[dict] = []
    sem_novidade = 0
    while len(out) < vagas and sem_novidade < MAX_JANELAS_SEM_NOVIDADE:
        novos = 0
        inicio = rng.randint(faixa[0] - 1, faixa[1] - 1)
        for obs in client.observations_after(inicio, OBS_POR_JANELA, **params):
            if obs["id"] in vistos:
                continue
            vistos.add(obs["id"])
            novos += 1
            if excluida_de_outro(obs, cfg):
                continue
            foto = foto_principal(obs, cfg.licencas, cfg.tamanho_foto)
            if foto and len(out) < vagas:
                out.append(registro(obs, classe, foto, set()))
        sem_novidade = 0 if novos else sem_novidade + 1
    return out


def enriquecer_taxonomia(client: INatClient, df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona ordem, família, gênero e espécie a partir dos ancestrais de cada táxon."""
    taxa = client.get_taxa(df["taxon_id"].dropna().astype(int).unique())
    niveis = {"order": "ordem", "family": "familia", "genus": "genero", "species": "especie"}
    linhas = {}
    for tid, t in taxa.items():
        info = {v: None for v in niveis.values()}
        for anc in [*(t.get("ancestors") or []), t]:
            if anc.get("rank") in niveis:
                info[niveis[anc["rank"]]] = anc["name"]
        linhas[tid] = info
    tax = pd.DataFrame.from_dict(linhas, orient="index")
    return df.join(tax, on="taxon_id")


def coletar(
    client: INatClient,
    cfg: Config,
    classes: list[str] | None = None,
    checkpoints: str | Path | None = None,
) -> pd.DataFrame:
    """Coleta todas as classes. Com `checkpoints`, cada classe é salva em
    `<checkpoints>/<classe>.parquet` e reaproveitada se já existir (permite retomar)."""
    partes: list[pd.DataFrame] = []
    for classe in cfg.classes:
        if classes and classe.nome not in classes:
            continue
        arq = Path(checkpoints) / f"{classe.nome}.parquet" if checkpoints else None
        if arq is not None and arq.exists():
            log.info("%s: usando checkpoint %s", classe.nome, arq)
            partes.append(pd.read_parquet(arq))
            continue
        # Semente por classe: o sorteio de uma classe não depende das anteriores.
        rng = random.Random(f"{cfg.seed}-{classe.nome}")
        parte = pd.DataFrame(coletar_classe(client, cfg, classe, rng))
        if arq is not None:
            arq.parent.mkdir(parents=True, exist_ok=True)
            parte.to_parquet(arq, index=False)
        partes.append(parte)
    df = pd.concat(partes, ignore_index=True)
    # Uma observação não pode estar em duas classes: descarta as ambíguas.
    dup = df["observation_id"].duplicated(keep=False)
    if dup.any():
        log.warning("Descartando %d observações presentes em mais de uma classe", dup.sum())
        df = df[~dup]
    df = enriquecer_taxonomia(client, df.reset_index(drop=True))
    return df.sort_values(["classe", "observation_id"]).reset_index(drop=True)
