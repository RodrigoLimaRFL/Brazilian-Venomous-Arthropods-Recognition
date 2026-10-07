"""Leitura e validação do arquivo de configuração do dataset (configs/dataset.yaml)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

PAPEIS = ("alvo", "distrator", "outro")


@dataclass
class Classe:
    nome: str
    grupo: str
    papel: str  # alvo | distrator | outro
    peconhento: bool
    filtros: dict  # parâmetros extras da API (taxon_id, without_taxon_id, term_id...)
    limite: int | None = None

    @property
    def outro(self) -> bool:
        return self.papel == "outro"


@dataclass
class FonteDomestica:
    projetos: list[int] = field(default_factory=list)
    # cada campo é {"nome": "<nome do campo de observação>", "valores": [...]}
    campos: list[dict] = field(default_factory=list)


@dataclass
class Config:
    filtros_comuns: dict
    licencas: list[str]
    tamanho_foto: str
    classes: list[Classe]
    domestico: FonteDomestica
    split: dict
    dedup: dict
    download: dict
    hub: dict
    dados: dict = field(default_factory=lambda: {"metadados": "data/metadados", "imagens": "data/imagens"})
    seed: int = 42

    def classe(self, nome: str) -> Classe:
        return next(c for c in self.classes if c.nome == nome)


def carregar(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    classes = [
        Classe(
            nome=c["nome"],
            grupo=c["grupo"],
            papel=c["papel"],
            peconhento=bool(c["peconhento"]),
            filtros=dict(c.get("filtros", {})),
            limite=c.get("limite", raw.get("limite_por_classe")),
        )
        for c in raw["classes"]
    ]
    cfg = Config(
        filtros_comuns=dict(raw["filtros_comuns"]),
        licencas=list(raw["licencas"]),
        tamanho_foto=raw["tamanho_foto"],
        classes=classes,
        domestico=FonteDomestica(**raw.get("domestico", {})),
        split=dict(raw["split"]),
        dedup=dict(raw["dedup"]),
        download=dict(raw["download"]),
        hub=dict(raw["hub"]),
        dados=dict(raw.get("dados", {"metadados": "data/metadados", "imagens": "data/imagens"})),
        seed=int(raw.get("seed", 42)),
    )
    _validar(cfg)
    return cfg


def _validar(cfg: Config) -> None:
    nomes = [c.nome for c in cfg.classes]
    if len(nomes) != len(set(nomes)):
        raise ValueError("Nomes de classe repetidos")
    for c in cfg.classes:
        if c.papel not in PAPEIS:
            raise ValueError(f"Papel inválido em {c.nome}: {c.papel}")
        if "taxon_id" not in c.filtros:
            raise ValueError(f"Classe {c.nome} sem taxon_id")
    if sum(c.outro for c in cfg.classes) > 1:
        raise ValueError("Apenas uma classe 'outro' é suportada")
    props = cfg.split["proporcoes"]
    if abs(sum(props.values()) - 1.0) > 1e-6:
        raise ValueError("As proporções do split devem somar 1")
    if set(props) != {"train", "validation", "test"}:
        raise ValueError("As proporções do split devem ter as chaves train, validation e test")
