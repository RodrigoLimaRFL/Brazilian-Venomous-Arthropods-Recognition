import random

from artropodes.dataset import collect
from artropodes.dataset.config import Classe, Config, FonteDomestica


def obs(id_, licenca="cc-by", taxon=10, ancestrais=(1, 2), larva=False, user=7, projetos=()):
    return {
        "id": id_,
        "photos": [
            {"id": id_ * 10, "license_code": licenca, "url": f"https://x/photos/{id_ * 10}/square.jpg", "attribution": "(c) a"},
            {"id": id_ * 10 + 1, "license_code": "cc-by", "url": "https://x/2/square.jpg"},
        ],
        "taxon": {"id": taxon, "ancestor_ids": list(ancestrais), "name": "T", "rank": "species"},
        "annotations": [{"controlled_attribute_id": 1, "controlled_value_id": 6, "vote_score": 0}] if larva else [],
        "user": {"id": user, "login": f"u{user}"},
        "project_ids": list(projetos),
        "observed_on": "2024-01-01",
        "quality_grade": "research",
    }


def cfg(classes, projetos=()):
    return Config(
        filtros_comuns={"place_id": 6878},
        licencas=["cc0", "cc-by", "cc-by-nc"],
        tamanho_foto="large",
        classes=classes,
        domestico=FonteDomestica(projetos=list(projetos)),
        split={"proporcoes": {"train": 0.7, "validation": 0.15, "test_casa": 0.15}},
        dedup={}, download={}, hub={},
    )


def test_foto_principal_usa_so_a_primeira_com_licenca_aberta():
    f = collect.foto_principal(obs(1), ["cc0", "cc-by"], "large")
    assert f["photo_id"] == 10 and f["photo_url"] == "https://x/photos/10/large.jpg"
    assert collect.foto_principal(obs(2, licenca="cc-by-nd"), ["cc0", "cc-by"], "large") is None
    assert collect.foto_principal(obs(3, licenca=None), ["cc0"], "large") is None


def test_exclusao_de_outro():
    classes = [
        Classe("a", "G", "alvo", True, {"taxon_id": 50}),
        Classe("lonomia", "G", "alvo", True, {"taxon_id": 60, "term_id": 1, "term_value_id": 6}),
        Classe("larvas", "G", "distrator", False,
               {"taxon_id": 99, "term_id": 1, "term_value_id": 6, "without_taxon_id": [98, 60]}),
        Classe("outro", "outro", "outro", False, {"taxon_id": 1}),
    ]
    c = cfg(classes)
    assert collect.excluida_de_outro(obs(1, ancestrais=(1, 50)), c)
    assert collect.excluida_de_outro(obs(1, taxon=50, ancestrais=(1,)), c)
    assert collect.excluida_de_outro(obs(1, ancestrais=(1, 99), larva=True), c)
    assert collect.excluida_de_outro(obs(1, ancestrais=(1, 99, 60), larva=True), c)  # larva de Lonomia
    assert not collect.excluida_de_outro(obs(1, ancestrais=(1, 99, 60)), c)  # Lonomia adulta
    assert not collect.excluida_de_outro(obs(1, ancestrais=(1, 99, 98), larva=True), c)  # larva urticante
    assert not collect.excluida_de_outro(obs(1, ancestrais=(1, 99), larva=False), c)
    assert not collect.excluida_de_outro(obs(1, ancestrais=(1, 2)), c)


class FakeClient:
    def __init__(self, todas, domesticas):
        self.todas, self.domesticas = todas, domesticas
        self.aleatorias = list(todas)

    def iter_observations(self, limit=None, **params):
        return iter(self.domesticas if "project_id" in params else self.todas)

    def id_range(self, **params):
        ids = [o["id"] for o in self.todas]
        return (min(ids), max(ids)) if ids else None

    def observations_after(self, id_above, n, **params):
        return [o for o in sorted(self.todas, key=lambda o: o["id"]) if o["id"] > id_above][:n]


def test_limite_mantem_todas_as_domesticas():
    classe = Classe("x", "G", "alvo", True, {"taxon_id": 1}, limite=5)
    todas = [obs(i, user=i) for i in range(1, 21)]
    dom = [obs(3, projetos=[9]), obs(4, projetos=[9])]
    regs = collect.coletar_classe(FakeClient(todas, dom), cfg([classe], projetos=[9]), classe, random.Random(0))
    ids = {r["observation_id"] for r in regs}
    assert len(regs) == 7 and {3, 4} <= ids  # 2 domésticas + limite de 5 não domésticas
    assert sum(r["domestico"] for r in regs) == 2
    assert all(r["photo_url"].endswith("large.jpg") for r in regs)


def test_outro_filtra_excluidos():
    classe = Classe("outro", "outro", "outro", False, {"taxon_id": 1}, limite=4)
    alvo = Classe("a", "G", "alvo", True, {"taxon_id": 50})
    todas = [obs(i, ancestrais=(1, 50) if i % 2 else (1,)) for i in range(1, 13)]
    regs = collect.coletar_classe(FakeClient(todas, []), cfg([alvo, classe]), classe, random.Random(0))
    assert len(regs) == 4
    assert all(r["observation_id"] % 2 == 0 for r in regs)


def test_coletar_usa_checkpoints(tmp_path, monkeypatch):
    classe = Classe("x", "G", "alvo", True, {"taxon_id": 1}, limite=3)
    c = cfg([classe])
    todas = [obs(i, user=i) for i in range(1, 10)]
    monkeypatch.setattr(collect, "enriquecer_taxonomia", lambda client, df: df)
    a = collect.coletar(FakeClient(todas, []), c, checkpoints=tmp_path)
    assert (tmp_path / "x.parquet").exists()
    # segunda chamada não consulta a API
    b = collect.coletar(FakeClient([], []), c, checkpoints=tmp_path)
    assert sorted(a["observation_id"]) == sorted(b["observation_id"])
