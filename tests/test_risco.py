import yaml

from artropodes import risco


def _config_classes():
    cfg = yaml.safe_load(open("configs/dataset.yaml", encoding="utf-8"))
    return {c["nome"]: c["peconhento"] for c in cfg["classes"] if c["nome"] != "outro"}


def test_tabela_cobre_todas_as_classes_com_mesma_peconha():
    t = risco.carregar()
    assert {k: v["peconhento"] for k, v in t["classes"].items()} == _config_classes()


def test_peconhentas_tem_risco_e_fonte():
    for nome, c in risco.carregar()["classes"].items():
        assert set(risco.CAMPOS) <= set(c), nome
        if c["peconhento"]:
            assert c["risco"] and c["fontes"], nome
        if c["risco"] or c["importancia_saude"] or c["tratamento"]:
            assert c["fontes"], nome  # todo texto aponta a página de origem


def test_resposta_sempre_tem_aviso():
    for classe in list(risco.carregar()["classes"]) + [risco.NAO_IDENTIFICADO]:
        r = risco.resposta(classe, 0.9)
        assert "não substitui avaliação médica" in r["aviso"]
        assert r["primeiros_socorros_gerais"]
        assert "não substitui avaliação médica" in risco.texto(r)
    assert risco.resposta(risco.NAO_IDENTIFICADO)["peconhento"] is None
