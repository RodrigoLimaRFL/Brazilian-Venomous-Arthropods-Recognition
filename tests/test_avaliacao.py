import pandas as pd

from artropodes import avaliacao as av

NI = av.NI


def _r():
    return pd.DataFrame({
        "classe": ["tityus", "tityus", "tityus", "tityus", "outro", "outro", "bothriurus"],
        "peconhento": [True, True, True, True, False, False, False],
        "prevista": ["tityus", "phoneutria", "bothriurus", NI, NI, "loxosceles", NI]})


def test_acerto_outro_e_nao_identificado():
    r = _r()
    assert av.acerto(r["classe"], r["prevista"]).tolist() == [True, False, False, False, True, False, False]


def test_tipos_de_erro():
    te = av.tipos_de_erro(_r(), {"tityus", "phoneutria", "loxosceles"}).set_index("tipo")["imagens"]
    assert te["peconhento_correto"] == 1 and te["peconhento_como_outro_peconhento"] == 1
    assert te["peconhento_como_inofensivo"] == 1 and te["peconhento_nao_identificado"] == 1
    assert te["inofensivo_correto"] == 1 and te["inofensivo_como_peconhento"] == 1
    assert te["inofensivo_nao_identificado"] == 1 and te.sum() == len(_r())


def test_wilson():
    lo, hi = av.wilson(90, 100)
    assert 0.82 < lo < 0.84 and 0.94 < hi < 0.95
