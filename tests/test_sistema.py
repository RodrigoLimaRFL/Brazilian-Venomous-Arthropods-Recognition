import numpy as np
import pandas as pd

from artropodes import sistema as si
from artropodes.classificacao import rejeicao as rj
from artropodes.classificacao import recortes as rc


def test_energia_igual_a_da_rejeicao():
    lg = np.array([[1.0, 2.0, -3.0], [10.0, 0.0, 0.0]])
    np.testing.assert_allclose(si.energia(lg), rj.energia(lg))


def test_limiar_por_perda_igual_ao_escolhido_na_validacao():
    lg = np.array([[9.0, 0.0], [8.0, 0.0], [0.5, 0.0], [0.0, 7.0]])
    c = rj.curva(np.array([0, 0, 0, 1]), lg, [0], outro=1)
    curva = list(zip(c["limiar"], c["recall_peconhentas"]))
    for perda in (0.0, 0.2, 0.5):
        assert si.limiar_por_perda(curva, perda) == rj.escolher(c, perda)


def test_maior_caixa_e_margem():
    cx = np.array([[0, 0, 5, 5], [0, 0, 50, 50], [0, 0, 90, 90]], float)
    c, s = si.maior_caixa(cx, np.array([0.9, 0.5, 0.2]), 0.37)
    assert c.tolist() == [0, 0, 50, 50] and s == 0.5
    assert si.maior_caixa(cx, np.array([0.1, 0.1, 0.1]), 0.37) == (None, None)
    assert si.com_margem(10, 10, 110, 60, 200, 100) == rc.com_margem(10, 10, 110, 60, 200, 100)


def test_resposta_risco_nao_identificado():
    t = {"aviso": "x", "primeiros_socorros_gerais": ["a"], "classes": {}}
    r = si.resposta_risco(si.NAO_IDENTIFICADO, t)
    assert r["peconhento"] is None and r["aviso"] == "x" and r["primeiros_socorros_gerais"] == ["a"]


def test_curva_publicada_tem_colunas_usadas():
    c = pd.read_csv("resultados/classificador/rejeicao_curva_validacao.csv")
    assert {"limiar", "recall_peconhentas"} <= set(c.columns) and np.isinf(c["limiar"]).any()
