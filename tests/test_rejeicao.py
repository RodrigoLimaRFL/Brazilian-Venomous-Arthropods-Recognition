import numpy as np

from artropodes.classificacao import rejeicao as rj


def test_energia():
    lg = np.array([[0.0, 0.0], [10.0, -10.0]])
    np.testing.assert_allclose(rj.energia(lg), [-np.log(2), -10.0], atol=1e-4)


def test_recall_medio_conta_rejeitadas_como_erro():
    y = np.array([0, 0, 1, 1])
    p = np.array([0, 0, 1, 0])
    aceita = np.array([True, False, True, True])
    assert rj.recall_medio(y, p, aceita, [0, 1]) == 0.5


def test_escolher_e_decidir():
    # classe 0 peçonhenta, 1 "outro"; a imagem 2 (peçonhenta, certa) tem a confiança mais baixa
    lg = np.array([[9.0, 0.0], [8.0, 0.0], [0.5, 0.0], [0.0, 7.0]])
    y = np.array([0, 0, 0, 1])
    c = rj.curva(y, lg, [0], outro=1)
    assert rj.escolher(c, 0.0) >= rj.energia(lg)[2]  # rejeitá-la derrubaria o recall
    lim = rj.escolher(c, 0.5)
    assert lim < rj.energia(lg)[2]
    d = rj.decidir(lg, ["tityus", "outro"], lim)
    assert d.tolist() == ["tityus", "tityus", rj.NAO_IDENTIFICADO, rj.NAO_IDENTIFICADO]
