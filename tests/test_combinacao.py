import numpy as np

from artropodes.classificacao import combinacao as cb


def test_top_k_ordenado():
    s = np.array([[0.1, 0.9, 0.5, 0.3, 0.7, 0.0]])
    assert cb.top_k(s, 3).tolist() == [[1, 4, 2]]


def test_por_faixa():
    top5 = np.array([[0, 1, 2, 3, 4], [2, 0, 1, 3, 4], [3, 4, 0, 1, 2]])
    y = np.array([0, 0, 1])
    f = cb.por_faixa(top5, y, np.array([0, 200]))
    assert f.loc["0", "imagens"] == 2 and f.loc["0", "top1"] == 0.5 and f.loc["0", "top5"] == 1.0
    assert f.loc["100+", "top1"] == 0.0 and f.loc["100+", "top5"] == 1.0
