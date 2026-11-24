import numpy as np
import pandas as pd
import pytest

from artropodes.anotacao import erros_confianca as ec


def test_poisson_recupera_coeficientes():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 20000)
    y = rng.poisson(np.exp(0.5 - 3 * x))
    aj = ec.poisson(x, y.astype(float))
    assert aj["b0"] == pytest.approx(0.5, abs=0.05) and aj["b1"] == pytest.approx(-3, abs=0.1)
    assert aj["dispersao"] == pytest.approx(1, abs=0.05)


def test_rotulos_e_erros_por_imagem():
    pred = pd.DataFrame([
        {"photo_id": 1, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "score": 0.9},
        {"photo_id": 1, "x1": 50, "y1": 50, "x2": 60, "y2": 60, "score": 0.5},   # < 0,65 numa imagem aceita: some
        {"photo_id": 2, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "score": 0.4},     # sugestão
        {"photo_id": 2, "x1": 80, "y1": 80, "x2": 90, "y2": 90, "score": 0.38},  # sugestão falsa
    ])
    ref = pd.DataFrame([
        {"photo_id": 1, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "grupo": False},
        {"photo_id": 1, "x1": 50, "y1": 50, "x2": 60, "y2": 60, "grupo": False},
        {"photo_id": 2, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "grupo": True},
    ])
    d = ec.erros_por_imagem(pred, ref, [1, 2]).set_index("photo_id")
    assert d.loc[1, ["n_fp", "n_fn"]].tolist() == [0, 1]
    assert d.loc[2, ["n_fp", "n_fn", "n_erros"]].tolist() == [1, 0, 1]
    assert d.loc[2, "score_max"] == pytest.approx(0.4)
