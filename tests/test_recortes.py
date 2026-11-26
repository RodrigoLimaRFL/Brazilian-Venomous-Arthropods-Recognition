import pandas as pd

from artropodes.classificacao import recortes as rc


def _cx(pid, x1, x2, score=1.0):
    return {"photo_id": pid, "x1": x1, "y1": 0, "x2": x2, "y2": 10, "score": score}


def test_maior_caixa():
    c = pd.DataFrame([_cx(1, 0, 5), _cx(1, 10, 40), _cx(2, 0, 3)])
    m = rc.maior_caixa(c).set_index("photo_id")
    assert m.loc[1, "x1"] == 10 and m.loc[2, "x2"] == 3


def test_com_margem_limita_a_imagem():
    assert rc.com_margem(10, 10, 110, 60, 200, 100) == (0, 5, 120, 65)
    assert rc.com_margem(150, 0, 200, 100, 200, 100) == (145, 0, 200, 100)


def test_caixas_escolhidas():
    imagens = pd.DataFrame({"photo_id": [1, 2, 3, 4], "split": ["train", "train", "test", "test_casa"]})
    consolidadas = pd.DataFrame([_cx(1, 0, 5), _cx(1, 0, 50)])  # imagem 2 sem caixas: fica de fora
    detectadas = pd.DataFrame([_cx(3, 0, 9, 0.9), _cx(3, 0, 90, 0.2), _cx(4, 0, 5, 0.1)])
    e = rc.caixas_escolhidas(imagens, consolidadas, detectadas, limiar=0.37).set_index("photo_id")
    assert sorted(e.index) == [1, 3, 4]
    assert e.loc[1, "x2"] == 50 and e.loc[1, "n_caixas_imagem"] == 2 and e.loc[1, "origem_caixa"] == "consolidada"
    assert e.loc[3, "x2"] == 9 and e.loc[3, "n_caixas_imagem"] == 1  # caixa abaixo do limiar ignorada
    assert bool(e.loc[4, "sem_deteccao"]) and not bool(e.loc[3, "sem_deteccao"])
