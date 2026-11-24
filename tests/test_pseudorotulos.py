import pandas as pd
import pytest

from artropodes.anotacao import pseudorotulos as ps


def cx(pid, lista, score=None):
    return pd.DataFrame([{"photo_id": pid, "x1": a, "y1": b, "x2": c, "y2": d, "score": s}
                         for (a, b, c, d), s in zip(lista, score or [1.0] * len(lista))])


def test_conjuntos():
    img = pd.DataFrame({"photo_id": [1, 2, 3, 4, 5, 6], "split": ["train", "validation", "train", "train", "test", "train"],
                        "situacao": ["aceita", "aceita", "revisar", "revisar", "revisar", "gabarito"]})
    cj = ps.conjuntos(img, pd.DataFrame({"photo_id": [3, 5]}))
    assert cj == {"treino": {1, 2}, "calibracao": {3}, "pendentes": {4}, "gabarito": {6}}


def test_linhas_yolo_normaliza_e_recorta():
    linhas = ps.linhas_yolo(cx(1, [(-10, 0, 50, 100), (10, 10, 10.5, 20)]), 100, 200)
    assert linhas == ["0 0.250000 0.250000 0.500000 0.500000"]  # a 2ª tem largura < 1 px


def test_calibrar_escolher_e_aplicar():
    ref = pd.concat([cx(1, [(0, 0, 10, 10)]), cx(2, [(0, 0, 10, 10)]),
                     pd.DataFrame([{"photo_id": 3, "x1": None, "y1": None, "x2": None, "y2": None}])])
    yolo = pd.concat([cx(1, [(0, 0, 10, 10)], [0.9]), cx(2, [(50, 50, 60, 60)], [0.5]), cx(3, [(0, 0, 5, 5)], [0.3])])
    gdino = pd.concat([cx(1, [(0, 0, 10, 10)], [0.8]), cx(2, [(0, 0, 10, 10)], [0.9])])
    cal = ps.calibrar(yolo, gdino, ref, [1, 2, 3], limiares=[0.2, 0.6])
    r = cal.set_index(["regra", "limiar"])
    # YOLO sozinho a 0,2 aceita as 3, mas só a 1 está certa (a 3 não tem artrópode)
    assert r.loc[("yolo", 0.2), "aceitas"] == 3 and r.loc[("yolo", 0.2), "acuracia"] == pytest.approx(1 / 3)
    assert r.loc[("yolo", 0.6), "acuracia"] == 1.0
    assert r.loc[("yolo+gdino", 0.2), "aceitas"] == 1  # só concordam na imagem 1
    ps.MIN_ACEITAS, antigo = 1, ps.MIN_ACEITAS
    try:
        e = ps.escolher(cal)
    finally:
        ps.MIN_ACEITAS = antigo
    assert e["acuracia"] == 1.0
    pseudo = ps.aplicar("yolo", 0.6, yolo, gdino, [1, 2, 3])
    assert pseudo["photo_id"].tolist() == [1]


def test_amostra_auditoria_por_classe():
    img = pd.DataFrame({"photo_id": range(1, 31), "classe": ["a"] * 25 + ["b"] * 5})
    pseudo = pd.concat([cx(i, [(0, 0, 1, 1)]) for i in range(1, 31)])
    aud = ps.amostra_auditoria(pseudo, img, n=10)
    cls = img.set_index("photo_id")["classe"]
    assert sum(cls[a] == "a" for a in aud) == 10 and sum(cls[a] == "b" for a in aud) == 5


def test_wilson():
    lo, hi = ps.wilson(95, 100)
    assert lo < 0.95 < hi and 0.88 < lo < 0.90
