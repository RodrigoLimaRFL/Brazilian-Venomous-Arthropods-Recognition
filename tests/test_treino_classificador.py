import numpy as np
import pandas as pd
import pytest

from artropodes.classificacao import treino as t


def test_pesos_inv_raiz_media_um():
    y = np.array([0, 0, 0, 0, 1])
    w = t.pesos_inv_raiz(y, 3)
    assert w[1] / w[0] == pytest.approx(2.0) and w[2] == 0 and w[y].mean() == pytest.approx(1.0)


def test_rotulos_especie_so_nas_classes_alvo():
    rec = pd.DataFrame([
        {"photo_id": 1, "split": "train", "recorte": "a", "grupo": "aranhas", "classe": "tityus", "peconhento": True,
         "especie": "Tityus serrulatus", "ordem": "Scorpiones", "familia": "Buthidae"},
        {"photo_id": 2, "split": "validation", "recorte": "b", "grupo": "outro", "classe": "outro", "peconhento": False,
         "especie": "Tityus serrulatus", "ordem": "Scorpiones", "familia": "Buthidae"},
        {"photo_id": 3, "split": "test", "recorte": "c", "grupo": "aranhas", "classe": "tityus", "peconhento": True,
         "especie": "Tityus bahiensis", "ordem": "Scorpiones", "familia": "Buthidae"},
    ])
    r = t.rotulos(rec)
    assert r["especies"] == ["Tityus bahiensis", "Tityus serrulatus"]  # inclui a que só está no teste
    assert list(r["tabela"]["photo_id"]) == [1, 2]
    assert list(r["y_especie"]) == [1, -1] and r["peconhentas"] == [1]


def test_metricas():
    m = t.metricas([0, 0, 1, 1], [0, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 1], [0, -1, 1, 1],
                   np.array([[0, 1], [0, 1], [0, 1], [1, 0]]), ["a", "b"], [1])
    assert m["acc_classe"] == 0.75 and m["recall_a"] == 0.5 and m["recall_peconhentas"] == 1.0
    assert m["especie_top1"] == pytest.approx(2 / 3) and m["especie_top5"] == 1.0
