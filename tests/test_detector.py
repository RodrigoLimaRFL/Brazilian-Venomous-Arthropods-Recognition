import pandas as pd
import pytest

from artropodes.deteccao import detector as d


def _imagens():
    return pd.DataFrame([
        {"photo_id": 1, "split": "train", "situacao": "aceita", "classe": "a", "largura_img": 100, "altura_img": 100},
        {"photo_id": 2, "split": "train", "situacao": "gabarito", "classe": "a", "largura_img": 100, "altura_img": 100},
        {"photo_id": 3, "split": "validation", "situacao": "revisada", "classe": "b", "largura_img": 100, "altura_img": 100},
        {"photo_id": 4, "split": "test", "situacao": "aceita", "classe": "b", "largura_img": 100, "altura_img": 100},
    ])


def _caixa(pid, x1, score=1.0):
    return {"photo_id": pid, "x1": x1, "y1": 0, "x2": x1 + 10, "y2": 10, "score": score}


def test_conjuntos_tira_gabarito_e_teste():
    cj = d.conjuntos(_imagens())
    assert cj == {"train": [1], "val": [3], "gabarito": [2]}


def test_montar_imagem_sem_caixa_tem_rotulo_vazio(tmp_path):
    for i in (1, 3):
        (tmp_path / f"{i}.jpg").write_bytes(b"x")
    df = pd.DataFrame({"photo_id": [1, 3], "arquivo": [str(tmp_path / "1.jpg"), str(tmp_path / "3.jpg")]})
    caixas = pd.DataFrame([_caixa(1, 0)])
    yaml = d.montar(df, _imagens(), caixas, {"train": [1], "val": [3]}, tmp_path / "ds")
    assert (tmp_path / "ds/labels/train/1.txt").read_text().startswith("0 0.050000 0.050000 0.100000 0.100000")
    assert (tmp_path / "ds/labels/val/3.txt").read_text() == ""
    assert (tmp_path / "ds/images/val/3.jpg").exists() and "names:" in yaml.read_text()


def test_metricas_e_recall_por_classe():
    ref = pd.DataFrame([_caixa(1, 0), _caixa(1, 50), _caixa(3, 0)])
    pred = pd.DataFrame([_caixa(1, 0, 0.9), _caixa(3, 0, 0.8), _caixa(3, 80, 0.3)])
    r = d.metricas(pred, ref, [1, 3])
    assert r["caixas"] == 3 and r["recall"] == pytest.approx(2 / 3)
    assert r["ap50"] == pytest.approx(2 / 3) and r["ap50_95"] == pytest.approx(2 / 3)
    rc = d.recall_por_classe(pred, ref, [1, 3], _imagens().set_index("photo_id")["classe"], 0.5)
    assert rc.to_dict() == {"a": 0.5, "b": 1.0}
