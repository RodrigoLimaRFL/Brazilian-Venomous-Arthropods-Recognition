import pandas as pd
import pytest

from artropodes.anotacao import preanotacao as pa


def _df():
    return pd.DataFrame([
        {"photo_id": i, "observation_id": i, "classe": "tityus", "grupo": "escorpioes", "split": "train",
         "arquivo": f"data/imagens/{i}.jpg", "observation_url": "u"}
        for i in range(1, 6)
    ])


def _prev():
    c = {"largura_img": 200, "altura_img": 100}
    return pd.DataFrame([
        {"photo_id": 1, **c, "x1": 0, "y1": 0, "x2": 50, "y2": 50, "score": 0.9},   # aceita
        {"photo_id": 1, **c, "x1": 60, "y1": 0, "x2": 90, "y2": 50, "score": 0.5},  # abaixo do aceite: descartada
        {"photo_id": 2, **c, "x1": 0, "y1": 0, "x2": 100, "y2": 50, "score": 0.5},  # revisar, com sugestão
        {"photo_id": 2, **c, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "score": 0.2},   # abaixo da sugestão
        {"photo_id": 3, **c, "x1": None, "y1": None, "x2": None, "y2": None, "score": None},  # nada encontrado
        {"photo_id": 4, **c, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "score": 0.99},  # gabarito prevalece
    ])


def _gold():
    return pd.DataFrame([{"photo_id": 4, "classe": "tityus", "x1": 5, "y1": 5, "x2": 20, "y2": 20, "grupo": True}])


def test_decidir():
    img, cx = pa.decidir(_df(), _prev(), _gold())
    sit = img.set_index("photo_id")["situacao"].to_dict()
    assert sit == {1: "aceita", 2: "revisar", 3: "revisar", 4: "gabarito", 5: "nao_processada"}
    assert img.set_index("photo_id")["n_caixas"].to_dict() == {1: 1, 2: 0, 3: 0, 4: 1, 5: 0}
    por_origem = cx.groupby("origem")["photo_id"].apply(list).to_dict()
    assert por_origem == {"automatica": [1], "gabarito": [4], "sugestao": [2]}
    assert bool(cx.loc[cx["origem"] == "gabarito", "grupo"].iloc[0])


def test_tarefas_revisao_com_sugestoes_em_porcentagem(tmp_path):
    df = _df()
    img, cx = pa.decidir(df, _prev(), _gold())
    tarefas = pa.tarefas_revisao(df.assign(arquivo=[str(tmp_path / f"{i}.jpg") for i in df.photo_id]),
                                 img, cx, tmp_path)
    assert [t["data"]["photo_id"] for t in tarefas] == [2, 3]
    r = tarefas[0]["predictions"][0]["result"]
    assert len(r) == 1 and r[0]["from_name"] == "caixa" and r[0]["to_name"] == "image"
    v = r[0]["value"]
    assert (v["x"], v["y"], v["width"], v["height"]) == pytest.approx((0, 0, 50, 50))
    assert tarefas[1]["predictions"][0]["result"] == []


def test_resumo():
    img, _ = pa.decidir(_df(), _prev(), _gold())
    tab = pa.resumo(img)
    assert tab.loc["total", "imagens"] == 5
    assert tab.loc["train", "% aceita"] == pytest.approx(20.0)


def test_consolidar():
    img, cx = pa.decidir(_df(), _prev(), _gold())
    revisadas = pd.DataFrame([
        {"photo_id": 2, "classe": "tityus", "x1": 1, "y1": 1, "x2": 90, "y2": 40, "grupo": False},
        {"photo_id": 3, "classe": "tityus", "x1": None, "y1": None, "x2": None, "y2": None, "grupo": False},
        {"photo_id": 1, "classe": "tityus", "x1": 0, "y1": 0, "x2": 5, "y2": 5, "grupo": False},  # não era p/ revisar
    ])
    img2, finais = pa.consolidar(img, cx, revisadas)
    sit = img2.set_index("photo_id")["situacao"].to_dict()
    assert sit == {1: "aceita", 2: "revisada", 3: "revisada", 4: "gabarito", 5: "nao_processada"}
    assert sorted(finais["origem"]) == ["automatica", "gabarito", "revisada"]
    assert "sugestao" not in set(finais["origem"])
    assert img2.set_index("photo_id")["n_caixas"].to_dict() == {1: 1, 2: 1, 3: 0, 4: 1, 5: 0}


def test_consolidar_com_pseudo_rotulos():
    img, cx = pa.decidir(_df(), _prev(), _gold())
    revisadas = pd.DataFrame([{"photo_id": 2, "classe": "tityus", "x1": 1, "y1": 1, "x2": 9, "y2": 9, "grupo": False}])
    pseudo = pd.DataFrame([
        {"photo_id": 2, "x1": 0, "y1": 0, "x2": 5, "y2": 5, "score": 0.9},  # revisão humana prevalece
        {"photo_id": 3, "x1": 0, "y1": 0, "x2": 5, "y2": 5, "score": 0.9},
        {"photo_id": 1, "x1": 0, "y1": 0, "x2": 5, "y2": 5, "score": 0.9},  # já aceita: ignorada
    ])
    img2, finais = pa.consolidar(img, cx, revisadas, pseudo)
    sit = img2.set_index("photo_id")["situacao"].to_dict()
    assert sit[2] == "revisada" and sit[3] == "aceita_yolo" and sit[1] == "aceita"
    assert finais.loc[finais["origem"] == "pseudo", "photo_id"].tolist() == [3]


def test_consolidar_com_sugestoes_nas_nao_revisadas():
    img, cx = pa.decidir(_df(), _prev(), _gold())
    img.loc[img["photo_id"] == 3, "split"] = "test"
    revisadas = pd.DataFrame(columns=["photo_id", "classe", *pa.COLS, "grupo"])
    img2, finais = pa.consolidar(img, cx, revisadas, sugestoes_em=["train"])
    sit = img2.set_index("photo_id")["situacao"].to_dict()
    assert sit[2] == "sugestao_gdino" and sit[3] == "revisar"  # 3 está no teste: não entra
    assert finais.loc[finais["origem"] == "sugestao_gdino", "photo_id"].tolist() == [2]
    # sem pedir, nada muda
    img3, _ = pa.consolidar(img, cx, revisadas)
    assert img3.set_index("photo_id")["situacao"][2] == "revisar"


def test_carregar_revisoes_ultimo_export_prevalece(tmp_path):
    import json

    def export(caminho, xs):
        res = [{"id": f"r{i}", "type": "rectanglelabels", "original_width": 100, "original_height": 100,
                "value": {"x": x, "y": 0, "width": 10, "height": 10, "rectanglelabels": ["artrópode"]}}
               for i, x in enumerate(xs)]
        t = [{"data": {"photo_id": 7, "classe": "tityus"},
              "annotations": [{"result": res, "was_cancelled": False, "updated_at": "2026-01-01"}]}]
        caminho.write_text(json.dumps(t), encoding="utf-8")
        return caminho

    r = pa.carregar_revisoes([export(tmp_path / "a.json", [0, 50]), export(tmp_path / "b.json", [20])])
    assert r["x1"].tolist() == [20]
