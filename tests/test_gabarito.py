from pathlib import Path

import pandas as pd

from artropodes.anotacao import gabarito


def _df():
    linhas = []
    pid = 0
    for classe, n in {"rara": 3, "media": 30, "grande": 100}.items():
        for split in ("train", "validation", "test", "test_casa"):
            for _ in range(n):
                pid += 1
                linhas.append({"classe": classe, "split": split, "photo_id": pid, "observation_id": pid,
                               "arquivo": f"data/imagens/{pid}.jpg", "grupo": "g", "observation_url": "u"})
    return pd.DataFrame(linhas)


def test_amostra_estratificada_sem_teste():
    a = gabarito.amostrar(_df(), 40, seed=0)
    assert len(a) == 40
    assert set(a["split"]) <= {"train", "validation"}
    cont = a.groupby("classe").size()
    assert cont["rara"] == 6  # todas as de train+validation
    assert abs(cont["media"] - cont["grande"]) <= 1
    assert a["photo_id"].is_unique


def test_amostra_reprodutivel():
    pd.testing.assert_frame_equal(gabarito.amostrar(_df(), 40, seed=1), gabarito.amostrar(_df(), 40, seed=1))


def test_tarefas_label_studio(tmp_path):
    a = gabarito.amostrar(_df(), 10, seed=0)
    a["arquivo"] = [str(tmp_path / "data" / "imagens" / f"{p}.jpg") for p in a["photo_id"]]
    t = gabarito.tarefas_label_studio(a, tmp_path)
    assert len(t) == 10
    assert t[0]["data"]["image"].startswith("/data/local-files/?d=data/imagens/")
    assert isinstance(t[0]["data"]["photo_id"], int)
