import numpy as np
import pandas as pd
import pytest
from PIL import Image

from artropodes.dataset import dedup, split


def test_pares_proximos():
    h = np.array([0b0000, 0b0011, 0xFFFF, 0b0001], dtype=np.uint64)
    assert sorted(dedup.pares_proximos(h, 1, bloco=2)) == [(0, 3), (1, 3)]
    assert sorted(dedup.pares_proximos(h, 2)) == [(0, 1), (0, 3), (1, 3)]


def _img(path, seed, size=(64, 64)):
    rng = np.random.default_rng(seed)
    arr = (rng.random((8, 8, 3)) * 255).astype("uint8")
    Image.fromarray(arr).resize(size, Image.NEAREST).save(path)
    return str(path)


def test_deduplicar(tmp_path):
    a = _img(tmp_path / "a.jpg", 1)
    a2 = _img(tmp_path / "a2.jpg", 1, size=(128, 128))  # mesma imagem redimensionada
    b = _img(tmp_path / "b.jpg", 2)
    b2 = _img(tmp_path / "b2.jpg", 2)
    c = _img(tmp_path / "c.jpg", 3)
    df = pd.DataFrame({
        "arquivo": [a, a2, b, b2, c],
        "classe": ["x", "x", "x", "y", "z"],
        "domestico": [False, True, False, False, False],
        "observation_id": [1, 2, 3, 4, 5],
    })
    out = dedup.deduplicar(df, distancia_max=4)
    # a/a2: mesma classe -> fica a doméstica; b/b2: classes diferentes -> ambas saem
    assert sorted(out["observation_id"]) == [2, 5]


def _df_split(n_obs=60, seed=0):
    rng = np.random.default_rng(seed)
    linhas = []
    for o in range(n_obs):
        dom = o < 20
        for k in range(rng.integers(1, 8)):
            linhas.append({
                "observador_id": o,
                "classe": ["a", "b"][int(rng.integers(0, 2))],
                "domestico": dom and k % 2 == 0,
            })
    return pd.DataFrame(linhas)


P = {"train": 0.7, "validation": 0.15, "test": 0.15}


def test_split_sem_vazamento_e_teste_domestico():
    df = _df_split(n_obs=200)
    out, rel = split.dividir(df, P, seed=1)
    assert out.groupby("observador_id")["split"].nunique().max() == 1
    assert (out["domestico"] == (out["split"] == "test_casa")).all()
    assert set(out["split"]) == {"train", "validation", "test", "test_casa"}
    # observadores com fotos domésticas perdem as não domésticas
    assert rel.descartadas == int((df["observador_id"].isin(range(20)) & ~df["domestico"]).sum())
    assert rel.tabela.loc["TOTAL"].sum() == len(out)
    resto = out[out["split"] != "test_casa"]
    frac = resto["split"].value_counts(normalize=True)
    assert abs(frac["train"] - 0.70) < 0.06
    assert abs(frac["validation"] - 0.15) < 0.04
    assert abs(frac["test"] - 0.15) < 0.04


def test_split_sem_domesticas():
    df = _df_split()
    df["domestico"] = False
    out, rel = split.dividir(df, P)
    assert "test_casa" not in set(out["split"])
    assert rel.tabela.loc["TOTAL", "test_casa"] == 0
    assert len(out) == len(df)


def test_split_reprodutivel():
    df = _df_split()
    a, _ = split.dividir(df, P, seed=3)
    b, _ = split.dividir(df, P, seed=3)
    pd.testing.assert_frame_equal(a, b)


def test_confirmar_pares(tmp_path):
    # Animais pequenos e diferentes sobre o mesmo fundo liso (falso positivo típico do pHash)
    from PIL import ImageDraw
    arqs = []
    for k, forma in enumerate(["ellipse", "rectangle"]):
        img = Image.new("L", (256, 256), 200)
        d = ImageDraw.Draw(img)
        getattr(d, forma)((110 + 8 * k, 100, 150, 160 - 10 * k), fill=30)
        arqs.append(str(tmp_path / f"{k}.png"))
        img.save(arqs[-1])
    Image.open(arqs[0]).resize((512, 512)).save(tmp_path / "0_grande.png")
    arqs.append(str(tmp_path / "0_grande.png"))
    assert dedup.confirmar_pares(arqs, [(0, 1)], 0.95) == []          # imagens diferentes
    assert dedup.confirmar_pares(arqs, [(0, 2)], 0.95) == [(0, 2)]    # cópia redimensionada
