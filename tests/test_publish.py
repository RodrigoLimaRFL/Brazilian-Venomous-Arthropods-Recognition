import numpy as np
import pandas as pd
from PIL import Image

from artropodes.dataset import publish
from artropodes.dataset.config import Classe, Config, FonteDomestica


def _cfg():
    return Config(
        filtros_comuns={}, licencas=["cc-by"], tamanho_foto="large",
        classes=[Classe("a", "g", "alvo", True, {"taxon_id": 1}, 10),
                 Classe("outro", "outro", "outro", False, {"taxon_id": 2}, 10)],
        domestico=FonteDomestica(),
        split={"proporcoes": {"train": 0.7, "validation": 0.15, "test": 0.15}},
        dedup={"distancia_max": 4}, download={}, hub={"repo_id": "x/y"},
    )


def test_montar_dataset_e_cartao(tmp_path):
    linhas = []
    for i, sp in enumerate(["train", "train", "validation", "test", "test_casa"]):
        arq = tmp_path / f"{i}.jpg"
        Image.fromarray((np.random.default_rng(i).random((20, 30, 3)) * 255).astype("uint8")).save(arq)
        linhas.append({
            "arquivo": str(arq), "split": sp, "classe": ["a", "outro"][i % 2], "grupo": "g", "papel": "alvo",
            "peconhento": True, "taxon_id": 1, "taxon_nome": "T", "taxon_rank": "genus", "ordem": "O",
            "familia": "F", "genero": "T", "especie": None, "estagio_de_vida": None,
            "domestico": sp == "test_casa", "fontes_domesticas": np.array(["projeto:1"] if sp == "test_casa" else [], dtype=object),
            "observation_id": i, "observation_url": "u", "photo_id": i, "photo_url": "p", "licenca": "cc-by",
            "atribuicao": "(c) a", "observador_id": i, "observador_login": "l", "data_observacao": None,
            "largura": 30, "altura": 20, "phash": "0" * 16,
        })
    df = pd.DataFrame(linhas)
    ds = publish.montar_dataset(df, _cfg())
    assert {k: len(v) for k, v in ds.items()} == {"train": 2, "validation": 1, "test": 1, "test_casa": 1}
    ex = ds["test_casa"][0]
    assert ex["image"].size == (30, 20)
    assert ex["fontes_domesticas"] == ["projeto:1"] and ex["especie"] is None
    assert ds["train"].features["classe"].names == ["a", "outro"]
    card = publish.cartao(df, _cfg(), "relatorio")
    assert "test_casa" in card and "70%/15%/15%" in card
