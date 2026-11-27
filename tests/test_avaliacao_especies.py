import numpy as np

from artropodes import avaliacao_especies as ae

ESP = np.array(["Tityus serrulatus", "Tityus stigmurus", "Apis mellifera", "Bothriurus bonariensis"], dtype=object)
CLASSE_ESP = np.array(["tityus", "tityus", "abelhas", "bothriurus"], dtype=object)


def _top5(top1):
    """top-5 artificial: o top-1 dado, seguido das outras espécies em ordem."""
    return np.array([[p] + [i for i in range(len(ESP)) if i != p] for p in top1])


def test_por_classe_conta_erros_no_mesmo_genero_e_classe():
    y = np.array([0, 0, 1, 2])
    p = np.array([0, 1, 0, 2])  # dois erros, ambos Tityus -> outro Tityus
    t5 = {"original": _top5(p), "ajustado": _top5(p), "combinado": _top5(p)}
    tab = ae.por_classe(CLASSE_ESP[y], y, t5, ESP, CLASSE_ESP).set_index("classe")
    assert tab.loc["tityus", "imagens"] == 3 and tab.loc["tityus", "especies_presentes"] == 2
    assert np.isclose(tab.loc["tityus", "top1_combinado"], 1 / 3)
    assert tab.loc["tityus", "top5_combinado"] == 1.0
    assert tab.loc["tityus", "erros_mesmo_genero"] == 1.0 and tab.loc["tityus", "erros_mesma_classe"] == 1.0
    assert tab.loc["tityus", "genero_top1_combinado"] == 1.0
    assert tab.loc["abelhas", "erros_combinado"] == 0 and np.isnan(tab.loc["abelhas", "erros_mesmo_genero"])


def test_confusoes_ordena_pares_e_marca_genero():
    y = np.array([0, 0, 0, 1, 2])
    p = np.array([1, 1, 3, 1, 2])
    c = ae.confusoes(y, p, ESP, CLASSE_ESP)
    assert list(c.iloc[0][["verdadeira", "prevista", "imagens", "imagens_da_verdadeira"]]) == \
        ["Tityus serrulatus", "Tityus stigmurus", 2, 3]
    assert bool(c.iloc[0]["mesmo_genero"]) and not bool(c.iloc[1]["mesmo_genero"])
    assert c["imagens"].sum() == 3


def test_importancia_medica_especie_e_genero():
    y = np.array([0, 0, 1, 2, 3])
    p = np.array([0, 1, 1, 2, 0])  # um T. serrulatus vira T. stigmurus; um Bothriurus vira T. serrulatus
    t5 = {"original": _top5(p), "ajustado": _top5(p), "combinado": _top5(p)}
    alvos = [("Tityus serrulatus", "Tityus serrulatus"), ("Apis (gênero)", "Apis "), ("Solenopsis (gênero)", "Solenopsis ")]
    tab = ae.importancia_medica(y, t5, ESP, alvos).set_index("taxon")
    s = tab.loc["Tityus serrulatus"]
    assert s["imagens"] == 2 and s["top1_combinado"] == 0.5 and s["genero_top1_combinado"] == 1.0
    assert s["previstas_combinado"] == 2 and s["precisao_combinado"] == 0.5
    assert s["erro_mais_comum"] == "Tityus stigmurus"
    assert tab.loc["Apis (gênero)", "top1_combinado"] == 1.0
    assert tab.loc["Solenopsis (gênero)", "imagens"] == 0 and np.isnan(tab.loc["Solenopsis (gênero)", "top1_combinado"])
