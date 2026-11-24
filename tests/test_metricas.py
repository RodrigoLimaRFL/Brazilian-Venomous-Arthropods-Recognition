import numpy as np
import pandas as pd
import pytest

from artropodes.anotacao import metricas as m


def caixas(photo_id, lista, score=None, grupo=None):
    linhas = []
    for k, (x1, y1, x2, y2) in enumerate(lista):
        d = {"photo_id": photo_id, "x1": x1, "y1": y1, "x2": x2, "y2": y2}
        if score is not None:
            d["score"] = score[k]
        if grupo is not None:
            d["grupo"] = grupo[k]
        linhas.append(d)
    return pd.DataFrame(linhas)


def test_iou():
    v = m.iou(np.array([[0, 0, 10, 10]]), np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]]))
    assert v[0, 0] == pytest.approx(1.0)
    assert v[0, 1] == pytest.approx(50 / 150)
    assert v[0, 2] == 0


def test_casamento_guloso_por_confianca():
    gold = caixas(1, [(0, 0, 10, 10)], grupo=[False])
    pred = caixas(1, [(0, 0, 10, 10), (1, 1, 10, 10)], score=[0.5, 0.9])
    c = m.casar_imagem(pred, gold)
    # a de maior confiança casa primeiro; a outra vira falso positivo (duplicata)
    assert list(c["status"]) == ["tp", "fp"]


def test_grupo_ignora_individuos_internos_so_se_pedido():
    gold = caixas(1, [(0, 0, 100, 100)], grupo=[True])
    pred = caixas(1, [(10, 10, 20, 20), (30, 30, 40, 40), (200, 200, 210, 210)], score=[0.9, 0.8, 0.7])
    assert list(m.casar_imagem(pred, gold, usar_grupo=True)["status"]) == ["ignorada", "ignorada", "fp"]
    # padrão: a marcação de grupo não entra no cálculo dos erros
    assert list(m.casar_imagem(pred, gold)["status"]) == ["fp", "fp", "fp"]


def test_ap_e_limiar():
    gold = pd.concat([caixas(1, [(0, 0, 10, 10)], grupo=[False]), caixas(2, [(0, 0, 10, 10)], grupo=[False])])
    pred = pd.concat([
        caixas(1, [(0, 0, 10, 10), (50, 50, 60, 60)], score=[0.9, 0.3]),
        caixas(2, [(0, 0, 10, 10)], score=[0.6]),
    ])
    c = m.casar(pred, gold)
    curva = m.precisao_recall(c, len(gold))
    assert m.average_precision(curva) == pytest.approx(1.0)
    melhor = m.melhor_limiar(c, len(gold))
    assert melhor["f1"] == pytest.approx(1.0) and melhor["limiar"] > 0.3


def test_acerto_top1_e_imagem_correta():
    gold = caixas(1, [(0, 0, 10, 10), (20, 20, 30, 30)], grupo=[False, False])
    pred = caixas(1, [(0, 0, 10, 10), (20, 20, 30, 30)], score=[0.9, 0.8])
    assert m.acerto_top1(pred, gold) == 1.0
    assert m.imagem_correta(pred, gold)
    assert not m.imagem_correta(pred.iloc[:1], gold)  # faltou uma caixa


def test_concordancia():
    a = caixas(1, [(0, 0, 10, 10), (20, 20, 30, 30)], score=[0.9, 0.4])
    b = caixas(1, [(20, 20, 30, 31), (0, 0, 10, 10)], score=[0.7, 0.8])
    acordo = m.concordancia(a, b, 0.8)
    assert acordo is not None and list(acordo["score"]) == [0.8, 0.4]
    assert m.concordancia(a, b.iloc[:1], 0.8) is None
    assert m.concordancia(a, caixas(1, [(0, 0, 10, 10), (40, 40, 50, 50)], score=[1, 1]), 0.8) is None
