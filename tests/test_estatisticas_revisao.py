from artropodes.anotacao import estatisticas_revisao as er


def _r(i, x, y=0, w=10, h=10, score=None, tipo="rectanglelabels"):
    r = {"id": i, "type": tipo, "original_width": 100, "original_height": 100,
         "value": {"x": x, "y": y, "width": w, "height": h}}
    if score is not None:
        r["score"] = score
    return r


def _tarefa(pid, sugeridas, finais):
    return {"data": {"photo_id": pid, "split": "test", "classe": "c", "grupo": "aranhas"},
            "annotations": [{"was_cancelled": False, "updated_at": "1", "lead_time": 2.0,
                             "prediction": {"result": sugeridas}, "result": finais}]}


def test_eventos_e_resumo():
    tarefas = [
        # mantida (a), ajustada (b), removida como duplicata (c sobre a), removida falso positivo (d)
        _tarefa(1, [_r("a", 0, score=0.5), _r("b", 50, score=0.4), _r("c", 1, score=0.37), _r("d", 80, y=80, score=0.6)],
                [_r("a", 0), _r("b", 52, w=12)]),
        # sem sugestão; o revisor acrescenta uma caixa marcada como grupo
        _tarefa(2, [], [_r("n", 10), {"id": "n", "type": "choices", "value": {"choices": ["grupo"]}}]),
        # sem sugestão e confirmada vazia
        _tarefa(3, [], []),
        # caixa sugerida mantida, só marcada como grupo
        _tarefa(4, [_r("g", 0, score=0.5)], [_r("g", 0), {"id": "g", "type": "choices", "value": {"choices": ["grupo"]}}]),
    ]
    ev = er.eventos(tarefas)
    e1 = ev[ev.photo_id == 1]
    assert sorted(e1["evento"]) == ["ajustada", "mantida", "removida", "removida"]
    assert sorted(e1.loc[e1.evento == "removida", "motivo"]) == ["duplicata", "falso positivo"]
    adi = ev[ev.evento == "adicionada"].iloc[0]
    assert adi["motivo"] == "imagem sem sugestão" and adi["grupo"]

    img = er.por_imagem(ev).set_index("photo_id")
    assert img.loc[1, "tipo"] == "mista" and img.loc[2, "tipo"] == "só adição" and img.loc[3, "tipo"] == "sem alteração"
    assert img.loc[4, "tipo"] == "só grupo"

    tab = er.resumo(ev, img)["total"]
    assert (tab["caixas sugeridas"], tab["mantidas"], tab["ajustadas"], tab["removidas"], tab["adicionadas"]) == (5, 2, 1, 2, 1)
    assert tab["caixas finais"] == 4 and tab["imagens finais sem caixas"] == 1
    assert tab["caixas marcadas grupo"] == 2 and tab["caixas sugeridas marcadas grupo"] == 1

    sc = er.por_score(ev)
    assert sc["total"].sum() == 5 and sc.loc["0.36–0.40", "removida"] == 1
