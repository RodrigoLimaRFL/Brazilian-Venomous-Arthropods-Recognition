import os

import pytest

from artropodes.dataset.inat_client import INatClient, INatError


class FakeResponse:
    def __init__(self, status, payload=None):
        self.status_code = status
        self._payload = payload or {}
        self.text = str(payload)

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.headers = {}

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, dict(params or {})))
        return self.responses.pop(0)

    def close(self):
        pass


def make_client(responses):
    session = FakeSession(responses)
    client = INatClient(min_interval=0, session=session)
    return client, session


def test_paginacao_por_id_above(monkeypatch):
    page1 = {"results": [{"id": i} for i in range(1, 201)]}
    page2 = {"results": [{"id": 201}, {"id": 202}]}
    client, session = make_client([FakeResponse(200, page1), FakeResponse(200, page2)])
    ids = [o["id"] for o in client.iter_observations(taxon_id=1, page=5)]
    assert ids == list(range(1, 203))
    assert session.calls[0][1]["id_above"] == 0
    assert session.calls[1][1]["id_above"] == 200
    assert "page" not in session.calls[0][1]
    assert session.calls[0][1]["order_by"] == "id"


def test_limite_de_observacoes():
    page1 = {"results": [{"id": i} for i in range(1, 201)]}
    client, _ = make_client([FakeResponse(200, page1)])
    assert len(list(client.iter_observations(limit=10))) == 10


def test_listas_viram_virgula():
    client, session = make_client([FakeResponse(200, {"total_results": 3, "results": []})])
    assert client.count_observations(photo_license=["cc0", "cc-by"], verifiable=True) == 3
    params = session.calls[0][1]
    assert params["photo_license"] == "cc0,cc-by"
    assert params["verifiable"] == "true"
    assert params["per_page"] == 0


def test_retenta_em_429(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    client, session = make_client([FakeResponse(429), FakeResponse(200, {"total_results": 1})])
    assert client.count_observations() == 1
    assert len(session.calls) == 2


def test_erro_4xx_nao_retenta(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    client, session = make_client([FakeResponse(422, {"error": "x"})])
    with pytest.raises(INatError):
        client.count_observations()
    assert len(session.calls) == 1


@pytest.mark.skipif(not os.environ.get("INAT_LIVE"), reason="defina INAT_LIVE=1 para testar a API real")
def test_api_real():
    client = INatClient()
    n = client.count_observations(taxon_id=48137, place_id=6878, quality_grade="research")
    assert n > 0
    taxa = client.get_taxa([48137])
    assert taxa[48137]["name"] == "Loxosceles"
    obs = list(client.iter_observations(limit=3, taxon_id=48137, place_id=6878))
    assert len(obs) == 3 and obs[0]["id"] < obs[1]["id"]


def test_recria_sessao_propria_apos_erro_de_conexao(monkeypatch):
    import requests
    monkeypatch.setattr("time.sleep", lambda s: None)
    client = INatClient(min_interval=0)
    sessoes = []

    class Quebrada(FakeSession):
        def get(self, *a, **k):
            raise requests.ConnectionError("SSL EOF")

    client.session = Quebrada([])
    monkeypatch.setattr(INatClient, "_nova_sessao", staticmethod(lambda: sessoes.append(1) or FakeSession([FakeResponse(200, {"total_results": 2})])))
    assert client.count_observations() == 2
    assert len(sessoes) == 1
