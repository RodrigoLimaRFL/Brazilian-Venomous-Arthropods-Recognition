"""Cliente mínimo para a API pública do iNaturalist (v1), baseado em requests.

Respeita as recomendações de uso da API: no máximo ~1 requisição por segundo,
User-Agent identificável e novas tentativas com espera em caso de erro/429.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator

import requests

log = logging.getLogger(__name__)

API_URL = "https://api.inaturalist.org/v1"
USER_AGENT = "artropodes-peconhentos/0.1 (SCC0287; dataset academico)"
MAX_PER_PAGE = 200
TAXA_BATCH = 30


class INatError(RuntimeError):
    pass


class INatClient:
    def __init__(
        self,
        min_interval: float = 1.0,
        max_retries: int = 10,
        timeout: float = 60.0,
        session: requests.Session | None = None,
    ):
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.timeout = timeout
        self._sessao_propria = session is None
        self.session = session or self._nova_sessao()
        self.session.headers.setdefault("User-Agent", USER_AGENT)
        self._last_request = 0.0

    @staticmethod
    def _nova_sessao() -> requests.Session:
        s = requests.Session()
        s.headers["User-Agent"] = USER_AGENT
        return s

    def _wait(self) -> None:
        elapsed = time.monotonic() - self._last_request
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_request = time.monotonic()

    def get(self, path: str, **params) -> dict:
        """GET em `API_URL/path`, com limite de taxa e novas tentativas."""
        url = f"{API_URL}/{path.lstrip('/')}"
        params = {k: _encode(v) for k, v in params.items() if v is not None}
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            self._wait()
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
            except requests.RequestException as e:
                last_error = e
                # Conexões reaproveitadas podem ficar quebradas (ex.: SSL EOF): recomeça.
                if self._sessao_propria:
                    self.session.close()
                    self.session = self._nova_sessao()
            else:
                if resp.status_code == 200:
                    return resp.json()
                last_error = INatError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                if resp.status_code < 500 and resp.status_code != 429:
                    raise last_error
            backoff = min(120.0, 2.0 * 2**attempt)
            log.warning("Falha em %s (%s); nova tentativa em %.0fs", path, last_error, backoff)
            time.sleep(backoff)
        raise INatError(f"Falha após {self.max_retries} tentativas em {path}: {last_error}")

    def count_observations(self, **params) -> int:
        return self.get("observations", **params, per_page=0)["total_results"]

    def iter_observations(self, limit: int | None = None, **params) -> Iterator[dict]:
        """Itera sobre todas as observações que atendem aos filtros.

        Usa paginação por `id_above` (ordem crescente de id), que não sofre o
        limite de 10 mil resultados da paginação por `page`.
        """
        params = {k: v for k, v in params.items() if k not in ("page", "order", "order_by")}
        id_above = 0
        yielded = 0
        while True:
            data = self.get(
                "observations",
                **params,
                id_above=id_above,
                order="asc",
                order_by="id",
                per_page=MAX_PER_PAGE,
            )
            results = data["results"]
            for obs in results:
                yield obs
                yielded += 1
                if limit is not None and yielded >= limit:
                    return
            if len(results) < MAX_PER_PAGE:
                return
            id_above = results[-1]["id"]

    def id_range(self, **params) -> tuple[int, int] | None:
        """Menor e maior id das observações que atendem aos filtros."""
        params = {k: v for k, v in params.items() if k not in ("page", "order", "order_by")}
        ext = []
        for ordem in ("asc", "desc"):
            res = self.get("observations", **params, order=ordem, order_by="id", per_page=1)["results"]
            if not res:
                return None
            ext.append(res[0]["id"])
        return ext[0], ext[1]

    def observations_after(self, id_above: int, n: int, **params) -> list[dict]:
        """As `n` primeiras observações com id > `id_above` que atendem aos filtros."""
        params = {k: v for k, v in params.items() if k not in ("page", "order", "order_by")}
        return self.get("observations", **params, id_above=id_above, order="asc", order_by="id", per_page=n)["results"]

    def get_taxa(self, ids) -> dict[int, dict]:
        """Busca táxons (com ancestrais) por id, em lotes de 30."""
        ids = sorted(set(int(i) for i in ids))
        out: dict[int, dict] = {}
        for i in range(0, len(ids), TAXA_BATCH):
            batch = ids[i : i + TAXA_BATCH]
            data = self.get(f"taxa/{','.join(map(str, batch))}")
            for t in data["results"]:
                out[t["id"]] = t
        return out


def _encode(value):
    if isinstance(value, (list, tuple, set)):
        return ",".join(str(v) for v in value)
    if isinstance(value, bool):
        return "true" if value else "false"
    return value
