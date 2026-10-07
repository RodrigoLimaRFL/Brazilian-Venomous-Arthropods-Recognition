"""Download das imagens das observações coletadas.

O iNaturalist pede que não se baixe mais que ~5 GB de mídia por hora (24 GB/dia);
o limite de bytes por hora é configurável e aplicado a todas as threads em conjunto.
"""

from __future__ import annotations

import io
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

from .inat_client import USER_AGENT

log = logging.getLogger(__name__)


class LimiteDeBanda:
    """Garante uma taxa média de no máximo `bytes_por_hora` desde o início."""

    def __init__(self, bytes_por_hora: float, folga_bytes: float = 50e6):
        self.taxa = bytes_por_hora / 3600.0
        self.folga = folga_bytes
        self.inicio = time.monotonic()
        self.total = 0
        self._lock = threading.Lock()

    def registrar(self, n: int) -> None:
        with self._lock:
            self.total += n
            espera = (self.total - self.folga) / self.taxa - (time.monotonic() - self.inicio)
        if espera > 0:
            time.sleep(espera)


def caminho_imagem(pasta: Path, photo_id: int) -> Path:
    return pasta / f"{photo_id}.jpg"


def _baixar(session, url: str, destino: Path, limite: LimiteDeBanda, tentativas: int = 4):
    for i in range(tentativas):
        try:
            resp = session.get(url, timeout=60)
            if resp.status_code == 200:
                limite.registrar(len(resp.content))
                img = Image.open(io.BytesIO(resp.content))
                img.verify()
                destino.write_bytes(resp.content)
                return
            if resp.status_code == 404:
                raise FileNotFoundError(url)
        except (requests.RequestException, OSError) as e:
            if isinstance(e, FileNotFoundError) or i == tentativas - 1:
                raise
        time.sleep(2 * 2**i)
    raise RuntimeError(f"Falha ao baixar {url}")


def baixar_imagens(df: pd.DataFrame, pasta: str | Path, threads: int = 4, gb_por_hora: float = 4.0) -> pd.DataFrame:
    """Baixa as imagens que ainda não existem em `pasta` e devolve o df com as colunas
    `arquivo`, `largura` e `altura`; linhas cujo download falhou são removidas."""
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    adapter = requests.adapters.HTTPAdapter(pool_connections=threads, pool_maxsize=threads)
    session.mount("https://", adapter)
    limite = LimiteDeBanda(gb_por_hora * 1e9)

    pendentes = [
        (r.photo_id, r.photo_url)
        for r in df.itertuples()
        if not caminho_imagem(pasta, r.photo_id).exists()
    ]
    falhas: set[int] = set()
    with ThreadPoolExecutor(threads) as ex:
        futuros = {
            ex.submit(_baixar, session, url, caminho_imagem(pasta, pid), limite): pid
            for pid, url in pendentes
        }
        for fut in tqdm(as_completed(futuros), total=len(futuros), desc="download"):
            try:
                fut.result()
            except Exception as e:
                falhas.add(futuros[fut])
                log.warning("Falha na foto %s: %s", futuros[fut], e)

    linhas = []
    for r in df.to_dict("records"):
        arq = caminho_imagem(pasta, r["photo_id"])
        if r["photo_id"] in falhas or not arq.exists():
            continue
        with Image.open(arq) as img:
            r["largura"], r["altura"] = img.size
        r["arquivo"] = str(arq)
        linhas.append(r)
    log.info("%d imagens disponíveis, %d falhas", len(linhas), len(falhas))
    return pd.DataFrame(linhas)
