"""Detecção zero-shot de artrópodes com modelos de vocabulário aberto (pré-anotação).

O texto de busca é escolhido pela classe da observação, já conhecida, e duas estratégias
são comparadas:
  - "especifico": só o termo da classe (ex.: "spider");
  - "especifico+generico": o termo da classe mais termos genéricos ("insect", "spider"),
    para encontrar também outros artrópodes na foto (ex.: a presa de uma aranha).

As previsões de todos os termos são unidas e passam por NMS sem distinção de classe
(o detector final tem uma classe só, "artrópode").

Requer PyTorch e transformers (ambiente .venv-det). Uso:
    python -m artropodes.anotacao.deteccao --amostra data/anotacao/gabarito/amostra.csv
"""

from __future__ import annotations

import argparse
import inspect
import time
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torchvision.ops import nms
from tqdm import tqdm

TERMOS = {
    "loxosceles": "spider", "phoneutria": "spider", "latrodectus": "spider",
    "pholcidae": "spider", "lycosidae": "spider",
    "tityus": "scorpion", "bothriurus": "scorpion",
    "lonomia": "caterpillar", "lagartas_nao_urticantes": "caterpillar",
    "scolopendra": "centipede", "diplopoda": "millipede",
    "abelhas": "bee", "meliponini": "bee", "vespas": "wasp", "formigas": "ant",
    "syrphidae": "fly", "outro": "insect",
}
GENERICOS = ["insect", "spider"]
ESTRATEGIAS = ("especifico", "especifico+generico")

MODELOS = {
    "grounding-dino-base": "IDEA-Research/grounding-dino-base",
    "owlv2-base": "google/owlv2-base-patch16-ensemble",
    "owlv2-large": "google/owlv2-large-patch14-ensemble",
    "sam3": "facebook/sam3",
}

LIMIAR_MINIMO = 0.05  # guarda previsões fracas para traçar as curvas
NMS_IOU = 0.6
MAX_CAIXAS = 30


def termos(classe: str, estrategia: str) -> list[str]:
    t = [TERMOS[classe]]
    if estrategia == "especifico+generico":
        t += [g for g in GENERICOS if g not in t]
    return t


class Detector:
    """Interface comum: detectar(imagem, termos) -> (caixas N x 4, scores N, termos N)."""

    def __init__(self, nome: str, dispositivo: str):
        self.nome, self.dispositivo = nome, dispositivo

    def detectar(self, img: Image.Image, consultas: list[str]):
        raise NotImplementedError


class GroundingDino(Detector):
    def __init__(self, nome, dispositivo):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        super().__init__(nome, dispositivo)
        self.proc = AutoProcessor.from_pretrained(MODELOS[nome])
        self.modelo = AutoModelForZeroShotObjectDetection.from_pretrained(MODELOS[nome]).to(dispositivo).eval()
        params = inspect.signature(self.proc.post_process_grounded_object_detection).parameters
        self._limiar = "threshold" if "threshold" in params else "box_threshold"

    @torch.inference_mode()
    def detectar(self, img, consultas):
        texto = ". ".join(consultas) + "."
        entrada = self.proc(images=img, text=texto, return_tensors="pt").to(self.dispositivo)
        saida = self.modelo(**entrada)
        r = self.proc.post_process_grounded_object_detection(
            saida, entrada.input_ids, **{self._limiar: LIMIAR_MINIMO}, text_threshold=LIMIAR_MINIMO,
            target_sizes=[img.size[::-1]],
        )[0]
        rotulos = r.get("text_labels", r.get("labels"))
        return r["boxes"].cpu(), r["scores"].cpu(), [str(x) for x in rotulos]


class Owlv2(Detector):
    def __init__(self, nome, dispositivo):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        super().__init__(nome, dispositivo)
        self.proc = Owlv2Processor.from_pretrained(MODELOS[nome])
        self.modelo = Owlv2ForObjectDetection.from_pretrained(MODELOS[nome]).to(dispositivo).eval()

    @torch.inference_mode()
    def detectar(self, img, consultas):
        textos = [f"a photo of a {c}" for c in consultas]
        entrada = self.proc(text=[textos], images=img, return_tensors="pt").to(self.dispositivo)
        saida = self.modelo(**entrada)
        # O OWLv2 completa a imagem até um quadrado (à direita/abaixo): o tamanho-alvo é o lado maior.
        lado = max(img.size)
        pos = getattr(self.proc, "post_process_grounded_object_detection", None) or \
            self.proc.post_process_object_detection
        r = pos(outputs=saida, threshold=LIMIAR_MINIMO, target_sizes=torch.tensor([[lado, lado]]))[0]
        caixas = r["boxes"].cpu()
        caixas[:, 0::2] = caixas[:, 0::2].clamp(0, img.size[0])
        caixas[:, 1::2] = caixas[:, 1::2].clamp(0, img.size[1])
        return caixas, r["scores"].cpu(), [consultas[int(i)] for i in r["labels"]]


class Sam3(Detector):
    """SAM 3 com prompt de texto (conceito): usa as caixas das instâncias encontradas."""

    def __init__(self, nome, dispositivo):
        from transformers import Sam3Model, Sam3Processor
        super().__init__(nome, dispositivo)
        self.proc = Sam3Processor.from_pretrained(MODELOS[nome])
        self.modelo = Sam3Model.from_pretrained(MODELOS[nome]).to(dispositivo).eval()

    @torch.inference_mode()
    def detectar(self, img, consultas):
        caixas, scores, rotulos = [], [], []
        for c in consultas:
            entrada = self.proc(images=img, text=c, return_tensors="pt").to(self.dispositivo)
            saida = self.modelo(**entrada)
            r = self.proc.post_process_instance_segmentation(
                saida, threshold=LIMIAR_MINIMO, mask_threshold=0.5,
                target_sizes=entrada.get("original_sizes").tolist(),
            )[0]
            caixas.append(r["boxes"].cpu())
            scores.append(r["scores"].cpu())
            rotulos += [c] * len(r["scores"])
        return torch.cat(caixas), torch.cat(scores), rotulos


CLASSES = {"grounding-dino-base": GroundingDino, "owlv2-base": Owlv2, "owlv2-large": Owlv2, "sam3": Sam3}


def pos_processar(caixas, scores, rotulos):
    if len(scores) == 0:
        return caixas.reshape(0, 4), scores, []
    manter = nms(caixas.float(), scores.float(), NMS_IOU)[:MAX_CAIXAS]
    return caixas[manter], scores[manter], [rotulos[i] for i in manter.tolist()]


def rodar(amostra: pd.DataFrame, modelos: list[str], dispositivo: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    linhas, tempos = [], []
    for nome in modelos:
        det = CLASSES[nome](nome, dispositivo)
        # aquecimento: a primeira inferência inclui alocação de memória e compilação de kernels
        primeira = amostra.iloc[0]
        det.detectar(Image.open(primeira.arquivo).convert("RGB"), termos(primeira.classe, ESTRATEGIAS[-1]))
        for estrategia in ESTRATEGIAS:
            t_total = 0.0
            for r in tqdm(amostra.itertuples(), total=len(amostra), desc=f"{nome} / {estrategia}"):
                img = Image.open(r.arquivo).convert("RGB")
                if dispositivo == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                caixas, scores, rotulos = pos_processar(*det.detectar(img, termos(r.classe, estrategia)))
                if dispositivo == "cuda":
                    torch.cuda.synchronize()
                t_total += time.perf_counter() - t0
                for (x1, y1, x2, y2), s, rot in zip(caixas.tolist(), scores.tolist(), rotulos):
                    linhas.append({"photo_id": r.photo_id, "classe": r.classe, "modelo": nome,
                                   "estrategia": estrategia, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                                   "score": s, "termo": rot})
            tempos.append({"modelo": nome, "estrategia": estrategia, "segundos_por_imagem": t_total / len(amostra)})
        del det
        if dispositivo == "cuda":
            torch.cuda.empty_cache()
    return pd.DataFrame(linhas), pd.DataFrame(tempos)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--amostra", default="data/anotacao/gabarito/amostra.csv")
    p.add_argument("--modelos", nargs="+", default=["grounding-dino-base", "owlv2-base", "owlv2-large"],
                   choices=list(MODELOS))
    p.add_argument("--saida", default="data/anotacao/gabarito")
    args = p.parse_args(argv)
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    amostra = pd.read_csv(args.amostra)
    prev, tempos = rodar(amostra, args.modelos, dispositivo)
    saida = Path(args.saida)
    sufixo = "_".join(args.modelos) if args.modelos != p.get_default("modelos") else "todos"
    prev.to_parquet(saida / f"previsoes_{sufixo}.parquet", index=False)
    tempos.to_csv(saida / f"tempos_{sufixo}.csv", index=False)
    print(tempos.to_string(index=False))


if __name__ == "__main__":
    main()
