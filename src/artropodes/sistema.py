"""Sistema completo de reconhecimento de artrópodes peçonhentos do Brasil, de uma foto à resposta.

Etapas, todas em uma chamada:
  1. detecção: YOLO11m localiza o artrópode; usa-se a maior caixa com confiança >= 0,37;
  2. recorte: a caixa com 10% de margem;
  3. classificação: BioCLIP 2 ajustado, com cabeças de grupo, classe e espécie (a espécie
     combina o modelo ajustado e o original, com alfa = 0,5);
  4. rejeição: "não identificado" se não houver detecção, se a classe for "outro" ou se o energy
     score passar do limiar. O limiar sai da `perda_maxima` (queda máxima aceita no recall médio
     das classes peçonhentas na validação; padrão 1 ponto percentual) ou é dado diretamente;
  5. risco: a tabela de consulta (Ministério da Saúde, 2024; FUNASA, 2001) é aplicada no fim.

Arquivo autocontido: é publicado junto com os pesos no Hugging Face.

    from sistema import Sistema
    s = Sistema.from_pretrained("RodrigoLimaRFL/artropodes-peconhentos-br-sistema")
    r = s("foto.jpg")                       # perda_maxima=0.01
    r = s(["a.jpg", "b.jpg"], perda_maxima=0.02)

    python sistema.py foto.jpg [--perda-maxima 0.01] [--modelo <repo ou pasta>]

Dependências: torch, torchvision, open_clip_torch, ultralytics, huggingface_hub, safetensors,
pyyaml, numpy, pillow. O BioCLIP 2 base (imageomics/bioclip-2) é baixado do repositório dele.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

REPO = "RodrigoLimaRFL/artropodes-peconhentos-br-sistema"
NAO_IDENTIFICADO = "nao_identificado"
CAMPOS_RISCO = ("importancia_saude", "risco", "primeiros_socorros", "tratamento", "fontes")


# ----------------------------------------------------------------------------- funções puras

def energia(logits: np.ndarray, temperatura: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, float) / temperatura
    m = z.max(axis=1, keepdims=True)
    return -temperatura * (m[:, 0] + np.log(np.exp(z - m).sum(axis=1)))


def limiar_por_perda(curva: list[tuple[float, float]], perda_maxima: float) -> float:
    """Menor limiar (o que mais rejeita) cuja queda do recall das peçonhentas na validação, em
    relação a não rejeitar nada, não passa de `perda_maxima`. `curva` = [(limiar, recall)]."""
    base = next(r for l, r in curva if np.isinf(l))
    return float(min(l for l, r in curva if r >= base - perda_maxima - 1e-12))


def maior_caixa(caixas: np.ndarray, scores: np.ndarray, limiar: float):
    """A caixa (x1, y1, x2, y2) de maior área entre as de confiança >= limiar, ou None."""
    ok = scores >= limiar
    if not ok.any():
        return None, None
    c, s = caixas[ok], scores[ok]
    i = int(np.argmax((c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1])))
    return c[i], float(s[i])


def com_margem(x1, y1, x2, y2, largura, altura, margem=0.10):
    mx, my = (x2 - x1) * margem, (y2 - y1) * margem
    return (max(0, int(x1 - mx)), max(0, int(y1 - my)), min(int(largura), int(round(x2 + mx))),
            min(int(altura), int(round(y2 + my))))


def resposta_risco(classe: str, tabela: dict) -> dict:
    """Informação de risco e primeiros socorros da classe (ou de "não identificado")."""
    base = {"aviso": tabela["aviso"], "primeiros_socorros_gerais": list(tabela["primeiros_socorros_gerais"])}
    if classe == NAO_IDENTIFICADO:
        return {**base, "nome": "Não identificado", "peconhento": None,
                **{c: None for c in CAMPOS_RISCO if c not in ("primeiros_socorros", "fontes")},
                "primeiros_socorros": [], "fontes": ["guia, p. 163-164"]}
    c = tabela["classes"][classe]
    return {**base, "nome": c["nome"], "peconhento": c["peconhento"], **{k: c[k] for k in CAMPOS_RISCO}}


# ----------------------------------------------------------------------------- sistema

class Sistema:
    def __init__(self, pasta: str | Path, dispositivo: str | None = None):
        import open_clip
        import torch
        import yaml
        from safetensors.torch import load_file
        from torchvision import transforms as T
        from ultralytics import YOLO

        pasta = Path(pasta)
        self.cfg = json.loads((pasta / "config.json").read_text(encoding="utf-8"))
        self.disp = dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
        self.detector = YOLO(str(pasta / self.cfg["detector"]["pesos"]))
        clip, _, pre = open_clip.create_model_and_transforms(self.cfg["classificador"]["base"])
        v = clip.visual.to(self.disp).eval()
        n = self.cfg["classificador"]["n_blocos"]
        self.v, self.corte = v, len(v.transformer.resblocks) - n
        # cauda original (do BioCLIP 2) e cauda ajustada: os primeiros blocos são compartilhados
        import copy
        self.cauda_orig = (v.transformer.resblocks[self.corte:], v.ln_post, v.proj)
        est = load_file(str(pasta / self.cfg["classificador"]["pesos"]), device=self.disp)
        blocos = copy.deepcopy(v.transformer.resblocks[self.corte:])
        _carregar_blocos(blocos, est, self.corte)
        ln = copy.deepcopy(v.ln_post)
        ln.load_state_dict({"weight": est["visual.ln_post.weight"], "bias": est["visual.ln_post.bias"]})
        self.cauda_ft = (blocos.eval(), ln.eval(), est["visual.proj"])
        self.grupo_w, self.grupo_b = est["grupo.weight"], est["grupo.bias"]
        self.classe_w, self.classe_b = est["classe.weight"], est["classe.bias"]
        self.texto = torch.nn.functional.normalize(est["texto"].float(), dim=-1)
        norm = [t for t in pre.transforms if isinstance(t, T.Normalize)][0]
        self.pre = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                              T.ToTensor(), norm])
        with open(pasta / self.cfg["rejeicao"]["curva"], encoding="utf-8") as f:
            self.curva = [(float(r["limiar"]), float(r["recall_peconhentas"])) for r in csv.DictReader(f)]
        self.risco = yaml.safe_load((pasta / self.cfg["risco"]).read_text(encoding="utf-8"))

    @classmethod
    def from_pretrained(cls, repo_ou_pasta: str = REPO, dispositivo: str | None = None, **kw) -> "Sistema":
        p = Path(repo_ou_pasta)
        if not p.is_dir():
            from huggingface_hub import snapshot_download

            p = Path(snapshot_download(repo_ou_pasta, **kw))
        return cls(p, dispositivo)

    def limiar(self, perda_maxima: float | None = None) -> float:
        return limiar_por_perda(self.curva, self.cfg["rejeicao"]["perda_maxima"] if perda_maxima is None
                                else perda_maxima)

    # -------------------------------------------------------------- etapas
    def detectar(self, imagens) -> list:
        d = self.cfg["detector"]
        res = self.detector.predict(imagens, conf=d["conf_nms"], iou=d["iou"], max_det=d["max_det"],
                                    imgsz=d["imgsz"], verbose=False)
        return [maior_caixa(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), d["limiar"]) for r in res]

    def classificar(self, recortes) -> dict:
        """Logits de grupo e de classe e pontuação de espécie (combinada) para uma lista de PIL."""
        import torch

        x = torch.stack([self.pre(r) for r in recortes]).to(self.disp)
        a = self.cfg["classificador"]["alfa_especie"]
        with torch.no_grad(), torch.autocast(self.disp, dtype=torch.float16, enabled=self.disp == "cuda"):
            h = self.v._embeds(x)
            for b in self.v.transformer.resblocks[:self.corte]:
                h = b(h)
            z_orig, z_ft = (self._cauda(h, *c) for c in (self.cauda_orig, self.cauda_ft))
        z_ft, z_orig = z_ft.float(), z_orig.float()
        g = z_ft @ self.grupo_w.float().T + self.grupo_b.float()
        c = z_ft @ self.classe_w.float().T + self.classe_b.float()
        nf, no = (torch.nn.functional.normalize(z, dim=-1) for z in (z_ft, z_orig))
        e = a * (nf @ self.texto.T) + (1 - a) * (no @ self.texto.T)
        return {k: t.cpu().numpy() for k, t in (("grupo", g), ("classe", c), ("especie", e))}

    @staticmethod
    def _cauda(h, blocos, ln_post, proj):
        for b in blocos:
            h = b(h)
        return ln_post(h)[:, 0] @ proj

    # -------------------------------------------------------------- tudo de uma vez
    def __call__(self, imagens, perda_maxima: float | None = None, limiar: float | None = None,
                 top_k: int = 5, lote: int = 16):
        """Uma resposta (dict) por imagem; aceita caminho, PIL.Image ou lista deles."""
        from PIL import Image

        unica = not isinstance(imagens, (list, tuple))
        imagens = [imagens] if unica else list(imagens)
        lim = self.limiar(perda_maxima) if limiar is None else float(limiar)
        cl, gr, esp = self.cfg["classes"], self.cfg["grupos"], self.cfg["especies"]
        saidas = []
        for i in range(0, len(imagens), lote):
            pil = [Image.open(im).convert("RGB") if isinstance(im, (str, Path)) else im.convert("RGB")
                   for im in imagens[i:i + lote]]
            caixas = self.detectar(pil)
            idx = [j for j, (c, _) in enumerate(caixas) if c is not None]
            rec = [pil[j].crop(com_margem(*caixas[j][0], *pil[j].size, margem=self.cfg["detector"]["margem"]))
                   for j in idx]
            out = self.classificar(rec) if rec else None
            pos = {j: k for k, j in enumerate(idx)}
            for j, (caixa, score) in enumerate(caixas):
                r = {"caixa": None if caixa is None else [float(v) for v in caixa], "confianca_deteccao": score,
                     "limiar_rejeicao": lim}
                if caixa is None:
                    r.update(classe=NAO_IDENTIFICADO, motivo="sem_deteccao", classe_prevista=None)
                else:
                    k = pos[j]
                    lc = out["classe"][k:k + 1]
                    p = np.exp(lc[0] - lc[0].max()); p /= p.sum()
                    ci, e = int(lc[0].argmax()), float(energia(lc, self.cfg["rejeicao"]["temperatura"])[0])
                    pg = out["grupo"][k]
                    top = np.argsort(-out["especie"][k])[:top_k]
                    motivo = "outro" if cl[ci] == "outro" else ("energia" if e > lim else None)
                    r.update(classe=NAO_IDENTIFICADO if motivo else cl[ci], motivo=motivo,
                             classe_prevista=cl[ci], confianca=float(p[ci]), energia=e,
                             grupo=gr[int(pg.argmax())],
                             especies=[{"especie": esp[t]["especie"], "classe": esp[t]["classe"],
                                        "pontuacao": float(out["especie"][k][t])} for t in top])
                r["risco"] = resposta_risco(r["classe"], self.risco)
                saidas.append(r)
        return saidas[0] if unica else saidas


def _carregar_blocos(blocos, est, corte):
    pref = "visual.transformer.resblocks."
    sd = {}
    for k, v in est.items():
        if k.startswith(pref):
            i, resto = k[len(pref):].split(".", 1)
            sd[f"{int(i) - corte}.{resto}"] = v
    blocos.load_state_dict(sd, strict=True)


def texto(r: dict) -> str:
    rs = r["risco"]
    cab = rs["nome"]
    if r.get("confianca") is not None and r["classe"] != NAO_IDENTIFICADO:
        cab += f" (confiança {r['confianca']:.0%})"
    linhas = [cab]
    if r["classe"] == NAO_IDENTIFICADO and r.get("motivo"):
        linhas.append({"sem_deteccao": "Nenhum artrópode detectado na imagem.",
                       "outro": "O animal não pertence a nenhuma das classes reconhecidas.",
                       "energia": "Confiança insuficiente para identificar o animal."}[r["motivo"]])
    if rs["peconhento"] is not None:
        linhas.append("Peçonhento." if rs["peconhento"] else "Não peçonhento.")
    if r["classe"] != NAO_IDENTIFICADO and r.get("especies"):
        linhas.append("Espécies mais prováveis: " + ", ".join(e["especie"] for e in r["especies"][:3]))
    for campo, titulo in (("importancia_saude", "Importância em saúde"), ("risco", "Risco"),
                          ("tratamento", "Tratamento no serviço de saúde")):
        if rs[campo]:
            linhas.append(f"{titulo}: {rs[campo]}")
    linhas.append("Primeiros socorros:")
    linhas += [f"  - {p}" for p in rs["primeiros_socorros"] + rs["primeiros_socorros_gerais"]]
    if rs["fontes"]:
        linhas.append("Fontes: " + "; ".join(rs["fontes"]))
    linhas.append(rs["aviso"])
    return "\n".join(linhas)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("imagens", nargs="+")
    p.add_argument("--modelo", default=REPO, help="repositório do Hugging Face ou pasta local")
    p.add_argument("--perda-maxima", type=float, default=None, help="padrão: 0.01 (1 ponto percentual)")
    p.add_argument("--limiar", type=float, default=None, help="limiar de energia (ignora --perda-maxima)")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    s = Sistema.from_pretrained(args.modelo)
    rs = s(args.imagens, perda_maxima=args.perda_maxima, limiar=args.limiar)
    for im, r in zip(args.imagens, rs):
        print(json.dumps(r, ensure_ascii=False, indent=1) if args.json else f"== {im}\n{texto(r)}\n")


if __name__ == "__main__":
    main()
