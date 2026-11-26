"""Ajuste fino do BioCLIP 2 com cabeças hierárquicas (grupo, classe e espécie).

Configuração (aprovada pelo autor; o draft não define estes detalhes):
  - base: codificador de imagem do BioCLIP 2 (ViT-L/14); só os últimos N_BLOCOS blocos,
    o ln_post e a projeção são ajustados, o resto fica congelado (a GPU tem 8 GB);
  - cabeças lineares de grupo (6) e classe (17) sobre o embedding projetado;
  - cabeça de espécie: similaridade de cosseno do embedding com os embeddings de texto
    (fixos) dos nomes científicos das espécies das classes-alvo, inclusive as sem exemplo
    de treino; perda só nas imagens das classes-alvo com espécie;
  - perda de grupo e de classe pesada pelo inverso da raiz da frequência no treino;
  - escolha da época pelo recall médio das classes peçonhentas na validação.

Treino em train, seleção em validation; test e test_casa ficam para a avaliação final.

    python -m artropodes.classificacao.treino treinar     # .venv-det (GPU)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from artropodes.classificacao.zero_shot import MODELO, PASTA, especies_alvo

DESTINO = Path("data/classificador")
RESULTADOS = Path("resultados/classificador")
N_BLOCOS = 4
EPOCAS = 10
LOTE = 32
LR_BASE, LR_CABECAS = 1e-5, 1e-3


# ----------------------------------------------------------------------------- rótulos

def rotulos(rec: pd.DataFrame) -> dict:
    """Vocabulários e rótulos inteiros. Espécie = -1 quando não entra na perda de espécie
    (classe "outro" ou sem espécie)."""
    esp = especies_alvo(rec)  # mesma ordem dos embeddings de texto (zero_shot.embeddings)
    rec = rec[rec["recorte"].notna() & rec["split"].isin(["train", "validation"])].reset_index(drop=True)
    grupos = sorted(rec["grupo"].unique())
    classes = sorted(rec["classe"].unique())
    especies = list(esp["especie"])
    idx_esp = {e: i for i, e in enumerate(especies)}
    alvo = (rec["classe"] != "outro") & rec["especie"].notna()
    y_esp = np.where(alvo, rec["especie"].map(idx_esp).fillna(-1), -1).astype(int)
    pec = rec.groupby("classe")["peconhento"].first()
    return {"tabela": rec, "grupos": grupos, "classes": classes, "especies": especies, "esp": esp,
            "y_grupo": rec["grupo"].map({g: i for i, g in enumerate(grupos)}).to_numpy(),
            "y_classe": rec["classe"].map({c: i for i, c in enumerate(classes)}).to_numpy(),
            "y_especie": y_esp, "peconhentas": [i for i, c in enumerate(classes) if bool(pec[c])]}


def pesos_inv_raiz(y: np.ndarray, n: int) -> np.ndarray:
    """Peso por classe proporcional a 1/sqrt(frequência), com média 1 sobre as amostras."""
    cont = np.bincount(y, minlength=n).astype(float)
    w = np.where(cont > 0, 1 / np.sqrt(np.maximum(cont, 1)), 0.0)
    return w / (w[y].mean())


def metricas(y_classe, p_classe, y_grupo, p_grupo, y_esp, top5_esp, classes, peconhentas) -> dict:
    """Acurácias, recall por classe, recall médio (todas e peçonhentas) e top-1/top-5 de espécie."""
    y_classe, p_classe = np.asarray(y_classe), np.asarray(p_classe)
    rec = {c: float((p_classe[y_classe == i] == i).mean()) if (y_classe == i).any() else float("nan")
           for i, c in enumerate(classes)}
    tem = np.asarray(y_esp) >= 0
    t5 = np.asarray(top5_esp)[tem]
    ye = np.asarray(y_esp)[tem]
    return {"acc_classe": float((p_classe == y_classe).mean()),
            "recall_medio": float(np.nanmean(list(rec.values()))),
            "recall_peconhentas": float(np.nanmean([rec[classes[i]] for i in peconhentas])),
            "acc_grupo": float((np.asarray(p_grupo) == np.asarray(y_grupo)).mean()),
            "especie_top1": float((t5[:, 0] == ye).mean()) if len(ye) else float("nan"),
            "especie_top5": float((t5 == ye[:, None]).any(axis=1).mean()) if len(ye) else float("nan"),
            **{f"recall_{c}": v for c, v in rec.items()}}


# ----------------------------------------------------------------------------- modelo

def construir(n_grupos: int, n_classes: int, texto_especies, dispositivo: str):
    import open_clip
    import torch
    from torch import nn

    clip, _, pre_val = open_clip.create_model_and_transforms(MODELO)
    visual = clip.visual
    for p in visual.parameters():
        p.requires_grad = False
    treinaveis = list(visual.transformer.resblocks[-N_BLOCOS:]) + [visual.ln_post]
    for mod in treinaveis:
        for p in mod.parameters():
            p.requires_grad = True
    visual.proj.requires_grad = True

    class Classificador(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = visual
            d = visual.output_dim
            self.grupo = nn.Linear(d, n_grupos)
            self.classe = nn.Linear(d, n_classes)
            self.register_buffer("texto", torch.as_tensor(np.asarray(texto_especies, dtype=np.float32)))
            self.escala = nn.Parameter(clip.logit_scale.detach().clone())

        def forward(self, x):
            z = self.visual(x)
            zn = nn.functional.normalize(z, dim=-1)
            return self.grupo(z), self.classe(z), self.escala.exp().clamp(max=100) * zn @ self.texto.T

    modelo = Classificador().to(dispositivo)
    return modelo, pre_val


def transformacoes(pre_val):
    from torchvision import transforms as T

    norm = [t for t in pre_val.transforms if isinstance(t, T.Normalize)][0]
    treino = T.Compose([T.RandomResizedCrop(224, scale=(0.7, 1.0), interpolation=T.InterpolationMode.BICUBIC),
                        T.RandomHorizontalFlip(), T.ToTensor(), norm])
    val = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(), norm])
    return treino, val


class Recortes:
    def __init__(self, caminhos, y_grupo, y_classe, y_esp, transf):
        self.c, self.yg, self.yc, self.ye, self.t = list(caminhos), y_grupo, y_classe, y_esp, transf

    def __len__(self):
        return len(self.c)

    def __getitem__(self, i):
        from PIL import Image

        with Image.open(self.c[i]) as im:
            x = self.t(im.convert("RGB"))
        return x, int(self.yg[i]), int(self.yc[i]), int(self.ye[i])


def prever(modelo, carregador, dispositivo):
    import torch

    modelo.eval()
    lg, lc, t5 = [], [], []
    with torch.no_grad(), torch.autocast(dispositivo, dtype=torch.float16):
        for x, *_ in carregador:
            g, c, e = modelo(x.to(dispositivo, non_blocking=True))
            lg.append(g.float().cpu()); lc.append(c.float().cpu())
            t5.append(e.float().topk(5, dim=1).indices.cpu())
    return torch.cat(lg).numpy(), torch.cat(lc).numpy(), torch.cat(t5).numpy()


def treinar(epocas: int = EPOCAS, lote: int = LOTE, workers: int = 4, seed: int = 0) -> None:
    import torch
    from torch.utils.data import DataLoader

    torch.manual_seed(seed); np.random.seed(seed)
    disp = "cuda"
    rec = pd.read_parquet(PASTA / "recortes.parquet")
    r = rotulos(rec)
    tab = r["tabela"]
    z = np.load(PASTA / "embeddings_bioclip2.npz", allow_pickle=True)
    assert list(z["especie"]) == r["especies"], "espécies do npz e da tabela diferentes"
    modelo, pre_val = construir(len(r["grupos"]), len(r["classes"]), z["texto"].astype(np.float32), disp)
    t_treino, t_val = transformacoes(pre_val)
    tr, va = (tab["split"] == "train").to_numpy(), (tab["split"] == "validation").to_numpy()
    ds = lambda m, t: Recortes(tab.loc[m, "recorte"], r["y_grupo"][m], r["y_classe"][m], r["y_especie"][m], t)  # noqa: E731
    dl_tr = DataLoader(ds(tr, t_treino), batch_size=lote, shuffle=True, num_workers=workers, pin_memory=True,
                       drop_last=True, persistent_workers=True)
    dl_va = DataLoader(ds(va, t_val), batch_size=64, num_workers=workers, pin_memory=True, persistent_workers=True)

    wg = torch.tensor(pesos_inv_raiz(r["y_grupo"][tr], len(r["grupos"])), dtype=torch.float32, device=disp)
    wc = torch.tensor(pesos_inv_raiz(r["y_classe"][tr], len(r["classes"])), dtype=torch.float32, device=disp)
    ce_g = torch.nn.CrossEntropyLoss(weight=wg)
    ce_c = torch.nn.CrossEntropyLoss(weight=wc)
    ce_e = torch.nn.CrossEntropyLoss(ignore_index=-1)
    base = [p for p in modelo.visual.parameters() if p.requires_grad]
    cabecas = list(modelo.grupo.parameters()) + list(modelo.classe.parameters()) + [modelo.escala]
    opt = torch.optim.AdamW([{"params": base, "lr": LR_BASE}, {"params": cabecas, "lr": LR_CABECAS}],
                            weight_decay=0.05)
    passos = epocas * len(dl_tr)
    aquec = len(dl_tr) // 2
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / aquec if s < aquec else 0.5 * (1 + math.cos(math.pi * (s - aquec) / (passos - aquec))))
    scaler = torch.amp.GradScaler()

    DESTINO.mkdir(parents=True, exist_ok=True)
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    historico, melhor = [], -1.0
    for ep in range(1, epocas + 1):
        modelo.train()
        t0, soma, n = time.time(), 0.0, 0
        for i, (x, yg, yc, ye) in enumerate(dl_tr):
            x, yg, yc, ye = (v.to(disp, non_blocking=True) for v in (x, yg, yc, ye))
            with torch.autocast(disp, dtype=torch.float16):
                g, c, e = modelo(x)
                perda = ce_g(g.float(), yg) + ce_c(c.float(), yc)
                if (ye >= 0).any():
                    perda = perda + ce_e(e.float(), ye)
            opt.zero_grad(set_to_none=True)
            scaler.scale(perda).backward()
            scaler.step(opt); scaler.update(); sched.step()
            soma, n = soma + perda.item() * len(x), n + len(x)
            if i % 100 == 0:
                print(f"época {ep} lote {i}/{len(dl_tr)} perda {soma / n:.4f}", flush=True)
        lg, lc, t5 = prever(modelo, dl_va, disp)
        m = metricas(r["y_classe"][va], lc.argmax(1), r["y_grupo"][va], lg.argmax(1), r["y_especie"][va], t5,
                     r["classes"], r["peconhentas"])
        m.update({"epoca": ep, "perda_treino": soma / n, "segundos": time.time() - t0})
        historico.append(m)
        pd.DataFrame(historico).to_csv(RESULTADOS / "historico_treino.csv", index=False)
        print({k: round(v, 4) for k, v in m.items() if not k.startswith("recall_") or k == "recall_peconhentas"},
              flush=True)
        estado = {k: v for k, v in modelo.state_dict().items()
                  if not k.startswith("visual.") or any(k.startswith(f"visual.{p}") for p in _treinaveis(modelo))}
        torch.save({"estado": estado, "epoca": ep}, DESTINO / "ultimo.pt")
        if m["recall_peconhentas"] > melhor:
            melhor = m["recall_peconhentas"]
            torch.save({"estado": estado, "epoca": ep, "metricas": m}, DESTINO / "melhor.pt")
            np.savez_compressed(DESTINO / "logits_validacao.npz", photo_id=tab.loc[va, "photo_id"].to_numpy(),
                                grupo=lg, classe=lc, top5_especie=t5)
    (DESTINO / "vocabulario.json").write_text(json.dumps(
        {"grupos": r["grupos"], "classes": r["classes"], "especies": r["especies"], "n_blocos": N_BLOCOS},
        ensure_ascii=False), encoding="utf-8")


def _treinaveis(modelo) -> list[str]:
    n = len(modelo.visual.transformer.resblocks)
    return [f"transformer.resblocks.{i}." for i in range(n - N_BLOCOS, n)] + ["ln_post.", "proj"]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("etapa", choices=["treinar"])
    p.add_argument("--epocas", type=int, default=EPOCAS)
    p.add_argument("--lote", type=int, default=LOTE)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args(argv)
    treinar(args.epocas, args.lote, args.workers)


if __name__ == "__main__":
    main()
