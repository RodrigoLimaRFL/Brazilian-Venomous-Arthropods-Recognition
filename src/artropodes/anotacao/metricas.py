"""Métricas para comparar caixas previstas com o gabarito (detecção de classe única).

Convenções:
- Caixas em pixels, formato (x1, y1, x2, y2).
- Uma previsão é verdadeira se casar (IoU >= `iou_min`) com uma caixa do gabarito ainda
  livre; o casamento é guloso, da maior para a menor confiança (como no COCO/VOC).
- A marcação "grupo" NÃO entra no cálculo dos erros (USAR_GRUPO = False): a caixa de
  grupo vale como uma caixa comum. Motivo: só as imagens revisadas à mão têm essa
  marcação (as aceitas automaticamente não têm), e tratá-la de forma especial avaliaria
  os dois tipos de imagem por critérios diferentes. Com usar_grupo=True, a caixa de grupo
  funciona como região de multidão: previsões não casadas que estejam majoritariamente
  dentro dela (indivíduos do aglomerado) são ignoradas, sem contar como falso positivo.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COLS = ["x1", "y1", "x2", "y2"]
FRACAO_DENTRO_GRUPO = 0.8
USAR_GRUPO = False


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matriz de IoU entre as caixas de `a` (n x 4) e `b` (m x 4)."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    uniao = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, uniao, out=np.zeros_like(inter), where=uniao > 0)


def _fracao_dentro(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fração da área de cada caixa de `a` que está dentro de cada caixa de `b`."""
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    return np.divide(inter, area_a[:, None], out=np.zeros_like(inter), where=area_a[:, None] > 0)


def casar_imagem(pred: pd.DataFrame, gold: pd.DataFrame, iou_min: float = 0.5,
                 usar_grupo: bool | None = None) -> pd.DataFrame:
    """Classifica as previsões de UMA imagem: coluna `status` (tp/fp/ignorada), `iou` do
    casamento e `gold_idx` (índice da caixa do gabarito casada). "ignorada" só ocorre com
    `usar_grupo` (padrão: USAR_GRUPO)."""
    usar_grupo = USAR_GRUPO if usar_grupo is None else usar_grupo
    pred = pred.sort_values("score", ascending=False).copy()
    pred["status"], pred["iou"], pred["gold_idx"] = "fp", 0.0, -1
    if pred.empty or gold.empty:
        return pred
    g = gold[COLS].to_numpy(float)
    grupo = gold["grupo"].to_numpy(bool) if usar_grupo and "grupo" in gold else np.zeros(len(gold), bool)
    m = iou(pred[COLS].to_numpy(float), g)
    livre = np.ones(len(gold), bool)
    status, ious, idxs = [], [], []
    for i in range(len(pred)):
        cand = np.where(livre, m[i], -1)
        j = int(np.argmax(cand))
        if cand[j] >= iou_min:
            livre[j] = False
            status.append("tp"); ious.append(float(m[i, j])); idxs.append(j)
        else:
            status.append("fp"); ious.append(float(m[i].max())); idxs.append(-1)
    pred["status"], pred["iou"], pred["gold_idx"] = status, ious, idxs
    if grupo.any():
        dentro = _fracao_dentro(pred[COLS].to_numpy(float), g[grupo]).max(axis=1)
        pred.loc[(pred["status"] == "fp").to_numpy() & (dentro >= FRACAO_DENTRO_GRUPO), "status"] = "ignorada"
    return pred


def casar(pred: pd.DataFrame, gold: pd.DataFrame, iou_min: float = 0.5) -> pd.DataFrame:
    """Casa previsões e gabarito em todas as imagens (chave `photo_id`)."""
    partes = []
    gold_por_img = dict(tuple(gold.groupby("photo_id")))
    vazio = gold.iloc[0:0]
    for pid, p in pred.groupby("photo_id"):
        partes.append(casar_imagem(p, gold_por_img.get(pid, vazio).reset_index(drop=True), iou_min))
    return pd.concat(partes, ignore_index=True) if partes else pred.assign(status=[], iou=[], gold_idx=[])


def precisao_recall(casadas: pd.DataFrame, n_gold: int) -> pd.DataFrame:
    """Curva precisão x recall ordenando as previsões por confiança."""
    c = casadas[casadas["status"] != "ignorada"].sort_values("score", ascending=False)
    tp = (c["status"] == "tp").to_numpy().cumsum()
    fp = (c["status"] == "fp").to_numpy().cumsum()
    return pd.DataFrame({
        "score": c["score"].to_numpy(),
        "precisao": tp / np.maximum(tp + fp, 1),
        "recall": tp / max(n_gold, 1),
    })


def average_precision(curva: pd.DataFrame) -> float:
    """AP com interpolação em todos os pontos (VOC 2010+/COCO sem amostragem de recall)."""
    if curva.empty:
        return 0.0
    r = np.concatenate([[0.0], curva["recall"].to_numpy(), [curva["recall"].iloc[-1]]])
    p = np.concatenate([[1.0], curva["precisao"].to_numpy(), [0.0]])
    p = np.maximum.accumulate(p[::-1])[::-1]
    return float(np.sum((r[1:] - r[:-1]) * p[1:]))


def no_limiar(casadas: pd.DataFrame, n_gold: int, limiar: float) -> dict:
    c = casadas[(casadas["score"] >= limiar) & (casadas["status"] != "ignorada")]
    tp, fp = int((c["status"] == "tp").sum()), int((c["status"] == "fp").sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / n_gold if n_gold else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    iou_medio = float(c.loc[c["status"] == "tp", "iou"].mean()) if tp else float("nan")
    return {"limiar": limiar, "tp": tp, "fp": fp, "precisao": p, "recall": r, "f1": f1, "iou_medio": iou_medio}


def melhor_limiar(casadas: pd.DataFrame, n_gold: int, limiares=None) -> dict:
    """Limiar de confiança que maximiza o F1."""
    if limiares is None:
        limiares = np.round(np.arange(0.05, 0.96, 0.01), 2)
    resultados = [no_limiar(casadas, n_gold, float(t)) for t in limiares]
    return max(resultados, key=lambda d: (d["f1"], -d["limiar"]))


def acerto_top1(pred: pd.DataFrame, gold: pd.DataFrame, iou_min: float = 0.5) -> float:
    """Fração das imagens em que a caixa de maior confiança casa com alguma do gabarito
    (ou seja, o recorte principal estaria correto)."""
    acertos = []
    gold_por_img = dict(tuple(gold.groupby("photo_id")))
    for pid, g in gold_por_img.items():
        p = pred[pred["photo_id"] == pid]
        if p.empty:
            acertos.append(False)
            continue
        top = p.loc[[p["score"].idxmax()], COLS].to_numpy(float)
        acertos.append(bool(iou(top, g[COLS].to_numpy(float)).max() >= iou_min))
    return float(np.mean(acertos)) if acertos else 0.0


def imagem_correta(pred: pd.DataFrame, gold: pd.DataFrame, iou_min: float = 0.5) -> bool:
    """O conjunto de caixas de uma imagem está correto: toda caixa do gabarito foi
    encontrada e nenhuma previsão é falso positivo."""
    c = casar_imagem(pred, gold.reset_index(drop=True), iou_min)
    encontradas = set(c.loc[c["status"] == "tp", "gold_idx"])
    return len(encontradas) == len(gold) and not (c["status"] == "fp").any()


def concordancia(pred_a: pd.DataFrame, pred_b: pd.DataFrame, iou_acordo: float = 0.8) -> pd.DataFrame | None:
    """Caixas em que dois modelos concordam numa imagem: casamento um-a-um com IoU >=
    `iou_acordo`. Devolve as caixas do modelo A (com o menor dos dois scores) se TODAS as
    caixas dos dois modelos casarem; senão None (a imagem não é aceita automaticamente)."""
    if pred_a.empty or pred_b.empty or len(pred_a) != len(pred_b):
        return None
    m = iou(pred_a[COLS].to_numpy(float), pred_b[COLS].to_numpy(float))
    usados, scores = set(), []
    for i in np.argsort(-m.max(axis=1)):
        j = int(np.argmax(np.where([k in usados for k in range(m.shape[1])], -1, m[i])))
        if m[i, j] < iou_acordo or j in usados:
            return None
        usados.add(j)
        scores.append((i, min(pred_a.iloc[i]["score"], pred_b.iloc[j]["score"])))
    out = pred_a.copy()
    out["score"] = [s for _, s in sorted(scores)]
    return out


def bootstrap_ic(valores_por_imagem: pd.DataFrame, estatistica, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """Intervalo de confiança de 95% por bootstrap sobre imagens."""
    rng = np.random.default_rng(seed)
    ids = valores_por_imagem["photo_id"].unique()
    amostras = []
    for _ in range(n):
        escolha = rng.choice(ids, size=len(ids), replace=True)
        amostras.append(estatistica(escolha))
    return float(np.percentile(amostras, 2.5)), float(np.percentile(amostras, 97.5))
