---
license: agpl-3.0
library_name: ultralytics
pipeline_tag: object-detection
datasets:
- RodrigoLimaRFL/artropodes-peconhentos-br
tags:
- yolo11
- object-detection
- arthropods
- venomous-animals
---

# Detector de artrópodes (classe única)

Detector YOLO11 de uma única classe, `artropode`, usado como primeira etapa do sistema de
reconhecimento de artrópodes peçonhentos do Brasil: localiza o animal e gera o recorte que
vai para o classificador.

| Arquivo | Modelo | Uso |
|---|---|---|
| `yolo11m.pt` | YOLO11m | principal |
| `yolo11s.pt` | YOLO11s | alternativa leve |

## Treino

- Dados: splits train (17.819 imagens) e validation (4.061) de `RodrigoLimaRFL/artropodes-peconhentos-br`, com as caixas
  consolidadas da pré-anotação (Grounding DINO aceito com confiança >= 0,65, revisão manual,
  pseudo-rótulos do YOLO da rodada 1 e sugestões do Grounding DINO >= 0,36 nas imagens não
  revisadas). Erro estimado dos rótulos: cerca de 5 a 7% das imagens.
- Aglomerados densos (formigueiro, enxame) têm uma única caixa.
- 40 épocas, imagem 640, semente 0, pesos iniciais do COCO. YOLO11s com lote 16; YOLO11m
  retomado na época 15 com lote 8 (lote nominal de 64 mantido por acumulação de gradientes).
- As 200 imagens do gabarito (caixas desenhadas do zero) ficaram fora do treino e da validação.

## Resultados

AP com IoU 0,5 (AP50), 0,75 (AP75) e média de 0,5 a 0,95 (AP50-95), em %; precisão e recall
no limiar de melhor F1. O gabarito tem 200 imagens e 204 caixas; a validação usa os rótulos
consolidados (com o erro acima).

| Modelo | Referência | AP50 | AP75 | AP50-95 | Precisão | Recall | Limiar |
|---|---|---:|---:|---:|---:|---:|---:|
| yolo11s | gabarito | 87,9 | 77,0 | 67,4 | 92,4 | 83,8 | 0,68 |
| yolo11s | validação | 89,7 | 79,9 | 75,1 | 86,6 | 83,9 | 0,35 |
| yolo11m | gabarito | 88,0 | 78,4 | 68,0 | 89,2 | 85,3 | 0,49 |
| yolo11m | validação | 90,5 | 81,9 | 77,0 | 88,3 | 83,5 | 0,37 |
| grounding-dino-base | gabarito | 92,9 | 84,2 | 71,3 | 85,0 | 91,7 | 0,36 |

## Uso

```python
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

modelo = YOLO(hf_hub_download("RodrigoLimaRFL/artropodes-peconhentos-br-detector", "yolo11m.pt"))
caixas = modelo.predict("foto.jpg", conf=0.37)[0].boxes
```

## Anotações e artefatos intermediários (backup)

Cópia do que, no projeto, fica em `data/` (fora do git), para reproduzir o trabalho sem
refazer a anotação nem o processamento em GPU:

- `anotacoes/anotacao/`: caixas da pré-anotação e finais (`preanotacao/caixas_finais.parquet`,
  `imagens_finais.parquet`), gabarito de 200 imagens (`gabarito/`) e exports das revisões;
- `anotacoes/label-studio/`: exports JSON de todos os projetos do Label Studio e as tarefas
  importadas (o nome do anotador foi substituído por "anotador"; o banco local não é publicado);
- `intermediarios/classificador/`: checkpoint completo da época 10 (`ultimo.pt`), saídas e
  logits usados na avaliação, `combinacao.json`, `rejeicao.json` e vocabulário;
- `intermediarios/recortes/`: tabela dos recortes e embeddings do BioCLIP 2 original;
- `intermediarios/metadados/`: metadados da coleta, deduplicação e divisão;
- `intermediarios/yolo/`: rodada preliminar (r1, com pesos) e rodada final (previsões,
  conjuntos, logs e gráficos de treino; os pesos finais estão na raiz).

## Licença

Os pesos derivam do YOLO11 da Ultralytics e são distribuídos sob AGPL-3.0. Os dados de
treino vêm do iNaturalist e são majoritariamente CC-BY-NC-4.0: **use apenas para fins não
comerciais** e preserve a atribuição das imagens, armazenada nos metadados do dataset.
