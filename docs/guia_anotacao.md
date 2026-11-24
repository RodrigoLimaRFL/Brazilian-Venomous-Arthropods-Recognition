# Guia de anotação das caixas delimitadoras

Uma única classe: **artrópode**. O objetivo é que o detector (YOLO) localize qualquer
artrópode na foto, para que o recorte seja classificado pelo BioCLIP 2.

## Montagem do projeto no Label Studio

1. Inicie o servidor com `scripts\label_studio.cmd` e abra http://localhost:8080.
2. Crie o projeto: em *Labeling Setup → Custom template → Code*, cole
   `configs/label_studio_caixas.xml`; em *Data Import*, envie
   `data/anotacao/gabarito/tarefas.json` (gerado por `python -m artropodes.anotacao.gabarito`).
3. Em *Settings → Cloud Storage → Add Source Storage*, adicione um armazenamento
   **Local files** com o caminho absoluto da pasta `data\imagens`. Sem isso, as imagens não
   carregam. **Não clique em "Sync Storage"**: isso importaria todas as imagens da pasta
   como tarefas.
4. Ao terminar, exporte em *Export → JSON* e salve como `data/anotacao/gabarito/export.json`.

## Revisão da pré-anotação

As imagens do dataset são pré-anotadas pelo Grounding DINO (base). As com uma caixa de
confiança ≥ 0,65 são aceitas automaticamente; as demais vão para revisão
(`python -m artropodes.anotacao.preanotacao revisao` gera
`data/anotacao/preanotacao/tarefas_revisao.json`).

1. Crie um **projeto novo** com a mesma configuração e o mesmo armazenamento local dos passos
   acima, e importe `tarefas_revisao.json`.
2. Em cada tarefa, as caixas sugeridas pelo detector (confiança ≥ 0,36) já aparecem
   desenhadas. Corrija, apague ou acrescente caixas seguindo as regras abaixo, marque
   **grupo** quando for o caso e clique em **Submit**. Uma tarefa enviada sem caixas significa
   "nenhum artrópode visível".
3. Exporte em *Export → JSON* para `data/anotacao/preanotacao/export_revisao.json` e rode
   `python -m artropodes.anotacao.preanotacao consolidar`. A revisão pode ser feita em
   partes: a consolidação usa o que já foi enviado e mantém o resto como pendente.

As imagens aceitas automaticamente não recebem a marcação de grupo. Por isso a marcação
não entra no cálculo dos erros (`artropodes.anotacao.metricas.USAR_GRUPO = False`): a
caixa de grupo conta como uma caixa comum, igual em imagens revisadas e aceitas.

### Revisão em etapas: teste primeiro, depois a pseudo-rotulagem com YOLO

A revisão manual completa só é feita nos conjuntos de teste. Para train/validation, um YOLO
treinado com as caixas aceitas funciona como segundo detector (rodada 1, módulo
`artropodes.anotacao.pseudorotulos`) e só o que ele não aceitar volta para a revisão.

1. Tarefas de teste ainda não revisadas (pula o que já está nos exports):
   `python -m artropodes.anotacao.preanotacao tarefas --splits test test_casa --export-revisao <exports...> --saida data/anotacao/preanotacao/tarefas_revisao_teste.json`.
   Importe num projeto novo, com a mesma configuração e o mesmo armazenamento local.
2. Pseudo-rotulagem (`montar`, `treinar`, `prever`, `calibrar`; veja o cabeçalho do módulo).
   A etapa `calibrar` gera `tarefas_auditoria_r1.json` (cerca de 10 imagens por classe
   aceitas pelo YOLO, para conferir) e `tarefas_revisao_treino_r2.json` (o que a regra não
   aceitou, com as sugestões do detector de maior AP50 no gabarito; na rodada 1, o
   Grounding DINO). Importe cada arquivo num projeto novo, como no passo 1, e ative as
   predições com o `model_version` que aparece nas tarefas.
3. Consolidação, com todos os exports em ordem cronológica:
   `python -m artropodes.anotacao.preanotacao consolidar --export-revisao <export1> <export2> ... --pseudo data/anotacao/preanotacao/pseudo_r1.parquet --sugestoes-em train validation`.
   Com `--sugestoes-em`, as imagens desses conjuntos que não foram revisadas nem aceitas
   pelo YOLO ficam com as sugestões do Grounding DINO (confiança >= 0,36) como rótulo
   (situação `sugestao_gdino`); a imagem sem sugestão fica sem caixas. Na rodada 1 foi
   usado em train e validation (1.944 imagens), sem revisar a fila r2. Saídas:
   `imagens_finais.parquet`, `caixas_finais.parquet` e `resultados/consolidacao/resumo.csv`.

## O que marcar

- **Todos os artrópodes visíveis**, não apenas o da observação (ex.: a presa da aranha,
  um segundo inseto ao fundo).
- Marque um artrópode **parcialmente visível** se for possível reconhecê-lo como artrópode.
- Animais **mortos** ou em coleção também são marcados.
- Se não houver nenhum artrópode visível (só ninho, teia, dano na planta, exúvia), envie a
  tarefa **sem caixas**.

## Indivíduo ou grupo

- Até cerca de **5 indivíduos separados**: uma caixa para cada um.
- **Aglomerado denso** (formigueiro, enxame, fila de formigas, larvas amontoadas), em que os
  indivíduos se sobrepõem ou são numerosos demais para marcar um a um: **uma caixa** em
  volta do aglomerado, marcada como **grupo** (tecla `g` com a caixa selecionada).
- Indivíduos isolados fora do aglomerado continuam com caixas próprias.

## Como desenhar a caixa

- Justa ao animal, sem margem.
- **Inclui** pernas, pinças, ferrão/cauda (escorpiões) e cerdas/pelos (lagartas).
- **Não inclui** antenas, fios de teia, sombra nem reflexo.

## Atalhos

- `1`: desenhar caixa "artrópode"
- `g`: marcar/desmarcar a caixa selecionada como grupo
- `Ctrl+Enter`: enviar a tarefa
