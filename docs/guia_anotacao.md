# Guia de anotação das caixas delimitadoras

Uma única classe: **artrópode**. O objetivo é que o detector (YOLO) localize qualquer
artrópode na foto, para que o recorte seja classificado pelo BioCLIP 2.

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
