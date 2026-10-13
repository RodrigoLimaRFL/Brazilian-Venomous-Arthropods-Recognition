# Artrópodes Peçonhentos

Ferramenta de aprendizado de máquina para reconhecimento de artrópodes brasileiros
peçonhentos (SCC0287 - Mineração de Dados Não Estruturados).

Este repositório contém, por enquanto, a etapa de montagem do conjunto de dados a
partir de observações do [iNaturalist](https://www.inaturalist.org/), publicado no
Hugging Face em `RodrigoLimaRFL/artropodes-peconhentos-br` (privado).

## Instalação

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"   # Linux/macOS: .venv/bin/python
```

Para publicar no Hugging Face é preciso estar autenticado (`hf auth login`).

## Montagem do dataset

Toda a definição do dataset fica em [configs/dataset.yaml](configs/dataset.yaml):
táxons de cada classe, filtros, limites, fontes de fotos domésticas, proporções dos
splits e repositório de destino.

```bash
python -m artropodes.dataset.cli contar      # observações totais e domésticas por classe
python -m artropodes.dataset.cli tudo        # coletar -> baixar -> deduplicar -> dividir
python -m artropodes.dataset.cli publicar    # envia ao Hugging Face Hub
```

Cada etapa também pode ser executada separadamente (`coletar`, `baixar`,
`deduplicar`, `dividir`); as saídas intermediárias ficam em `data/metadados/` e as
imagens em `data/imagens/` (ambos fora do git). O download é retomável: imagens já
baixadas são puladas.

### Etapas

1. **Coleta** (`collect.py`): para cada classe, consulta a API do iNaturalist com
   `place_id=6878` (Brasil), `quality_grade=research` e licenças CC0/CC-BY/CC-BY-NC.
   Usa só a primeira foto de cada observação, e só se a licença *da foto* for aberta.
   Inclui todas as observações domésticas e sorteia (semente fixa) até o limite de
   observações não domésticas da classe (2000; 5000 para "outro"). A classe "outro" é
   amostrada entre os artrópodes do Brasil que não atendem aos filtros de nenhuma
   outra classe, sorteando ids entre o menor e o maior e pegando as 5 observações
   seguintes a cada sorteio (o `order_by=random` da API devolve sempre a mesma
   página, em cache). Ordem, família, gênero e espécie vêm dos ancestrais do
   táxon.
2. **Download** (`download.py`): fotos no tamanho `large` (lado maior até 1024 px),
   com limite de banda (4 GB/h; o iNaturalist pede < 5 GB/h).
3. **Deduplicação** (`dedup.py`): candidatos por pHash (distância de Hamming <= 4),
   confirmados por correlação >= 0,95 entre as imagens reduzidas a 64x64 (o pHash sozinho
   confunde fotos diferentes de animais pequenos sobre fundo liso). Em cada grupo
   de duplicatas fica uma imagem (preferindo a doméstica); grupos com classes
   diferentes são descartados por terem rótulo ambíguo.
4. **Divisão** (`split.py`), sempre por observador:
   - `test_casa`: todas as fotos domésticas (projetos de "casa"/"quintal" do
     iNaturalist e campos de observação do tipo "indoors"). Os observadores dessas
     fotos ficam só nesse split; suas fotos não domésticas são descartadas.
   - `train` / `validation` / `test`: demais fotos, 70/15/15, estratificadas por classe.
5. **Publicação** (`publish.py`): `DatasetDict` com a imagem e os metadados (rótulos
   hierárquicos, licença, atribuição, observador, fontes domésticas etc.) e cartão do
   dataset.

## Gráficos do draft

```bash
python scripts/graficos_dataset.py   # gera latex/images/*.pdf a partir de data/metadados/final.parquet
```

Usa a fonte Latin Modern (a mesma do documento LaTeX), lida da instalação do TeX.

## Classes

| Grupo | Alvos (peçonhentos) | Distratores |
|---|---|---|
| Aranhas | *Loxosceles*, *Phoneutria*, *Latrodectus* | Pholcidae, Lycosidae |
| Escorpiões | *Tityus* | *Bothriurus* |
| Lagartas | *Lonomia* (somente larvas anotadas) | larvas de Lepidoptera exceto Saturniidae, Megalopygidae e Limacodidae |
| Lacraias | *Scolopendra* | Diplopoda |
| Himenópteros | abelhas (Apidae exceto Meliponini), vespas (Vespidae), formigas (Formicidae) | Syrphidae, Meliponini |
| Outro | — | artrópodes do Brasil fora das classes acima |

## Testes

```bash
.venv/Scripts/python -m pytest              # testes unitários
INAT_LIVE=1 .venv/Scripts/python -m pytest  # inclui teste contra a API real
```
