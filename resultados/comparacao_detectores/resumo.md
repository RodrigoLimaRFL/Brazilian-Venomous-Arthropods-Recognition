# Comparação de detectores zero-shot no gabarito

Gabarito: 200 imagens, 204 caixas (20 de grupo). Uma previsão é correta com IoU >= 0,5. Limiar escolhido pelo melhor F1 no próprio gabarito (estimativa otimista); IC 95% por bootstrap sobre imagens.

## Desempenho geral

| Modelo                | Termos                      | AP50 [IC 95%]      | AP75   | Limiar   | Precisão   | Recall   | F1 [IC 95%]        | IoU médio   | Top-1   | s/imagem   |
|:----------------------|:----------------------------|:-------------------|:-------|:---------|:-----------|:---------|:-------------------|:------------|:--------|:-----------|
| Grounding DINO (base) | termo da classe             | 92,9% [89,0; 96,5] | 84,2%  | 0,36     | 85,0%      | 91,7%    | 88,2% [83,2; 93,3] | 0,88        | 92,0%   | 0,70       |
| Grounding DINO (base) | termo da classe + genéricos | 90,2% [84,7; 95,6] | 81,4%  | 0,39     | 86,1%      | 88,2%    | 87,2% [82,0; 92,3] | 0,89        | 92,5%   | 0,63       |
| OWLv2 (base)          | termo da classe             | 86,0% [81,2; 90,7] | 66,3%  | 0,39     | 89,7%      | 80,9%    | 85,1% [80,3; 89,5] | 0,86        | 89,0%   | 0,23       |
| OWLv2 (base)          | termo da classe + genéricos | 86,9% [82,2; 91,6] | 67,3%  | 0,40     | 86,3%      | 83,3%    | 84,8% [80,0; 89,6] | 0,86        | 88,5%   | 0,26       |
| OWLv2 (large)         | termo da classe             | 88,6% [84,1; 92,7] | 66,6%  | 0,52     | 92,0%      | 78,9%    | 85,0% [80,5; 88,9] | 0,84        | 89,0%   | 1,42       |
| OWLv2 (large)         | termo da classe + genéricos | 88,7% [84,1; 92,8] | 67,5%  | 0,52     | 86,8%      | 80,9%    | 83,8% [78,9; 88,3] | 0,85        | 89,0%   | 1,59       |
| SAM 3                 | termo da classe             | 82,8% [76,2; 89,4] | 68,8%  | 0,63     | 82,8%      | 82,4%    | 82,6% [76,5; 87,8] | 0,87        | 91,0%   | 1,31       |
| SAM 3                 | termo da classe + genéricos | 88,5% [82,6; 93,8] | 74,6%  | 0,77     | 83,8%      | 88,7%    | 86,2% [80,8; 91,3] | 0,87        | 91,5%   | 4,87       |

Top-1: fração das imagens em que a caixa de maior confiança está correta.

## Recall por classe (melhor estratégia de cada modelo)

| Classe                  |   Caixas | Grounding DINO (base)   | OWLv2 (base)   | OWLv2 (large)   | SAM 3   |
|:------------------------|---------:|:------------------------|:---------------|:----------------|:--------|
| loxosceles              |       12 | 100%                    | 92%            | 100%            | 100%    |
| phoneutria              |       12 | 92%                     | 92%            | 83%             | 92%     |
| latrodectus             |       14 | 79%                     | 71%            | 71%             | 93%     |
| tityus                  |       12 | 100%                    | 100%           | 92%             | 100%    |
| lonomia                 |        8 | 100%                    | 50%            | 38%             | 88%     |
| scolopendra             |       12 | 100%                    | 100%           | 92%             | 100%    |
| abelhas                 |       12 | 83%                     | 83%            | 83%             | 83%     |
| vespas                  |       12 | 92%                     | 75%            | 75%             | 75%     |
| formigas                |       12 | 100%                    | 83%            | 83%             | 92%     |
| pholcidae               |       12 | 92%                     | 83%            | 67%             | 75%     |
| lycosidae               |       12 | 100%                    | 92%            | 100%            | 100%    |
| bothriurus              |       13 | 92%                     | 85%            | 85%             | 92%     |
| lagartas_nao_urticantes |       13 | 77%                     | 69%            | 62%             | 69%     |
| diplopoda               |       12 | 100%                    | 83%            | 92%             | 92%     |
| syrphidae               |       12 | 100%                    | 100%           | 100%            | 100%    |
| meliponini              |       12 | 67%                     | 58%            | 58%             | 67%     |
| outro                   |       12 | 92%                     | 92%            | 83%             | 92%     |

## Regra de aceitação automática

Imagem aceita se os dois modelos concordam em todas as caixas (IoU >= 0,8) com confiança >= limiar; correta se todas as caixas do gabarito foram encontradas e não há caixa a mais. Cobertura = fração das imagens aceitas sem revisão.

| Regra                                 | Acurácia mínima   | Limiar   | Cobertura   | Acurácia   |   Imagens aceitas |
|:--------------------------------------|:------------------|:---------|:------------|:-----------|------------------:|
| Grounding DINO (base) + OWLv2 (base)  | 95%               | 0,40     | 70,5%       | 95,7%      |               141 |
| Grounding DINO (base) + OWLv2 (base)  | 90%               | 0,40     | 70,5%       | 95,7%      |               141 |
| Grounding DINO (base) + OWLv2 (large) | 95%               | 0,45     | 68,0%       | 97,8%      |               136 |
| Grounding DINO (base) + OWLv2 (large) | 90%               | 0,45     | 68,0%       | 97,8%      |               136 |
| Grounding DINO (base) + SAM 3         | 95%               | 0,66     | 70,0%       | 98,6%      |               140 |
| Grounding DINO (base) + SAM 3         | 90%               | 0,66     | 70,0%       | 98,6%      |               140 |
| OWLv2 (base) + OWLv2 (large)          | 95%               | 0,45     | 73,0%       | 95,9%      |               146 |
| OWLv2 (base) + OWLv2 (large)          | 90%               | 0,45     | 73,0%       | 95,9%      |               146 |
| OWLv2 (base) + SAM 3                  | 95%               | 0,56     | 65,0%       | 96,2%      |               130 |
| OWLv2 (base) + SAM 3                  | 90%               | 0,56     | 65,0%       | 96,2%      |               130 |
| OWLv2 (large) + SAM 3                 | 95%               | 0,52     | 67,0%       | 97,0%      |               134 |
| OWLv2 (large) + SAM 3                 | 90%               | 0,52     | 67,0%       | 97,0%      |               134 |
| Grounding DINO (base) sozinho         | 95%               | 0,65     | 81,0%       | 95,1%      |               162 |
| Grounding DINO (base) sozinho         | 90%               | 0,39     | 97,5%       | 90,3%      |               195 |
