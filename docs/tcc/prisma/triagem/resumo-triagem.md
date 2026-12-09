# Triagem por título e resumo (#43)

Registros novos triados: **1819** (os 594 já vistos na rodada 1 não foram retriados).

| Decisão | Registros | % |
|---|---|---|
| incluir | 117 | 6.4% |
| incerto | 225 | 12.4% |
| excluir | 1477 | 81.2% |

Seguem para leitura do texto completo: **342** (incluir + incerto), antes do corte temporal E10 (ver `e10-resumo.md` e `texto-completo.csv`).

## Motivos de exclusão

| Código | Motivo | Registros |
|---|---|---|
| E1 | compressão do modelo | 25 |
| E2 | compressão sem perdas | 3 |
| E3 | esteganografia, marca d'água, forense | 139 |
| E4 | projeto de codec sem classificador | 281 |
| E5 | deepfake sem ataque e sem codec | 185 |
| E6 | sem codec e sem compressão | 518 |
| E7 | backdoor ou envenenamento | 18 |
| E8 | sem resumo, título insuficiente | 23 |
| E9 | fora do tema | 285 |

## Questões de pesquisa (incluir + incerto; um registro pode marcar várias)

| QP | Registros |
|---|---|
| QP1 | 36 |
| QP2 | 62 |
| QP3 | 82 |
| QP4 | 102 |
| QP5 | 159 |

## Por lote

| Lote | incluir | incerto | excluir |
|---|---|---|---|
| 1 | 12 | 20 | 196 |
| 2 | 16 | 36 | 176 |
| 3 | 26 | 30 | 172 |
| 4 | 2 | 24 | 202 |
| 5 | 7 | 19 | 202 |
| 6 | 17 | 38 | 173 |
| 7 | 16 | 23 | 189 |
| 8 | 21 | 35 | 167 |

## Procedimento

- Triagem feita por 8 agentes (Claude Sonnet) em paralelo, um lote de ~228 registros cada, seguindo `criterios.md`. Resumos truncados em 1.800 caracteres.
- Dupla checagem: amostra aleatória de 364 registros (20%, `random.seed(43)`) em `dupla-checagem.csv`, sem as decisões dos agentes. O autor preenche às cegas; a concordância (kappa de Cohen) é calculada depois.
- Incidente: os agentes compartilharam um script auxiliar no diretório temporário e algumas linhas foram gravadas no lote errado. `consolidar.py` mantém em cada lote só os rids do próprio lote; a conferência final achou os 1.819 rids, cada um uma única vez.
