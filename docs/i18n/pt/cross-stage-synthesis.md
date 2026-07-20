# Síntese transversal das etapas — `controlled-v1` (Etapas 1–3)

> Tradução do documento canônico em inglês:
> [`docs/cross-stage-synthesis.md`](../../cross-stage-synthesis.md).

Este documento amarra as três etapas experimentais numa narrativa única:
estabilidade de seed/ordem (Etapa 1), a matriz de compressão (Etapa 2) e a robustez
adversarial (Etapa 3). É o **eixo das etapas** da consolidação; o **eixo das bases**
(Animals-10 vs Imagenette) está em
[`cross-dataset-comparison.md`](cross-dataset-comparison.md). Juntos respondem à
questão da Etapa 4: *quais resultados de imagens generalizam e quais servem de
hipótese para outras mídias?*

Todos os números derivam dos CSVs consolidados (`cnn/tabela_resultados.csv`,
`cnn/out_imagenette/tabela_resultados.csv` e os CSVs adversariais) e são
reprodutíveis. A acurácia é `test/best`, média sobre as 5 ordens de dados. As duas
bases rodam o protocolo idêntico; onde concordam, o efeito é reportado como geral.

## 1. As três questões, respondidas nas duas bases

| Etapa | Questão científica | Resposta (vale no Animals-10 **e** no Imagenette) |
|---|---|---|
| 1 | A ordem de apresentação afeta a estabilidade com seed fixa? | **Sim, mas fracamente** — ~1 pt de std residual, muito abaixo dos efeitos medidos depois. |
| 2 | Qual nível de compressão melhor equilibra desempenho vs estabilidade sob domain shift? | **q5** — o joelho da curva; treino/teste casados sempre vencem o cruzado; `original→q1` é o pior domain shift. |
| 3 | A compressão é degradadora ou mitigadora das perturbações adversariais? | **As duas — depende da ordem**: comprimir-após-ataque mitiga (cenário A), comprimir-antes-do-ataque não (B). |

## 2. Etapa 1 — a estabilidade da ordem é o alicerce

O desenho controlado fixa `seed = 42` e varia só `data_order_id` (0–4). A variação
residual que isso produz é pequena:

| Base | std médio entre ordens | std máx | células |
|---|---:|---:|---:|
| Animals-10 | **1.04 pts** | 4.10 | 48 |
| Imagenette | **0.86 pts** | 3.41 | 48 |

**Por que importa:** o ruído induzido pela ordem (~1 pt) é uma ordem de grandeza
abaixo dos efeitos de compressão da Etapa 2 (10–27 pts) e duas ordens abaixo dos
efeitos adversariais da Etapa 3 (até ~60 pts). As cinco ordens de dados dão, então,
uma barra de erro honesta **sem mascarar** os efeitos posteriores. É isso que
autoriza o resto do estudo: diferenças nas Etapas 2–3 podem ser atribuídas à
compressão e aos ataques, não à sorte da seed ou do embaralhamento.

## 3. Etapa 2 — a matriz de compressão

### 3.1 Avaliação homogênea (treino Qx → teste Qx), acurácia limpa (%)

| Base | original | q10 | q5 | q1 |
|---|---:|---:|---:|---:|
| Animals-10 | 95.82 | 91.74 | 83.20 | 68.75 |
| Imagenette | 97.86 | 96.76 | 94.01 | 87.26 |

Queda monotônica nas duas. O Imagenette degrada de forma mais suave (classes mais
fáceis e separáveis). **q5 é o joelho**: acurácia limpa ainda utilizável, antes da
queda íngreme para q1.

### 3.2 Avaliação heterogênea (domain shift)

| Treino → Teste | Animals-10 | Imagenette |
|---|---:|---:|
| original → original | 95.82 | 97.86 |
| original → q1 | **34.87** | 64.31 |
| q1 → q1 | 68.75 | 87.26 |
| q1 → original | 62.34 | **90.99** |

O pior caso é **treino-limpo → teste-muito-comprimido** (`original→q1`): o Animals-10
colapsa de 95.82 → 34.87. Treinar na qualidade comprimida recupera a maior parte
(`q1→q1` = 68.75). Há uma **assimetria de direção**: um modelo treinado em q1 testado
em `original` fica *abaixo* do próprio baseline q1 no Animals-10 (62.34 < 68.75) mas
*acima* dele no Imagenette (90.99 > 87.26) — treinar com JPEG agressivo transfere
*para cima* na base mais fácil. Essa matriz limpa é o baseline que a etapa
adversarial perturba.

## 4. Etapa 3 — a robustez adversarial constrói sobre a matriz

Detalhe completo: [`adversarial-robustness-controlled-v1.md`](adversarial-robustness-controlled-v1.md)
(Animals-10) e [`cross-dataset-comparison.md`](cross-dataset-comparison.md). O elo em
nível de etapa com as Etapas 1–2:

- **O mesmo eixo de qualidade governa três coisas.** A qualidade JPEG de teste
  dirige a acurácia limpa (Etapa 2), a força do ataque *e* a defesa JPEG (Etapa 3). O
  ponto ótimo limpo×robusto do q5 na Etapa 2 reaparece como o trade-off de robustez na
  Etapa 3.
- **A acurácia limpa esconde o gap de robustez.** Na Etapa 2 as três arquiteturas
  chegam a ≈95–98 % limpo em `original`; parecem intercambiáveis. A Etapa 3 revela que
  não são — sob um ataque FGSM limpo o VGG retém muito mais acurácia que o
  MobileNetV2. **Arquitetura importa para robustez, não para acurácia limpa.**
- **A ordem domina de novo.** A Etapa 1 mostrou que a ordem dos dados é fator fraco; a
  Etapa 3 mostra que a ordem *ataque×compressão* é o fator mais forte de todos
  (cenário A ≫ C > B). "Ordem" é fraca no treino mas decisiva no pipeline do ataque.

## 5. O que generaliza — entre etapas *e* bases

- **Efeitos direcionais generalizam** (nas duas etapas e nas duas bases): a ordem é
  fator fraco no treino; a compressão degrada a acurácia monotonicamente;
  comprimir-por-último vence os ataques; VGG > MobileNetV2 sob o ataque limpo; o
  MobileNetV2 colapsa no ataque cruzado por qualidade.
- **Magnitudes e inversões específicas não generalizam**: acurácias absolutas, e a
  inversão de arquitetura em q1 exclusiva do Animals-10, são específicas da base (ver
  [`cross-dataset-comparison.md`](cross-dataset-comparison.md) §3).
- **Regra de bolso:** *qual* fator domina transfere; *quanto* não.

## 6. Hipóteses levadas à Etapa 4 (expansão)

Estes achados de imagem viram as hipóteses testáveis para outras mídias, e são o gate
de "pesquisa" de [`expansion-criteria.md`](expansion-criteria.md) §2.1:

1. **"Comprimir por último vence"** — a mitigação do cenário A sobrevive a codecs
   *temporais* (H.264/HEVC), onde a compressão é inter-quadro em vez de por imagem?
2. **Existe um joelho de qualidade (q5)** — há um joelho de qualidade de codec análogo
   para áudio (bitrate MP3/Opus) e vídeo (QP)?
3. **A acurácia limpa esconde a robustez** — o gap de robustez de arquitetura
   invisível na acurácia limpa deve ser re-checado em cada mídia nova antes de confiar
   nas métricas limpas.

## 7. Artefatos

- Matriz limpa: `cnn/tabela_resultados.csv` (Animals-10),
  `cnn/out_imagenette/tabela_resultados.csv` (Imagenette).
- Adversarial: `cnn/adversarial_*.csv` (+`*_imagenette.csv`) e
  `cnn/results/adversarial{,_imagenette}/tables/`.
- Documentos por tópico: [`adversarial-robustness-controlled-v1.md`](adversarial-robustness-controlled-v1.md),
  [`cross-dataset-comparison.md`](cross-dataset-comparison.md),
  [`controlled-v1-protocol.md`](controlled-v1-protocol.md).
