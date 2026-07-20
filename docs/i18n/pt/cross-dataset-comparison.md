# Comparação entre bases — Animals-10 vs Imagenette (`controlled-v1`)

> Tradução do documento canônico em inglês:
> [`docs/cross-dataset-comparison.md`](../../cross-dataset-comparison.md).

Este documento testa **quais achados adversariais do `controlled-v1` generalizam**
para uma segunda base de imagens. Mesmo protocolo, mesmo pipeline, base diferente —
é a questão científica da Etapa 4 ("quais resultados de imagens generalizam e quais
são específicos da base?"). O detalhamento por base está em
[`adversarial-robustness-controlled-v1.md`](adversarial-robustness-controlled-v1.md)
(Animals-10) e [`imagenette-benchmark.md`](imagenette-benchmark.md) (cartão de dados
do Imagenette). Os números aqui derivam dos CSVs longos e são reprodutíveis a
qualquer momento.

## 1. Paridade de desenho experimental

As duas bases rodaram o ciclo controlled-v1 **idêntico**. Só a base muda.

| | Animals-10 | Imagenette |
|---|---|---|
| Classes | 10 (rótulos de animais em italiano) | 10 (synsets do ImageNet) |
| Fonte / licença | Kaggle Animals-10 | fast.ai Imagenette2 (Apache-2.0) |
| N do manifest (treino / val / teste) | 20898 / 2608 / 2622 | 10715 / 1339 / 1340 |
| Split | 80/10/10, `split_id=1`, `split_seed=42` | igual |
| Qualidades | `original`, q10, q5, q1 (manifest tipado) | igual |
| Matriz de treino | 3 modelos × 4 qualidades × 5 ordens = **60** | igual |
| Linhas FGSM / PGD | 240 / 840 | 240 / 840 |
| Alvo do ataque | apenas o split de teste (n=2622) | apenas o split de teste (n=1340) |
| Estatística | 13 ANOVAs / 48 pós-testes | 13 ANOVAs / 48 pós-testes |

Todas as tabelas abaixo fixam **ε = 4/255** (regime saturado nas duas bases). O
pós-teste é escolhido por pergunta pelo teste de homoscedasticidade de Levene (Tukey
HSD se homogêneo, Games-Howell se não).

## 2. O que generaliza (mesma direção nas duas bases)

### 2.1 A ordem ataque×compressão domina — A ≫ C > B

PGD @ 4/255, `robust_accuracy` média (%):

| Cenário | Base | MobileNetV2 | VGG16 | VGG19 |
|---|---|---|---|---|
| **A** ataque→JPEG | Animals-10 | 50.91 | 56.50 | 58.29 |
| **A** ataque→JPEG | Imagenette | 68.58 | 62.58 | 64.69 |
| **C** cruzado por qualidade | Animals-10 | 5.82 | 28.51 | 29.33 |
| **C** cruzado por qualidade | Imagenette | 3.75 | 40.72 | 40.18 |
| **B** JPEG→ataque | Animals-10 | 14.09 | 15.70 | 16.11 |
| **B** JPEG→ataque | Imagenette | 11.00 | 19.46 | 18.95 |

As duas bases: **A ≫ C > B**, os três pares de cenário significativos (Games-Howell).
Imagenette global A>B Δ=48.81, A>C Δ=37.07, C>B Δ=11.75 (p_adj=2.4e-4); Animals-10
A>B Δ=39.9, A>C Δ=34.0, C>B Δ=5.9. **Quem comprime por último vence** se repete.

O TASR espelha a ordem: Imagenette A=0.32 < C=0.74 < B=0.94; Animals-10 A≈0.34–0.44
< C < B≈0.93–0.99. Comprimir **antes** do ataque (B) deixa o ataque quase sempre
bem-sucedido (`tasr ≈ 1`) nas duas.

### 2.2 JPEG pós-ataque: compressão mais leve é defesa melhor (q10 > q5 > q1)

Cenário A, `robust_accuracy` (%) pela qualidade JPEG aplicada **depois** do ataque:

| Base | q10 | q5 | q1 |
|---|---|---|---|
| Animals-10 | 72.00 | 56.66 | 37.04 |
| Imagenette | 83.29 | 69.65 | 42.90 |

Mesma ordem monotônica, todos os pares significativos (Games-Howell, p<1e-12). q10
mata a perturbação preservando a imagem; q1 remove a perturbação mas também sinal
útil demais.

### 2.3 Quando o JPEG defende, a arquitetura deixa de importar (cenário A n.s.)

ANOVA de arquitetura dentro do cenário A: Animals-10 F(2,177)=2.85 p=0.061 (**n.s.**);
Imagenette F(2,177)=1.610 p=0.203 (**n.s.**). Nas duas, nenhum par de arquitetura
difere — o JPEG pós-ataque equaliza MobileNetV2 e VGG.

### 2.4 VGG > MobileNetV2 sob o ataque limpo (FGSM em `original`)

FGSM @ 4/255, `robust_accuracy` (%) em `original`:

| Base | MobileNetV2 | VGG16 | VGG19 |
|---|---|---|---|
| Animals-10 | 17.32 | 51.70 | 54.35 |
| Imagenette | 39.42 | 71.39 | 73.06 |

As duas: VGG ≫ MobileNetV2 (p<1e-7), VGG16 ≈ VGG19 (n.s.). A capacidade extra do VGG
absorve a perturbação de passo único nas duas bases.

### 2.5 MobileNetV2 colapsa no ataque cruzado por qualidade (cenário C)

PGD cenário C: Animals-10 MobileNetV2 = 5.82 vs VGG ≈ 28–29; Imagenette
MobileNetV2 = 3.75 vs VGG ≈ 40. MobileNetV2 ≪ VGG (p<1e-6) nas duas — o colapso é um
efeito robusto e independente da base.

## 3. O que difere (NÃO generaliza)

### 3.1 ⚠ A inversão de arquitetura em q1 é específica do Animals-10 (divergência principal)

- **Animals-10** FGSM @ q1: o sinal **inverte** — MobileNetV2 *vence* VGG16
  (Δ=+3.9, p=0.002) e VGG19 (Δ=+3.5, p=0.006).
- **Imagenette** FGSM @ q1: **sem inversão** — MobileNetV2 = 23.49 ainda *perde* para
  VGG16 = 35.91 (Δ=+12.42, p=2e-4) e VGG19 = 34.64 (Δ=+11.15, p=6e-4).

A ressalva do Animals-10 "a vantagem do VGG inverte na compressão mais agressiva"
**não se repete**. No Imagenette a vantagem do VGG encolhe com a qualidade mas nunca
cruza. Tratar a inversão como **específica da base**, não como propriedade geral do
MobileNetV2 sob JPEG forte.

### 3.2 A robustez absoluta é uniformemente maior no Imagenette

Toda `robust_accuracy` é maior no Imagenette (FGSM `original` +~20 pts; cenário A
+~10 pts; JPEG pós-ataque +~6–11 pts). Dez synsets bem separados do ImageNet são mais
separáveis que as classes do Animals-10, então o mesmo ataque tira menos acurácia.
**Níveis absolutos não transferem entre bases — só os efeitos direcionais.**

### 3.3 Cruzamento VGG16 > VGG19 em q5 (só no Imagenette)

Imagenette FGSM @ q5: VGG16 = 56.12 > VGG19 = 48.58 (Δ=7.54, p=2e-4) — uma reversão
significativa da ordem usual VGG19 ≥ VGG16, **não observada no Animals-10**. Mais
profundo nem sempre é mais robusto sob compressão intermediária.

### 3.4 A margem C > B é maior no Imagenette

O cruzado por qualidade (C) fica mais acima do comprime-primeiro (B): Δ=11.75
(Imagenette) vs Δ=5.9 (Animals-10). A ordem é idêntica; a separação é maior.

## 4. Conclusões práticas

- **Robusto e transferível — reportar como geral:** ordem ataque×compressão
  (A ≫ C > B), monotonicidade do JPEG pós-ataque (q10 > q5 > q1), equalização de
  arquitetura no cenário A, VGG > MobileNetV2 sob ataque limpo, colapso do MobileNetV2
  no cenário C.
- **Específico da base — NÃO generaliza:** a inversão MobileNetV2 > VGG em q1, os
  níveis absolutos de robustez, o cruzamento VGG16 > VGG19 em q5.
- **Regra de bolso:** a *direção* dos efeitos generaliza; a *magnitude* não.
  Conclusões sobre **qual** fator domina valem nas duas bases; conclusões sobre
  **quanto** ficam por base.

## 5. Artefatos e reprodução

| | Animals-10 | Imagenette |
|---|---|---|
| CSV FGSM | `cnn/adversarial_fgsm.csv` | `cnn/adversarial_fgsm_imagenette.csv` |
| CSV PGD | `cnn/adversarial_scenarios.csv` | `cnn/adversarial_scenarios_imagenette.csv` |
| ANOVA / pós-teste | `cnn/results/adversarial/tables/` | `cnn/results/adversarial_imagenette/tables/` |

Reproduzir a estatística do Imagenette (bate com `scripts/run_imagenette_pipeline.sh stats`):

```bash
cd cnn
uv run python scripts/analyze_adversarial_stats.py \
    --fgsm_csv adversarial_fgsm_imagenette.csv \
    --pgd_csv adversarial_scenarios_imagenette.csv \
    --output_dir results/adversarial_imagenette
```
