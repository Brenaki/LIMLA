# Cross-stage synthesis — `controlled-v1` (Stages 1–3)

> Canonical English version. Portuguese translation:
> [`docs/i18n/pt/cross-stage-synthesis.md`](i18n/pt/cross-stage-synthesis.md).

This document ties the three experimental stages into one narrative: seed/order
stability (Stage 1), the compression matrix (Stage 2), and adversarial robustness
(Stage 3). It is the **stage axis** of the consolidation; the **dataset axis**
(Animals-10 vs Imagenette) is in
[`cross-dataset-comparison.md`](cross-dataset-comparison.md). Together they answer
the Stage 4 question: *which image results generalize, and which serve as hypotheses
for other media?*

All numbers are derived from the consolidated CSVs (`cnn/tabela_resultados.csv`,
`cnn/out_imagenette/tabela_resultados.csv`, and the adversarial CSVs) and are
reproducible. Accuracy is `test/best`, mean over the 5 data orders. Both benchmarks
run the identical protocol; where they agree, the effect is reported as general.

## 1. The three questions, answered on both benchmarks

| Stage | Scientific question | Answer (holds on Animals-10 **and** Imagenette) |
|---|---|---|
| 1 | Does presentation order affect stability with a fixed seed? | **Yes, but weakly** — ~1 pt residual std, far below the effects measured downstream. |
| 2 | Which compression level best trades performance vs stability under domain shift? | **q5** — the knee of the curve; matched train/test always beats cross-quality; `original→q1` is the worst domain shift. |
| 3 | Is compression a degrader or a mitigator of adversarial perturbations? | **Both — it depends on order**: compress-after-attack mitigates (scenario A), compress-before-attack does not (B). |

## 2. Stage 1 — order stability is the foundation

The controlled design fixes `seed = 42` and varies only `data_order_id` (0–4). The
residual variation this produces is small:

| Benchmark | mean std across orders | max std | cells |
|---|---:|---:|---:|
| Animals-10 | **1.04 pts** | 4.10 | 48 |
| Imagenette | **0.86 pts** | 3.41 | 48 |

**Why this matters:** the order-induced noise (~1 pt) is an order of magnitude below
the compression effects of Stage 2 (10–27 pts) and two orders below the adversarial
effects of Stage 3 (up to ~60 pts). The five data orders therefore give an honest
error bar **without masking** the downstream effects. This is what licenses the rest
of the study: differences in Stages 2–3 can be attributed to compression and attacks,
not to seed luck or shuffle luck.

## 3. Stage 2 — the compression matrix

### 3.1 Homogeneous evaluation (train Qx → test Qx), clean accuracy (%)

| Benchmark | original | q10 | q5 | q1 |
|---|---:|---:|---:|---:|
| Animals-10 | 95.82 | 91.74 | 83.20 | 68.75 |
| Imagenette | 97.86 | 96.76 | 94.01 | 87.26 |

Monotone decline on both. Imagenette degrades more gently (easier, more separable
classes). **q5 is the knee**: still usable clean accuracy, before the steep fall to
q1.

### 3.2 Heterogeneous evaluation (domain shift)

| Train → Test | Animals-10 | Imagenette |
|---|---:|---:|
| original → original | 95.82 | 97.86 |
| original → q1 | **34.87** | 64.31 |
| q1 → q1 | 68.75 | 87.26 |
| q1 → original | 62.34 | **90.99** |

The worst case is **train-clean → test-heavily-compressed** (`original→q1`): Animals-10
collapses 95.82 → 34.87. Training on the compressed quality recovers most of it
(`q1→q1` = 68.75). There is a **direction asymmetry**: a q1-trained model tested on
`original` scores *below* its own q1 baseline on Animals-10 (62.34 < 68.75) but
*above* it on Imagenette (90.99 > 87.26) — aggressive-JPEG training transfers *upward*
on the easier dataset. This clean matrix is the baseline the adversarial stage
perturbs.

## 4. Stage 3 — adversarial robustness builds on the matrix

Full detail: [`adversarial-robustness-controlled-v1.md`](adversarial-robustness-controlled-v1.md)
(Animals-10) and [`cross-dataset-comparison.md`](cross-dataset-comparison.md). The
stage-level links back to Stages 1–2:

- **The same quality axis governs three things.** Test JPEG quality drives clean
  accuracy (Stage 2), attack strength, *and* the JPEG defense (Stage 3). q5's
  clean×robust sweet spot in Stage 2 reappears as the robustness trade-off in Stage 3.
- **Clean accuracy hides the robustness gap.** In Stage 2 all three architectures
  reach ≈95–98 % clean on `original`; the architectures look interchangeable. Stage 3
  reveals they are not — under a clean FGSM attack VGG holds far more accuracy than
  MobileNetV2. **Architecture matters for robustness, not for clean accuracy.**
- **Order dominates again.** Stage 1 showed data order is a weak factor; Stage 3 shows
  the *attack×compression* order is the strongest factor of all (scenario A ≫ C > B).
  "Order" is weak for training but decisive for the attack pipeline.

## 5. What generalizes — across stages *and* datasets

- **Directional effects generalize** (both stages and both datasets): order is a weak
  training factor; compression degrades accuracy monotonically; compress-last wins
  against attacks; VGG > MobileNetV2 under the clean attack; MobileNetV2 collapses
  under the cross-quality attack.
- **Magnitudes and specific inversions do not generalize**: absolute accuracies, and
  the Animals-10-only q1 architecture inversion, are dataset-specific (see
  [`cross-dataset-comparison.md`](cross-dataset-comparison.md) §3).
- **Rule of thumb:** *which* factor dominates transfers; *how much* does not.

## 6. Hypotheses carried into Stage 4 (expansion)

These image findings become the testable hypotheses for other media, and are the
"research" gate of [`expansion-criteria.md`](expansion-criteria.md) §2.1:

1. **"Compress-last wins"** — does scenario A's mitigation survive *temporal* codecs
   (H.264/HEVC), where compression is inter-frame rather than per-image?
2. **A quality knee exists (q5)** — is there an analogous codec-quality knee for audio
   (MP3/Opus bitrate) and video (QP)?
3. **Clean accuracy hides robustness** — the architecture robustness gap invisible at
   clean accuracy should be re-checked in every new medium before trusting clean
   metrics.

## 7. Artifacts

- Clean matrix: `cnn/tabela_resultados.csv` (Animals-10),
  `cnn/out_imagenette/tabela_resultados.csv` (Imagenette).
- Adversarial: `cnn/adversarial_*.csv` (+`*_imagenette.csv`) and
  `cnn/results/adversarial{,_imagenette}/tables/`.
- Per-topic write-ups: [`adversarial-robustness-controlled-v1.md`](adversarial-robustness-controlled-v1.md),
  [`cross-dataset-comparison.md`](cross-dataset-comparison.md),
  [`controlled-v1-protocol.md`](controlled-v1-protocol.md).
