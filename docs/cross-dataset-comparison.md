# Cross-dataset comparison — Animals-10 vs Imagenette (`controlled-v1`)

> Canonical English version. Portuguese translation:
> [`docs/i18n/pt/cross-dataset-comparison.md`](i18n/pt/cross-dataset-comparison.md).

This document tests **which `controlled-v1` adversarial findings generalize** to a
second image benchmark. Same protocol, same pipeline, second dataset — this is the
Stage 4 scientific question ("which image results generalize, and which are
dataset-specific?"). Per-dataset detail lives in
[`adversarial-robustness-controlled-v1.md`](adversarial-robustness-controlled-v1.md)
(Animals-10) and [`imagenette-benchmark.md`](imagenette-benchmark.md) (Imagenette
dataset card). Numbers here are derived from the long CSVs and reproducible at any
time.

## 1. Design parity

Both benchmarks ran the **identical** controlled-v1 cycle. Only the dataset differs.

| | Animals-10 | Imagenette |
|---|---|---|
| Classes | 10 (Italian animal labels) | 10 (ImageNet synsets) |
| Source / license | Kaggle Animals-10 | fast.ai Imagenette2 (Apache-2.0) |
| Manifest N (train / val / test) | 20898 / 2608 / 2622 | 10715 / 1339 / 1340 |
| Split | 80/10/10, `split_id=1`, `split_seed=42` | same |
| Qualities | `original`, q10, q5, q1 (typed manifest) | same |
| Training matrix | 3 models × 4 qualities × 5 data orders = **60** | same |
| FGSM rows / PGD rows | 240 / 840 | 240 / 840 |
| Attack target | test split only (n=2622) | test split only (n=1340) |
| Statistics | 13 ANOVAs / 48 post-hoc | 13 ANOVAs / 48 post-hoc |

All tables below fix **ε = 4/255** (saturated regime on both). The post-hoc test is
chosen per question by Levene's homoscedasticity test (Tukey HSD if homogeneous,
Games-Howell if not).

## 2. What generalizes (same direction on both datasets)

### 2.1 Attack×compression order dominates — A ≫ C > B

PGD @ 4/255, mean `robust_accuracy` (%):

| Scenario | Dataset | MobileNetV2 | VGG16 | VGG19 |
|---|---|---|---|---|
| **A** attack→JPEG | Animals-10 | 50.91 | 56.50 | 58.29 |
| **A** attack→JPEG | Imagenette | 68.58 | 62.58 | 64.69 |
| **C** cross-quality | Animals-10 | 5.82 | 28.51 | 29.33 |
| **C** cross-quality | Imagenette | 3.75 | 40.72 | 40.18 |
| **B** JPEG→attack | Animals-10 | 14.09 | 15.70 | 16.11 |
| **B** JPEG→attack | Imagenette | 11.00 | 19.46 | 18.95 |

Both benchmarks: **A ≫ C > B**, all three scenario pairs significant (Games-Howell).
Imagenette global A>B Δ=48.81, A>C Δ=37.07, C>B Δ=11.75 (p_adj=2.4e-4); Animals-10
A>B Δ=39.9, A>C Δ=34.0, C>B Δ=5.9. **Whoever compresses last wins** replicates.

TASR mirrors the order: Imagenette A=0.32 < C=0.74 < B=0.94; Animals-10 A≈0.34–0.44
< C < B≈0.93–0.99. Compressing **before** the attack (B) lets the attack almost
always succeed (`tasr ≈ 1`) on both.

### 2.2 Post-attack JPEG: lighter compression is a better defense (q10 > q5 > q1)

Scenario A, `robust_accuracy` (%) by the JPEG quality applied **after** the attack:

| Dataset | q10 | q5 | q1 |
|---|---|---|---|
| Animals-10 | 72.00 | 56.66 | 37.04 |
| Imagenette | 83.29 | 69.65 | 42.90 |

Same monotone order, every pair significant (Games-Howell, p<1e-12). q10 kills the
perturbation while preserving the image; q1 removes the perturbation but also too
much useful signal.

### 2.3 When JPEG defends, architecture stops mattering (scenario A n.s.)

Architecture ANOVA inside scenario A: Animals-10 F(2,177)=2.85 p=0.061 (**n.s.**);
Imagenette F(2,177)=1.610 p=0.203 (**n.s.**). On both, no architecture pair differs —
post-attack JPEG equalizes MobileNetV2 and VGG.

### 2.4 VGG > MobileNetV2 under the clean attack (FGSM on `original`)

FGSM @ 4/255, `robust_accuracy` (%) on `original`:

| Dataset | MobileNetV2 | VGG16 | VGG19 |
|---|---|---|---|
| Animals-10 | 17.32 | 51.70 | 54.35 |
| Imagenette | 39.42 | 71.39 | 73.06 |

Both: VGG ≫ MobileNetV2 (p<1e-7), VGG16 ≈ VGG19 (n.s.). The extra VGG capacity
absorbs the single-step perturbation on both datasets.

### 2.5 MobileNetV2 collapses under the cross-quality attack (scenario C)

PGD scenario C: Animals-10 MobileNetV2 = 5.82 vs VGG ≈ 28–29; Imagenette
MobileNetV2 = 3.75 vs VGG ≈ 40. MobileNetV2 ≪ VGG (p<1e-6) on both — the collapse
is a robust, dataset-independent effect.

## 3. What differs (does NOT generalize)

### 3.1 ⚠ The q1 architecture inversion is Animals-10-specific (main divergence)

- **Animals-10** FGSM @ q1: the sign **inverts** — MobileNetV2 *beats* VGG16
  (Δ=+3.9, p=0.002) and VGG19 (Δ=+3.5, p=0.006).
- **Imagenette** FGSM @ q1: **no inversion** — MobileNetV2 = 23.49 still *loses* to
  VGG16 = 35.91 (Δ=+12.42, p=2e-4) and VGG19 = 34.64 (Δ=+11.15, p=6e-4).

The Animals-10 caveat "the VGG advantage inverts at the most aggressive compression"
**does not replicate**. On Imagenette the VGG advantage shrinks with quality but
never crosses over. Treat the inversion as **dataset-specific**, not a general
property of MobileNetV2 under heavy JPEG.

### 3.2 Absolute robustness is uniformly higher on Imagenette

Every `robust_accuracy` is higher on Imagenette (FGSM `original` +~20 pts; scenario A
+~10 pts; post-attack JPEG +~6–11 pts). Ten well-separated ImageNet synsets are more
separable than the Animals-10 classes, so the same attack removes less accuracy.
**Absolute levels do not transfer across datasets — only directional effects do.**

### 3.3 VGG16 > VGG19 crossover at q5 (Imagenette only)

Imagenette FGSM @ q5: VGG16 = 56.12 > VGG19 = 48.58 (Δ=7.54, p=2e-4) — a significant
reversal of the usual VGG19 ≥ VGG16 order, **not observed on Animals-10**. Deeper is
not always more robust under mid compression.

### 3.4 The C > B margin is wider on Imagenette

Cross-quality (C) sits further above compress-first (B): Δ=11.75 (Imagenette) vs
Δ=5.9 (Animals-10). The ordering is identical; the separation is larger.

## 4. Takeaways

- **Robust and transferable — report as general:** attack×compression order
  (A ≫ C > B), post-attack JPEG monotonicity (q10 > q5 > q1), scenario-A architecture
  equalization, VGG > MobileNetV2 under the clean attack, MobileNetV2 collapse in
  scenario C.
- **Dataset-specific — do NOT generalize:** the q1 MobileNetV2 > VGG inversion,
  absolute robustness levels, the q5 VGG16 > VGG19 crossover.
- **Rule of thumb:** the *direction* of effects generalizes; the *magnitude* does
  not. Conclusions about **which** factor dominates hold across both benchmarks;
  conclusions about **how much** must stay per-dataset.

## 5. Artifacts and reproduction

| | Animals-10 | Imagenette |
|---|---|---|
| FGSM CSV | `cnn/adversarial_fgsm.csv` | `cnn/adversarial_fgsm_imagenette.csv` |
| PGD CSV | `cnn/adversarial_scenarios.csv` | `cnn/adversarial_scenarios_imagenette.csv` |
| ANOVA / post-hoc | `cnn/results/adversarial/tables/` | `cnn/results/adversarial_imagenette/tables/` |

Reproduce the Imagenette statistics (matches `scripts/run_imagenette_pipeline.sh stats`):

```bash
cd cnn
uv run python scripts/analyze_adversarial_stats.py \
    --fgsm_csv adversarial_fgsm_imagenette.csv \
    --pgd_csv adversarial_scenarios_imagenette.csv \
    --output_dir results/adversarial_imagenette
```
