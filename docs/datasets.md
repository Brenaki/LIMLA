# Datasets used

> Canonical English version. Portuguese translation:
> [`docs/i18n/pt/datasets.md`](i18n/pt/datasets.md).

This document is the dataset card for the databases used by LIMLA. The current
classification cycle uses a single benchmark, **Animals-10**. Criteria and
candidates for adding further image benchmarks (and other media) are in
[`expansion-criteria.md`](expansion-criteria.md).

## 1. Animals-10

### 1.1 Identity and provenance

| Field | Value |
|---|---|
| Name | Animals-10 |
| Source | Kaggle — `alessiocorrado99/animals10` (Corrado Alessio) |
| Domain | Natural images, single-label animal classification |
| Classes | 10 (Italian folder names) |
| Raw images | 26 179 (one folder per class) |
| Local path | `raw-img/{class}/{stem}.{ext}` |

The images were collected from web searches, so **individual images may carry
their own copyright**. The Kaggle page reports a dataset-level license; **confirm
the current license terms on the source page before any redistribution**. LIMLA
itself is MIT-licensed (see [`LICENSE`](../LICENSE)); that license covers the
LIMLA code and documentation, **not** the third-party images.

### 1.2 Classes

The folder names are in Italian. The English mapping and per-class counts:

| Folder (IT) | English | Raw images | In manifest |
|---|---|---:|---:|
| `cane` | dog | 4863 | 4863 |
| `cavallo` | horse | 2623 | 2623 |
| `elefante` | elephant | 1446 | 1438 |
| `farfalla` | butterfly | 2112 | 2072 |
| `gallina` | chicken | 3098 | 3098 |
| `gatto` | cat | 1668 | 1667 |
| `mucca` | cow | 1866 | 1866 |
| `pecora` | sheep | 1820 | 1820 |
| `ragno` | spider | 4821 | 4819 |
| `scoiattolo` | squirrel | 1862 | 1862 |
| **Total** | | **26 179** | **26 128** |

The 51-image gap (raw 26 179 → manifest 26 128) is unreadable/corrupt files
skipped during compression (elefante −8, farfalla −40, gatto −1, ragno −2). The
manifest counts are the authoritative population for all controlled experiments.

### 1.3 `controlled-v1` derivation

The compression pipeline (Rust, repo root) derives **four qualities** from the
raw images in a single run. They share the same stems, labels, and split — see
[`controlled-v1-protocol.md`](controlled-v1-protocol.md) §2 for the parity rules.

| Quality | Path | Format | Definition |
|---|---|---|---|
| `original` | `compressed/original/` | PNG (lossless) | Controlled baseline: same geometric pipeline as the compressed variants, JPEG quantization omitted. **Not** the raw dataset image. |
| `q10` | `compressed/q10/` | JPEG QF 10 | JPEG output at quality factor 10. |
| `q5` | `compressed/q5/` | JPEG QF 5 | JPEG output at quality factor 5. |
| `q1` | `compressed/q1/` | JPEG QF 1 | JPEG output at quality factor 1. |

### 1.4 Split

The canonical split is declared once in `compressed/manifest.vls` (typed quality
schema, `[[quality]]` + `[[run]]`) and reused across all four qualities.

| Field | Value |
|---|---:|
| `split_id` | 1 |
| `split_seed` | 42 |
| ratio | 80 / 10 / 10 |
| `n_train` | 20 898 |
| `n_val` | 2 608 |
| `n_test` | 2 622 |
| Total | 26 128 |

The split is computed by `{class}/{stem}`. All four qualities have identical
`n_train`, `n_val`, and `n_test`; a divergence invalidates the controlled
dataset.

### 1.5 Preprocessing

- **Geometric pipeline (Rust):** applied identically to all qualities; `original`
  differs only by skipping JPEG quantization and saving as PNG.
- **Training augmentation (`augmentation_policy=v1`):** resize 256 → crop
  224×224 → horizontal flip (p=0.5) → tensor → ImageNet normalization.
  Deterministic per sample and epoch (`hash(stem + augmentation_seed + epoch)`).
- **Validation/test:** no random augmentation.
- **Adversarial loading:** manifest test split only, `Resize(224)+ToTensor`,
  **no** normalization (attacks operate in the `[0, 1]` space).

### 1.6 Integrity / input inventory

Before a controlled run, record a hashed inventory of the input files and the
SHA-256 of `manifest.vls`, and do not rename samples between runs
([`controlled-v1-protocol.md`](controlled-v1-protocol.md) §9, step 2):

```bash
sha256sum compressed/manifest.vls
find raw-img -type f | sort | xargs sha256sum > raw-img.inventory.sha256
```

## 2. Additional benchmarks

A second benchmark, **Imagenette**, has been selected and prepared: its dataset
card and reproduction pipeline are in
[`imagenette-benchmark.md`](imagenette-benchmark.md). Adding it was gated on
consolidating the Animals-10 controlled cycle (now complete) and on the acceptance
criteria in [`expansion-criteria.md`](expansion-criteria.md), which also holds the
evaluated candidate shortlist. The Imagenette training/adversarial matrix has since
been **executed end-to-end** (60 trainings + FGSM/PGD scenarios A/B/C + statistics;
split `n_train/n_val/n_test = 10715/1339/1340`); the results and the Animals-10
comparison are in [`cross-dataset-comparison.md`](cross-dataset-comparison.md).
