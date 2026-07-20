# Imagenette — second benchmark

> Canonical English version. Portuguese translation:
> [`docs/i18n/pt/imagenette-benchmark.md`](i18n/pt/imagenette-benchmark.md).

This document is the dataset card **and** the reproduction procedure for the
second image-classification benchmark, **Imagenette**. It was selected in
[`expansion-criteria.md`](expansion-criteria.md) §1; the tooling below runs it
through the same `controlled-v1` protocol as Animals-10
([`controlled-v1-protocol.md`](controlled-v1-protocol.md)).

**Status:** **executed end-to-end**
([`scripts/run_imagenette_pipeline.sh`](../scripts/run_imagenette_pipeline.sh)) —
data consolidation, 60 controlled trainings, FGSM/PGD scenarios A/B/C, and
statistics are all complete. The manifest-derived split is
`n_train/n_val/n_test = 10715/1339/1340`. Results and the Animals-10 comparison are
in [`cross-dataset-comparison.md`](cross-dataset-comparison.md). Counts in §1 are
raw-folder counts.

## 1. Identity and provenance

| Field | Value |
|---|---|
| Name | Imagenette (v2, the Dec 2019 70/30 release) |
| Source | fast.ai — `imagenette2.tgz` (Jeremy Howard / fast.ai) |
| Domain | Natural images, single-label classification (10-class ImageNet subset) |
| Classes | 10 (ImageNet synset folder names) |
| Raw images | 13 394 (`train` 9469 + `val` 3925) |
| Resolution | Full size (shortest side unresized; also distributed as 320 px / 160 px) |
| License | Apache-2.0 (fast.ai) — **confirm at the source before redistribution** |
| Local path | `imagenette2/{train,val}/{synset}/{stem}.JPEG` |

Imagenette is a subset of 10 **easily classified** ImageNet classes. It mirrors
the 10-class scale of Animals-10, keeps full resolution (so the JPEG quality
factor still meaningfully degrades images), and is permissively licensed —
satisfying the acceptance criteria in
[`expansion-criteria.md`](expansion-criteria.md) §1.1.

### Why Imagenette, not Imagewang

The fast.ai family also ships **Imagewang** (Imagenette + Imagewoof combined).
Imagewang is a deliberately **semi-supervised, unbalanced** benchmark and does
**not** fit the supervised `controlled-v1` protocol:

- its `train/` has 20 classes but `val/` has only 10 (the Imagewoof/dog classes);
- only ~10 % of Imagewoof labels are in `train/`, the rest sit unlabeled in
  `unsup/`;
- `unsup/` is flat (no class folders) and its labels may not be used.

`controlled-v1` needs a single class-folder tree from which it derives its **own**
deterministic 80/10/10 split. Imagenette provides that cleanly; Imagewang would
require discarding most of its design. Imagewoof (10 fine-grained dog classes)
remains a valid future "harder variant" per the shortlist.

## 2. Classes

Folder names are ImageNet synsets. The mapping and per-class raw counts:

| Synset | Label | train | val | total |
|---|---|---:|---:|---:|
| `n01440764` | tench | 963 | 387 | 1350 |
| `n02102040` | English springer | 955 | 395 | 1350 |
| `n02979186` | cassette player | 993 | 357 | 1350 |
| `n03000684` | chain saw | 858 | 386 | 1244 |
| `n03028079` | church | 941 | 409 | 1350 |
| `n03394916` | French horn | 956 | 394 | 1350 |
| `n03417042` | garbage truck | 961 | 389 | 1350 |
| `n03425413` | gas pump | 931 | 419 | 1350 |
| `n03445777` | golf ball | 951 | 399 | 1350 |
| `n03888257` | parachute | 960 | 390 | 1350 |
| **Total** | | **9469** | **3925** | **13 394** |

Nearly balanced (~1350/class; chain saw slightly lower). Synset folder names are
kept as class labels — no renaming needed.

## 3. `controlled-v1` adaptation

Imagenette ships **pre-split** (`train/` 70 %, `val/` 30 %), but `controlled-v1`
computes its own split for parity across qualities. The
[`restructure`](../scripts/run_imagenette_pipeline.sh) phase reshapes the download
into one class-folder tree the Rust pipeline can ingest:

1. **Merge** `train/{synset}` and `val/{synset}` into a single `{synset}/` folder
   under `imagenette-raw/` — the original 70/30 split is discarded; the manifest
   re-splits 80/10/10 with `split_seed=42`.
2. **Rename** `.JPEG` → `.jpeg`. The Rust collector globs `**/*.jpg` and
   `**/*.jpeg` **case-sensitively** (`src/image/collector.rs`); uppercase `.JPEG`
   would be silently ignored.
3. **Hardlink** (not copy). Source and target share a filesystem, so links cost
   no extra space for the ~1.5 GB. Filenames are prefixed `t_`/`v_` to guarantee
   uniqueness after the merge.

The class of each image is its immediate parent folder name (the collector uses
`path.parent().file_name()`), so the `{synset}/` layout yields synset class labels
directly.

## 4. Running the pipeline

[`scripts/run_imagenette_pipeline.sh`](../scripts/run_imagenette_pipeline.sh) is
phase-driven. Paths are **separate** from Animals-10 (`out_imagenette` checkpoints,
`compressed_imagenette` on `/data/hd`, `*_imagenette` CSVs) so nothing is mixed.

```bash
./scripts/run_imagenette_pipeline.sh restructure compress   # prepare data (light, no GPU)
./scripts/run_imagenette_pipeline.sh pilot                  # validate protocol (MobileNetV2, orders 0-1)
./scripts/run_imagenette_pipeline.sh matrix                 # official 3×4×5 = 60 trainings (GPU-heavy)
./scripts/run_imagenette_pipeline.sh adversarial stats      # FGSM+PGD A/B/C, then ANOVA/post-hoc
./scripts/run_imagenette_pipeline.sh all                    # everything in order
```

Run with no arguments to print the usage header. Overrides:
`EPOCHS=… OUTPUT=… CKPT_DIR=… RAW=… ./scripts/run_imagenette_pipeline.sh …`.

| Phase | Underlying command | Gate |
|---|---|---|
| `restructure` | hardlink merge → `imagenette-raw/` | > 0 images consolidated |
| `compress` | `cargo run -- --path imagenette-raw --quality "original,1,5,10" --output <OUTPUT> --runs 1` | `manifest.vls` written |
| `parity` | `cargo test` + `uv run pytest tests/` | code parity suite passes |
| `pilot` | `run_experiments_sacred.py --pilot` | trains + checkpoints one config |
| `matrix` | `run_experiments_sacred.py … --data_order_ids 0 1 2 3 4 --skip_existing` | 60 trainings idempotent |
| `adversarial` | `run_adversarial_matrix.py … --scenarios A,B,C --protocol controlled-v1` | FGSM + PGD CSVs |
| `stats` | `analyze_adversarial_stats.py` | ANOVA + post-hoc tables |

The phase mapping mirrors the Animals-10 walkthrough in
[`reproduction-guide.md`](reproduction-guide.md); the pipeline is
dataset-agnostic, so the only Imagenette-specific step is `restructure`.

`matrix` and `adversarial` are hours of GPU time — run them under `nohup`/`tmux`
or in the background, and run `pilot` first to confirm training + checkpointing
work before committing the full 60-config matrix.

## 5. Storage

| Artifact | Location | Note |
|---|---|---|
| Raw download | `imagenette2/` | left untouched by the pipeline |
| Consolidated tree | `imagenette-raw/` | hardlinks; `restructure` rebuilds it (`rm -rf` at start — idempotent) |
| Derived dataset + manifest | `/data/hd/LIMLA/compressed_imagenette/` (default `OUTPUT`) | `/data/hd` has ample free space; no need to clear Animals-10 first |
| Checkpoints | `cnn/out_imagenette/` (default `CKPT_DIR`) | separate from Animals-10 `cnn/out` |
| Adversarial CSVs | `cnn/adversarial_{fgsm,scenarios}_imagenette.csv` | dataset-specific filenames |
| Stats tables | `cnn/results/adversarial_imagenette/` | separate output dir |

## 6. Related documents

- [`expansion-criteria.md`](expansion-criteria.md) — the acceptance criteria and
  shortlist that selected Imagenette.
- [`reproduction-guide.md`](reproduction-guide.md) — the Animals-10 end-to-end
  walkthrough this pipeline mirrors.
- [`controlled-v1-protocol.md`](controlled-v1-protocol.md) — the normative rules
  applied identically to Imagenette.
- [`storage-and-archival.md`](storage-and-archival.md) — freeing space and
  archiving the Animals-10 cycle.
