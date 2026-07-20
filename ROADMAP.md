# ROADMAP - LIMLA

Detailed roadmap of the LIMLA project, aligned with the [subproject.md](subproject.md) document and the next-period activities defined in the semiannual report. The roadmap is organized into four scientific experimental stages, each driven by a central scientific question. The operational sequence for the next period is documented in [PDR.md](PDR.md). Supporting documentation lives in [`docs/`](docs/): [dataset card](docs/datasets.md), [reproduction guide](docs/reproduction-guide.md), [controlled protocol](docs/controlled-v1-protocol.md), [adversarial results](docs/adversarial-robustness-controlled-v1.md), [expansion criteria](docs/expansion-criteria.md), [Imagenette benchmark](docs/imagenette-benchmark.md), [cross-dataset comparison](docs/cross-dataset-comparison.md), [cross-stage synthesis](docs/cross-stage-synthesis.md), and [storage & archival](docs/storage-and-archival.md).

**Legend:**
- `[x]` = Completed
- `[~]` = Partially implemented or requiring methodological consolidation
- `[ ]` = Pending

---

## Stage 1: Experimental Standardization and Methodological Control

> Establish a controlled experimental baseline before starting the next training cycle. Decisions made here propagate to all subsequent stages: a change in methodology in Stage 1 invalidates comparisons across the entire study.

**Scientific question:** Does image presentation order influence stability and generalization even with a fixed seed?

### Reproducibility and seed control

- [x] Fixed global seed (seed = 42) — 2026-01-08
- [x] Idempotent experiment execution (skip already-run configurations) — 2026-01-08
- [x] Define `data_order_id` as an explicit experimental variable, separate from the model seed — schema/Sacred runner 2026-04-11; executed under controlled-v1 (seed 42 fixed, `data_order_id` 0–4) 2026-07-16
- [x] Ensure that changing `data_order_id` changes only image presentation order, without implicitly changing splits or augmentation behavior — independent seeds (`SeedSet`, `derive_seeds`) 2026-07-16
- [x] Freeze and document the augmentation policy across controlled experiments — `DeterministicAugmentationV1` + `docs/controlled-v1-protocol.md` 2026-07-16

### Experiment traceability

- [x] CSV export of results — 2026-01-08
- [x] Checkpoint saving (best.pt, last.pt) — 2026-01-08
- [x] Integrate Sacred for run traceability (hyperparameters, metrics, artifacts) — base 2026-04-11; `manifest.vls` + provenance (manifest hash / four seeds / `split_id` / `data_order_id` / protocol) 2026-07-16
- [x] Integrate `manifest.vls` into the Sacred training entry point and grid runner — 2026-07-16

### Split control

- [x] Configurable train/val/test split — 2025-12-14
- [x] Generate deterministic splits in `manifest.vls` and reuse them across compression qualities — 2026-04-12; typed quality schema executed 2026-07-16
- [x] Define `split_id` explicitly and keep it independent from `data_order_id` — 2026-07-16

### Next controlled protocol

- [x] Document the canonical controlled protocol: Animals-10, fixed `seed = 42`, fixed `split_id`, explicit `data_order_id`, frozen augmentation policy, and Original/Q10/Q5/Q1 qualities — `docs/controlled-v1-protocol.md` 2026-07-16
- [x] Validate the protocol with a minimal MobileNetV2 pilot before starting the full training matrix — pilot `data_order_id` 0–1, provenance verified 2026-07-16

### Infrastructure and documentation

- [x] Project initialization — 2025-09-04
- [x] Unit tests for JPEG compression — 2025-09-04
- [x] CI/CD (GitHub Actions) — 2025-09-04
- [x] CLI with clap (Rust) — 2025-12-17
- [x] subproject.md document in repository — 2025-12-17
- [x] Project README — 2025-12-17
- [x] CNN module README — 2025-12-17

---

## Stage 2: Compression Matrix in Images

> The experimental nucleus of the project. Work exclusively with images — no audio or video at this stage. Apply multiple JPEG quality levels and measure both homogeneous evaluation (train Qx → test Qx) and heterogeneous evaluation (train Qx → test Qy, domain shift). MobileNetV2 is the primary model; VGG16 and VGG19 verify whether findings generalize across architectures. This is not merely a compression pipeline — it is the systematic execution of the core image experiments.

**Scientific question:** Which compression level produces the best trade-off between performance and stability under domain shift?

### Image compression pipeline

- [x] JPEG compression with configurable QF (1–100) — 2025-09-04
- [x] Support for .jpg and .jpeg images — 2026-01-08
- [x] Multiple quality levels per run — 2025-12-14
- [x] Hierarchical organization by quality (q1, q5, q10…) — 2025-12-17
- [x] Parallel processing (rayon) — 2025-12-16
- [x] Progress bar — 2025-12-16
- [x] Generic structure for image datasets (folders per class) — 2025-11-16
- [ ] JPEG2000 compression with quality levels (future extension)

### Classification models

- [x] MobileNetV2 for classification — 2025-12-16
- [x] VGG16 for classification — 2025-12-17
- [x] VGG19 for classification — 2026-01-08
- [x] Transfer learning with pre-trained models — 2025-12-16
- [x] Configurable early stopping — 2025-12-17
- [x] CLI for training (model, epochs, batch_size, etc.) — 2025-12-17
- [x] Training with original (uncompressed) data for baseline — 2026-03-12
- [x] Rust → CNN integration (`run` command after compression) — 2025-12-17
- [x] Script for individual image testing — 2025-12-17
- [x] Class mapping (classes.json) — 2025-12-17

### Evaluation matrix

- [x] Accuracy — 2025-12-16
- [x] Loss (training and validation) — 2025-12-16
- [x] Statistical analysis (ANOVA + Tukey HSD) — 2026-01-08
- [x] Visualization scripts for semiannual report — 2026-03-22
- [x] Initial Animals-10 matrix: MobileNetV2, VGG16, and VGG19 × Original/Q10/Q5/Q1 × five seeds — 2026-03-22
- [x] Initial homogeneous evaluation (train Qx → test Qx) — 2026-03-22
- [x] Initial heterogeneous evaluation (train Qx → test Qy) for cross-quality domain shift — 2026-03-22
- [x] Controlled MobileNetV2 pilot: Original, Q10, Q5, and Q1 with fixed `seed = 42` and explicit `data_order_id` — 2026-07-16
- [x] Scale the validated controlled protocol to VGG16 and VGG19 — full official matrix: 3 models × 4 qualities × 5 data orders = 60 trainings 2026-07-16
- [x] Precision, Recall, and F1-score — implemented in the Sacred flow 2026-04-11; controlled execution 2026-07-16
- [x] Document Animals-10 as the current classification benchmark and add an experiment reproduction guide — `docs/datasets.md` + `docs/reproduction-guide.md` 2026-07-16
- [x] Evaluate additional classification benchmark databases only after consolidating the Animals-10 controlled cycle — documented evaluation (criteria + candidate shortlist, recommends Imagenette), execution deferred: `docs/expansion-criteria.md` §1 2026-07-16
- [x] Prepare the selected second benchmark (Imagenette) under `controlled-v1` — dataset card + reproduction pipeline (`docs/imagenette-benchmark.md`, `scripts/run_imagenette_pipeline.sh`); full training + adversarial matrix executed end-to-end (60 trainings + FGSM/PGD scenarios A/B/C + statistics), results isolated from Animals-10, cross-dataset comparison in `docs/cross-dataset-comparison.md` — 2026-07-19

---

## Stage 3: Adversarial Robustness Under Compression

> Build on the compression matrix from Stage 2 and introduce adversarial attacks. Prototypes may use models from the initial cycle, but final results must use models trained with the new controlled protocol. Three scenarios are evaluated: (A) attack before compression, (B) compression before attack, (C) model trained at quality Qx attacked at quality Qy.

**Scientific question:** Does compression act as an additional degrader or a partial mitigator of adversarial perturbations?

### Adversarial attack implementation

- [x] Implement and validate FGSM (Fast Gradient Sign Method) as the first adversarial milestone — ART-based, `use_cases/adversarial.py` 2026-07-16
- [x] Prototype FGSM against existing trained models while the controlled training cycle is running — technical-validation sweep ε∈{1,2,4,8}/255 over all 60 controlled checkpoints 2026-07-16
- [x] Implement PGD (Projected Gradient Descent) after validating the FGSM pipeline — `ProjectedGradientDescent`, official results 2026-07-16
- [x] Pipeline to generate adversarial examples at configurable epsilon levels — attacks the manifest test split only (`n_test = 2622`) 2026-07-16

### Evaluation scenarios

- [x] Scenario A: attack before compression (adversarial example → JPEG → model) — 2026-07-16
- [x] Scenario B: compression before attack (original → JPEG → adversarial perturbation → model) — 2026-07-16
- [x] Scenario C: cross-quality attack (model trained at Qx, image attacked at Qy) — 2026-07-16

### Robustness metrics

- [x] Robust Accuracy under FGSM and PGD — 2026-07-16
- [x] Accuracy degradation relative to clean baseline (ΔAcc) — 2026-07-16
- [x] Target Attack Success Rate (TASR) — 2026-07-16
- [x] Evaluation across compression levels (Q1, Q5, Q10, original) — 2026-07-16
- [x] Re-run final adversarial evaluations with models produced by the controlled protocol — official PGD matrix 60/60 2026-07-16
- [x] Statistical analysis of adversarial results (ANOVA + Tukey HSD / Games-Howell) — `scripts/analyze_adversarial_stats.py`, `docs/adversarial-robustness-controlled-v1.md` 2026-07-16

---

## Stage 4: Consolidation and Controlled Expansion

> Consolidate all image results from Stages 1–3. Only after that consolidation is complete should the project reassess whether video and audio enter as controlled extensions. Detection models, video, and audio are deferred to this stage — they are not the current focus.

**Scientific question:** Which results from images generalize or serve as hypotheses for other media? What are the appropriate expansion criteria?

### Image results consolidation

- [x] Cross-stage synthesis: seed stability (Stage 1), compression matrix (Stage 2), adversarial robustness (Stage 3) — full write-up in `docs/cross-stage-synthesis.md` (order effect ~1 pt ≪ compression 10–27 pts ≪ adversarial ≤60 pts; q5 is the quality knee; clean accuracy hides the architecture robustness gap; hypotheses carried to Stage 4) 2026-07-20
- [x] Cross-dataset generalization study: replicate the controlled adversarial matrix on a second benchmark (Imagenette) and compare which findings generalize — `docs/cross-dataset-comparison.md` (direction of effects generalizes; magnitudes and the q1 architecture inversion are dataset-specific) 2026-07-19
- [x] Define acceptance criteria for controlled expansion to other media types — `docs/expansion-criteria.md` §2 (five gates per medium; video/audio/detection remain deferred) 2026-07-16
- [x] Documentation of used databases — `docs/datasets.md` (Animals-10 dataset card) 2026-07-16
- [x] Experiment reproduction guide — `docs/reproduction-guide.md` (executed end-to-end walkthrough) 2026-07-16

### Controlled expansion — Video (deferred)

- [ ] Survey of video databases for ML
- [ ] H.264 compression with configurable QP
- [ ] HEVC compression with configurable QP
- [ ] Detection model for video
- [ ] Training and evaluation pipeline for video

### Controlled expansion — Audio (deferred)

- [ ] Survey of audio databases for ML
- [ ] MP3 compression with quality levels
- [ ] Opus compression with quality levels
- [ ] Architecture for audio processing
- [ ] Training pipeline for audio

### Controlled expansion — Detection (deferred)

- [ ] Detection model for images (e.g., YOLO, Faster R-CNN)
- [ ] Training and evaluation pipeline for detection
- [ ] Detection-specific metrics (mAP, IoU, etc.)

---

## Summary by stage

| Stage | Status |
|-------|--------|
| Stage 1 | ✅ Controlled protocol consolidated and executed (seed 42 fixed, `data_order_id` 0–4, typed manifest, frozen augmentation, full traceability) |
| Stage 2 | ✅ Controlled matrix complete on two benchmarks — Animals-10 and Imagenette, each 60 trainings (3 models × 4 qualities × 5 data orders) |
| Stage 3 | ✅ Adversarial matrix complete on both benchmarks — FGSM (technical) + PGD official, scenarios A/B/C, 60/60 checkpoints each, statistics done |
| Stage 4 | ✅ Consolidation complete — documentation (dataset card, reproduction guide, expansion criteria), cross-dataset generalization study (Animals-10 vs Imagenette), and full cross-stage synthesis (Stages 1–3); video/audio/detection deferred by criteria |
