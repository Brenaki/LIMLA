# ROADMAP - LIMLA

Detailed roadmap of the LIMLA project, aligned with the [subproject.md](subproject.md) document and the next-period activities defined in the semiannual report. The roadmap is organized into four scientific experimental stages, each driven by a central scientific question. The operational sequence for the next period is documented in [PDR.md](PDR.md).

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
- [~] Define `data_order_id` as an explicit experimental variable, separate from the model seed — schema and Sacred runner added on 2026-04-11; methodological integration pending
- [ ] Ensure that changing `data_order_id` changes only image presentation order, without implicitly changing splits or augmentation behavior
- [ ] Freeze and document the augmentation policy across controlled experiments

### Experiment traceability

- [x] CSV export of results — 2026-01-08
- [x] Checkpoint saving (best.pt, last.pt) — 2026-01-08
- [~] Integrate Sacred for run traceability (hyperparameters, metrics, artifacts) — base integration added on 2026-04-11; `manifest.vls` support pending
- [ ] Integrate `manifest.vls` into the Sacred training entry point and grid runner

### Split control

- [x] Configurable train/val/test split — 2025-12-14
- [~] Generate deterministic splits in `manifest.vls` and reuse them across compression qualities — 2026-04-12
- [ ] Define `split_id` explicitly and keep it independent from `data_order_id`

### Next controlled protocol

- [ ] Document the canonical controlled protocol: Animals-10, fixed `seed = 42`, fixed `split_id`, explicit `data_order_id`, frozen augmentation policy, and Original/Q10/Q5/Q1 qualities
- [ ] Validate the protocol with a minimal MobileNetV2 pilot before starting the full training matrix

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
- [ ] Controlled MobileNetV2 pilot: Original, Q10, Q5, and Q1 with fixed `seed = 42` and explicit `data_order_id`
- [ ] Scale the validated controlled protocol to VGG16 and VGG19
- [~] Precision, Recall, and F1-score — implemented in the Sacred flow on 2026-04-11; controlled execution pending
- [~] Document Animals-10 as the current classification benchmark and add an experiment reproduction guide
- [ ] Evaluate additional classification benchmark databases only after consolidating the Animals-10 controlled cycle

---

## Stage 3: Adversarial Robustness Under Compression

> Build on the compression matrix from Stage 2 and introduce adversarial attacks. Prototypes may use models from the initial cycle, but final results must use models trained with the new controlled protocol. Three scenarios are evaluated: (A) attack before compression, (B) compression before attack, (C) model trained at quality Qx attacked at quality Qy.

**Scientific question:** Does compression act as an additional degrader or a partial mitigator of adversarial perturbations?

### Adversarial attack implementation

- [ ] Implement and validate FGSM (Fast Gradient Sign Method) as the first adversarial milestone
- [ ] Prototype FGSM against existing trained models while the controlled training cycle is running
- [ ] Implement PGD (Projected Gradient Descent) after validating the FGSM pipeline
- [ ] Pipeline to generate adversarial examples at configurable epsilon levels

### Evaluation scenarios

- [ ] Scenario A: attack before compression (adversarial example → JPEG → model)
- [ ] Scenario B: compression before attack (original → JPEG → adversarial perturbation → model)
- [ ] Scenario C: cross-quality attack (model trained at Qx, image attacked at Qy)

### Robustness metrics

- [ ] Robust Accuracy under FGSM and PGD
- [ ] Accuracy degradation relative to clean baseline (ΔAcc)
- [ ] Evaluation across compression levels (Q1, Q5, Q10, original)
- [ ] Re-run final adversarial evaluations with models produced by the controlled protocol

---

## Stage 4: Consolidation and Controlled Expansion

> Consolidate all image results from Stages 1–3. Only after that consolidation is complete should the project reassess whether video and audio enter as controlled extensions. Detection models, video, and audio are deferred to this stage — they are not the current focus.

**Scientific question:** Which results from images generalize or serve as hypotheses for other media? What are the appropriate expansion criteria?

### Image results consolidation

- [ ] Cross-stage synthesis: seed stability (Stage 1), compression matrix (Stage 2), adversarial robustness (Stage 3)
- [ ] Define acceptance criteria for controlled expansion to other media types
- [ ] Documentation of used databases
- [ ] Experiment reproduction guide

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

| Stage | Current focus |
|-------|---------------|
| Stage 1 | Consolidate the controlled protocol before restarting model training |
| Stage 2 | Run the MobileNetV2 pilot, then scale the controlled Animals-10 matrix |
| Stage 3 | Prototype FGSM in parallel; use controlled models for final results |
| Stage 4 | Deferred until image experiments are consolidated |
