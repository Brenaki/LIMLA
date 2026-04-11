# ROADMAP - LIMLA

Detailed roadmap of the LIMLA project, aligned with the [subproject.md](subproject.md) document. The roadmap is organized into four scientific experimental stages, each driven by a central scientific question. Completed items include the commit date that implemented them. Pending items have no date.

**Legend:**
- `[x]` = Completed
- `[ ]` = Pending

---

## Stage 1: Experimental Standardization and Methodological Control

> Establish a controlled experimental baseline before varying compression. Decisions made here propagate to all subsequent stages: a change in methodology in Stage 1 invalidates comparisons across the entire study.

**Scientific question:** Does image presentation order influence stability and generalization even with a fixed seed?

### Reproducibility and seed control

- [x] Fixed global seed (seed = 42) — 2026-01-08
- [x] Idempotent experiment execution (skip already-run configurations) — 2026-01-08
- [ ] Define `data_order_id` as an explicit experimental variable (separate from seed)
- [ ] Freeze augmentation policy across all experiments (no implicit variation)

### Experiment traceability

- [x] CSV export of results — 2026-01-08
- [x] Checkpoint saving (best.pt, last.pt) — 2026-01-08
- [ ] Integrate Sacred for run traceability (hyperparameters, metrics, artifacts)

### Split control

- [x] Configurable train/val/test split — 2025-12-14
- [ ] Freeze splits across experiments (deterministic split by seed + data_order_id)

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
- [ ] Priority experiments: Original, Q5, Q1 quality levels
- [ ] Systematic homogeneous evaluation (train Qx → test Qx) — formal documentation and table
- [ ] Systematic heterogeneous evaluation (train Qx → test Qy) — cross-quality domain shift
- [ ] Precision, Recall, F1-score
- [ ] Document and integrate benchmark databases for classification (e.g., ImageNet, CIFAR-10/100)

---

## Stage 3: Adversarial Robustness Under Compression

> Build on the compression matrix from Stage 2 and introduce adversarial attacks. Three scenarios are evaluated: (A) attack before compression, (B) compression before attack, (C) model trained at quality Qx attacked at quality Qy. This stage requires Stage 2 to be complete, as the baseline models and quality levels must already be defined.

**Scientific question:** Does compression act as an additional degrader or a partial mitigator of adversarial perturbations?

### Adversarial attack implementation

- [ ] Implement FGSM (Fast Gradient Sign Method)
- [ ] Implement PGD (Projected Gradient Descent)
- [ ] Pipeline to generate adversarial examples at configurable epsilon levels

### Evaluation scenarios

- [ ] Scenario A: attack before compression (adversarial example → JPEG → model)
- [ ] Scenario B: compression before attack (original → JPEG → adversarial perturbation → model)
- [ ] Scenario C: cross-quality attack (model trained at Qx, image attacked at Qy)

### Robustness metrics

- [ ] Robust Accuracy under FGSM and PGD
- [ ] Accuracy degradation relative to clean baseline (ΔAcc)
- [ ] Evaluation across compression levels (Q1, Q5, Q10, original)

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

| Stage | Description | Completed | Pending |
|-------|-------------|-----------|---------|
| Stage 1 | Experimental Standardization | 12 | 4 |
| Stage 2 | Core Image Experimentation | 17 | 5 |
| Stage 3 | Adversarial Robustness | 0 | 9 |
| Stage 4 | Consolidation and Expansion | 0 | 13 |
