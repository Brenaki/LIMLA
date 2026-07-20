# Expansion criteria

> Canonical English version. Portuguese translation:
> [`docs/i18n/pt/expansion-criteria.md`](i18n/pt/expansion-criteria.md).

This document defines **when and how** LIMLA may grow beyond its current scope,
in two directions: (1) additional image classification benchmarks (same medium),
and (2) other media types (video, audio, detection). Both follow the same
philosophy as the `controlled-v1` gates
([`controlled-v1-protocol.md`](controlled-v1-protocol.md) §8): nothing is added
until it can be run under controlled, reproducible, fully-traceable conditions.

Expansion is deferred by default. It competes for compute with the core image
cycle, so an item enters only when it clears every criterion below —
consistent with [`PDR.md`](../PDR.md) "Out of immediate scope".

---

## Part 1 — Additional image classification benchmarks (same medium)

**Gate:** evaluate additional benchmarks *only after* consolidating the
Animals-10 controlled cycle. That cycle is **complete** (60 controlled trainings
+ adversarial matrix + statistics), so this gate is satisfied and the evaluation
below is unblocked. The recommended candidate (Imagenette) has since been
**executed end-to-end** under `controlled-v1` — see §1.3.

### 1.1 Acceptance criteria for a second benchmark

A candidate is accepted only if it meets **all** of:

1. **Class-folder compatible.** One folder per class, so the existing Rust
   pipeline and typed manifest ingest it with no code change.
2. **JPEG-relevant resolution.** Images large enough that JPEG quality factor
   meaningfully degrades them. Sub-64×64 datasets (e.g. CIFAR) make aggressive
   JPEG degenerate and are excluded on scientific grounds.
3. **Statistically sufficient.** Enough classes and images per class to keep the
   ANOVA/post-hoc design powered (Animals-10 = 10 classes, ~26k images is the
   reference).
4. **Documented license and provenance.** License compatible with research use
   and recorded in [`datasets.md`](datasets.md); per-image rights checked when
   the images are web-collected.
5. **Distinct hypothesis.** Adds something Animals-10 cannot answer (more
   classes, finer-grained categories, a different visual domain) — not a
   near-duplicate.
6. **Fits `controlled-v1`.** Reproducible under the same protocol: typed
   manifest, `original`+JPEG parity, four independent seeds, explicit `split_id`
   and `data_order_id`.

### 1.2 Candidate shortlist

Evaluated against the criteria above (licenses are indicative — **confirm at the
source before use**):

| Candidate | Classes | Typical resolution | JPEG-relevant | Class-folder | License (verify) | Verdict |
|---|---:|---|---|---|---|---|
| **Imagenette** | 10 | full-res (ImageNet subset) | ✅ | ✅ | Apache-2.0 | **Recommended** — 10-class scale mirrors Animals-10, clean drop-in |
| **Imagewoof** | 10 | full-res | ✅ | ✅ | Apache-2.0 | Strong — fine-grained (dog breeds), harder variant |
| **Food-101** | 101 | full-res | ✅ | ✅ | Research-use | Good scale-up — tests the many-class regime |
| **Oxford-IIIT Pet** | 37 | full-res | ✅ | ⚠️ (needs regroup) | CC BY-SA 4.0 | Viable — mid-class-count, fine-grained |
| **Caltech-256** | 257 | variable | ✅ | ✅ | Research-use | Viable but heterogeneous sizes complicate parity |
| **Tiny-ImageNet** | 200 | 64×64 | ⚠️ marginal | ✅ | Research-use | Weak — resolution borderline for JPEG study |
| **CIFAR-10 / 100** | 10 / 100 | 32×32 | ❌ | ✅ | Free (research) | **Excluded** — too small; JPEG QF degenerate |

### 1.3 Recommendation

Adopt **Imagenette** as the natural second benchmark: 10-class scale allows a
direct methodological comparison with Animals-10, full resolution keeps the JPEG
study meaningful, the license is permissive, and it is already class-folder
structured. **Food-101** is the recommended scale-up when the many-class regime
is in scope. Imagenette has since been downloaded and its dataset card +
reproduction pipeline prepared in
[`imagenette-benchmark.md`](imagenette-benchmark.md)
([`scripts/run_imagenette_pipeline.sh`](../scripts/run_imagenette_pipeline.sh));
the pipeline is dataset-agnostic (same steps as
[`reproduction-guide.md`](reproduction-guide.md)). The training/adversarial matrix
has since been **executed end-to-end** (60 trainings + FGSM/PGD scenarios A/B/C +
statistics); the cross-benchmark findings are in
[`cross-dataset-comparison.md`](cross-dataset-comparison.md). **Food-101** remains
the deferred scale-up for the many-class regime.

---

## Part 2 — Other media types (video / audio / detection)

Video, audio, and detection are deferred. A medium enters only when it clears
**all five** gates below — the same rigor as the image cycle, adapted per medium.

### 2.1 Acceptance gates

1. **Methodological.** A controlled protocol analog exists for the medium: fixed
   seeds (split / model-init / augmentation / data-order), explicit `split_id`
   and order id, a frozen preprocessing/augmentation policy, a typed manifest,
   and a parity gate between the uncompressed baseline and the compressed
   variants.
2. **Data.** A documented benchmark with a research-compatible license and a
   hashed input inventory (as in [`datasets.md`](datasets.md)).
3. **Tooling.** A compression pipeline with a configurable quality/quantization
   parameter, covered by tests and a parity check — H.264/HEVC (QP) for video,
   MP3/Opus (bitrate/quality) for audio. Detection additionally needs a
   detection model and detection metrics (mAP, IoU).
4. **Research.** A concrete hypothesis carried over from the image findings that
   is worth testing in the new medium (e.g. does "compress-last wins" from
   scenario A hold under temporal codecs?).
5. **Budget.** Compute and time explicitly approved, so the extension does not
   starve the core image cycle.

### 2.2 Status

All three media remain deferred (see [`PDR.md`](../PDR.md)). This document only
defines the entry bar; no medium is scheduled until its five gates are green.

| Medium | Codecs | Blocking gates | Status |
|---|---|---|---|
| Video | H.264, HEVC (QP) | tooling, data, methodological | Deferred |
| Audio | MP3, Opus | tooling, data, methodological | Deferred |
| Detection | (reuses image codecs) | tooling (model + mAP/IoU), research | Deferred |
