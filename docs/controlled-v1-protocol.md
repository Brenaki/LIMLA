# Experimental protocol `controlled-v1`

> Canonical English version. Portuguese translation:
> [`docs/i18n/pt/controlled-v1-protocol.md`](i18n/pt/controlled-v1-protocol.md).

This document freezes the scientific protocol used in LIMLA's image experiments.
It is normative: a result that diverges from these rules cannot be published as
an official `controlled-v1` result.

## 1. Scope

The protocol covers image classification on the Animals-10 dataset, comparison
across four image qualities, clean training, and clean or adversarial
evaluation. Audio and video are out of the immediate scope.

The technical pilot uses MobileNetV2. The official matrix also includes VGG16
and VGG19, but only after the data, reproducibility, and traceability gates are
satisfied.

## 2. Dataset and qualities

The dataset is Animals-10. The identity unit of a sample is the class-qualified
`stem`, in the form `{class}/{stem}`. Full documentation of the base is in
[`datasets.md`](datasets.md).

The controlled qualities are:

| Quality | Definition |
|---|---|
| `original` | Controlled baseline: uses the same geometric pipeline as the compressed qualities, omits only the JPEG quantization, and is saved losslessly. It is not the raw or "pure" image from the dataset. |
| `q10` | JPEG output at quality factor 10. |
| `q5` | JPEG output at quality factor 5. |
| `q1` | JPEG output at quality factor 1. |

The four qualities must contain exactly:

- the same stems;
- the same label per stem;
- the same split per stem;
- the same `n_train`, `n_val`, and `n_test` values.

A divergence in any of these items invalidates the controlled dataset and blocks
official training, evaluation, and attacks.

## 3. Manifest and split

The canonical split is 80% train, 10% validation, and 10% test, declared once in
`manifest.vls` and shared by all qualities.

| Field | Canonical value |
|---|---:|
| `split_id` | `1` |
| `split_seed` | `42` |
| train | `0.8` |
| validation | `0.1` |
| test | `0.1` |

The split must be done by `{class}/{stem}`. It is not allowed to recompute the
split per quality, infer it from the directory structure, or select another
manifest run during a comparison.

The SHA-256 of `manifest.vls` must be recorded in every run. Changing the
manifest creates a different experimental set, even if `split_id` stays equal to
`1`.

## 4. Sources of randomness

The protocol separates four independent seeds:

| Seed | Value | Responsibility | Varies with `data_order_id`? |
|---|---:|---|---|
| `split_seed` | `42` | Split generation in the manifest. | No |
| `model_init_seed` | `42` | Model initialization. | No |
| `augmentation_seed` | `42` | Crop, flip, and other augmentation decisions. | No |
| `data_order_seed` | `42 + data_order_id * 1000` | Presentation order of the training samples. | Yes |

The authorized order sets are:

- technical pilot: `data_order_id in {0, 1}`;
- official result: `data_order_id in {0, 1, 2, 3, 4}`;
- ten orders: future extension only, conditioned on the compute budget.

Varying `data_order_id` must change only the presentation sequence of the
training samples. It cannot change split, initial weights, augmentation, crop,
flip, worker seed, validation, or test.

## 5. Augmentation `v1`

The training policy is versioned as `augmentation_policy=v1`:

1. resize to 256;
2. crop 224 x 224;
3. horizontal flip with probability 0.5;
4. conversion to tensor;
5. ImageNet normalization.

Random decisions are deterministic per sample and epoch:

```text
augmentation_key = hash(stem + augmentation_seed + epoch)
```

The hash must be stable across processes and machines; the algorithm and the key
serialization must be versioned with the policy. For the same stem, seed, and
epoch, crop and flip must be identical, regardless of `data_order_id`.
Augmentation may change between epochs.

Validation and test do not use random augmentation.

## 6. Metrics

All metrics must be computed over the same sample set and recorded per model,
train quality, test quality, `split_id`, and `data_order_id`.

### 6.1 Clean metrics

- **Accuracy:** proportion of correct predictions.
- **Loss:** mean of the loss function used in evaluation, currently
  cross-entropy.
- **Precision:** macro average of per-class precision, with explicit handling of
  division by zero.
- **Recall:** macro average of per-class recall, with explicit handling of
  division by zero.
- **F1 macro:** unweighted mean of each class's F1.

### 6.2 Adversarial metrics

- **Robust Accuracy:** accuracy on the samples after the attack.
- **TASR:** attack success rate among the samples correctly classified in the
  clean set:

  ```text
  TASR = n(clean_correct and adversarial_wrong) / n(clean_correct)
  ```

- **DeltaAcc:** absolute accuracy degradation:

  ```text
  DeltaAcc = clean_accuracy - robust_accuracy
  ```

When accuracies are reported as percentages, `DeltaAcc` is expressed in
percentage points. If there are no correctly classified samples in the clean
set, TASR must be recorded as undefined, never as zero.

## 7. Train x test matrix

Each model trained on one quality must be evaluated on all four qualities:

```text
train_quality in {original, q10, q5, q1}
test_quality  in {original, q10, q5, q1}
```

| train \ test | `original` | `q10` | `q5` | `q1` |
|---|---|---|---|---|
| `original` | homogeneous | heterogeneous | heterogeneous | heterogeneous |
| `q10` | heterogeneous | homogeneous | heterogeneous | heterogeneous |
| `q5` | heterogeneous | heterogeneous | homogeneous | heterogeneous |
| `q1` | heterogeneous | heterogeneous | heterogeneous | homogeneous |

The diagonal measures the homogeneous scenario `Qx -> Qx`. The other 12 cells
measure heterogeneous generalization `Qx -> Qy`.

For MobileNetV2, the pilot produces 8 controlled trainings (4 qualities x 2
orders) and 32 clean evaluations (8 models x 4 test qualities). The official
result produces 20 trainings and 80 evaluations per architecture.

## 8. Officialness and technical validation

### 8.1 Official result

A result is official only when all of the items below are true:

- the model was trained with `protocol=controlled-v1`;
- the dataset passed the stem, split, and count parity checks;
- `manifest.vls`, `split_id=1` were used and the manifest hash was recorded;
- the four seeds were recorded and respect the values in this document;
- augmentation is recorded as the deterministic `v1` policy;
- the matrix uses `data_order_id in {0, 1, 2, 3, 4}`;
- full provenance is present in Sacred and in the tabular files;
- the run finished with state `COMPLETED`, without silent data overwrite.

The pilot with `data_order_id in {0, 1}` may use all of the `controlled-v1`
infrastructure, but remains a technical pilot and does not replace the official
aggregation with five orders.

### 8.2 Technical validation

Legacy models, results without the `protocol=controlled-v1` stamp, legacy
folder-mode, and runs without full provenance serve only for technical
validation. They can verify integration, numerical sanity, and ART operation,
but cannot be mixed with the official table nor used as final evidence.

## 9. Reproduction guide

This section fixes the reproduction **rules**, in the order in which the gates
must be satisfied. Do not advance when a gate fails. For the concrete,
already-executed walkthrough — with the real commands and the produced artifacts
— see [`reproduction-guide.md`](reproduction-guide.md).

### Step 1 - Fix code and environment

Record the commit used and install the locked Rust and Python environments:

```bash
git rev-parse HEAD
cargo --version
cd cnn
uv sync --frozen
uv run python --version
cd ..
```

Also record the operating system, accelerator, driver version, and CUDA or ROCm
version, when applicable.

### Step 2 - Prepare Animals-10

Organize the source as one folder per class and preserve the stems. Record the
download provenance, the class list, the number of files per class, and a hashed
inventory of the input files. Do not rename samples between runs.

Example of a variable used in the following commands:

```bash
export ANIMALS10_DIR=/path/animals10/raw-img
export CONTROLLED_DATA_DIR=/path/animals10/controlled-v1
```

### Step 3 - Generate the four qualities and the manifest

Generate the four qualities in the same run, with an 80/10/10 split and
`split_seed=42`. The Rust interface is semantically equivalent to:

```bash
cargo run --release -- \
  --path "$ANIMALS10_DIR" \
  --train 0.8 \
  --val 0.1 \
  --test 0.1 \
  --quality "original,10,5,1" \
  --output "$CONTROLLED_DATA_DIR" \
  --runs 1
```

The generated run must be `split_id=1`, use `split_seed=42`, and produce
`manifest.vls` with typed records for `original`, `q10`, `q5`, and `q1`.

### Step 4 - Validate the data gate

Before training:

1. confirm that the four sets of `{class}/{stem}` are identical;
2. confirm that each stem belongs to the same split across all qualities;
3. confirm identical `n_train`, `n_val`, and `n_test` per quality;
4. confirm no overlap between train, validation, and test;
5. record the manifest hash.

```bash
sha256sum "$CONTROLLED_DATA_DIR/manifest.vls"
cd cnn
uv run pytest tests -q
cd ..
```

Any failure blocks the following steps.

### Step 5 - Run the MobileNetV2 pilot

The pilot uses a single scientific configuration, varying only the train
quality, test quality, and `data_order_id`:

```text
protocol = controlled-v1
model = MobileNetV2
manifest_path = $CONTROLLED_DATA_DIR/manifest.vls
split_id = 1
split_seed = 42
model_init_seed = 42
augmentation_seed = 42
augmentation_policy = v1
train_quality = original | q10 | q5 | q1
test_quality = original | q10 | q5 | q1
data_order_id = 0 | 1
data_order_seed = 42 + data_order_id * 1000
```

The idempotent runner materializes the 32 evaluation cells and skips only runs
provably finished for the same full key.

### Step 6 - Audit traceability

For each run, check in Sacred and in the CSV:

- code commit;
- manifest path and SHA-256;
- `protocol`, model, train and test qualities;
- `split_id`, `data_order_id`, and the four seeds;
- augmentation policy and its version;
- hyperparameters, final state, and checkpoint path;
- clean metrics per split.

Incomplete runs or runs missing these fields must be re-executed, not filled in
manually.

### Step 7 - Scale to the official result

After validating the pilot, run the same matrix with
`data_order_id in {0, 1, 2, 3, 4}`. Do not change hyperparameters, split, or
augmentation policy simultaneously. Aggregate results across orders only after
also preserving the individual values.

### Step 8 - Adversarial evaluation

FGSM and PGD attacks enter only after the data, reproducibility, and controlled
runner gates. Legacy models may be used to technically validate the ART wrapper,
with that classification made explicit. Official adversarial metrics require
`protocol=controlled-v1` checkpoints and the five official orders.

## 10. Publication checklist

- [ ] Dataset identified as Animals-10 and input inventory preserved.
- [ ] `original`, `q10`, `q5`, and `q1` have identical stems, splits, and counts.
- [ ] `manifest.vls`, `split_id=1`, and SHA-256 recorded.
- [ ] Four independent seeds recorded.
- [ ] Deterministic `v1` augmentation recorded.
- [ ] Complete 4 x 4 matrix for each declared order.
- [ ] Five `data_order_id` present for the official result.
- [ ] Clean and adversarial metrics use the definitions in this document.
- [ ] Technical results are separated from official ones.
- [ ] Audio and video were not included in this cycle.
