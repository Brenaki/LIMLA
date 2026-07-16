# Experiment reproduction guide

> Canonical English version. Portuguese translation:
> [`docs/i18n/pt/reproduction-guide.md`](i18n/pt/reproduction-guide.md).

This is the concrete, end-to-end walkthrough that reproduces the `controlled-v1`
image cycle, with the **actual commands** and the artifacts they produce. The
normative rules and gates live in
[`controlled-v1-protocol.md`](controlled-v1-protocol.md); the dataset is
documented in [`datasets.md`](datasets.md). Do not advance past a step whose gate
fails.

Rust commands run from the repo root; CNN commands run from `cnn/` with the uv
environment (`uv run …`).

## 0. Environment

Record the exact code and environment so a run is reproducible.

```bash
git rev-parse HEAD          # code commit
cargo --version
cd cnn && uv sync --frozen  # locked Python env (ROCm PyTorch by default)
uv run python --version
cd ..
```

Also record OS, accelerator, driver, and CUDA/ROCm version.

**Storage note.** In this repository, the heavy outputs are symlinks to external
disks: `cnn/out` → checkpoints, `cnn/sacred_runs` → Sacred logs, `compressed` →
the derived dataset. The CSVs stay local under `cnn/`.

## 1. Generate the dataset (Rust)

Derive the four qualities and the typed manifest from the raw Animals-10 folder
in a single run (80/10/10 split, `split_seed=42`):

```bash
cargo build --release
cargo run --release -- \
    --path ./raw-img \
    --quality "original,1,5,10" \
    --output ./compressed \
    --runs 1
```

Produces `compressed/{original,q1,q5,q10}/{class}/{stem}` (flat, manifest mode)
plus `compressed/manifest.vls` with typed `[[quality]]` records
(`{id, kind, path, quality_factor}`) and one `[[run]]` (`split_id=1`).

## 2. Parity gate

The `original` baseline must match the JPEG variants stem-for-stem. Enforce it
before training:

```bash
cargo test                       # includes stem/count/split parity tests
sha256sum compressed/manifest.vls
cd cnn && uv run pytest tests/   # controlled-v1 Python suite
cd ..
```

Any failure blocks the following steps. Expected population: `n_train=20898`,
`n_val=2608`, `n_test=2622` (26 128 total), identical across all four qualities.

## 3. Pilot (MobileNetV2, orders 0–1)

Validate the protocol on the cheapest configuration before the full matrix:

```bash
cd cnn
uv run python scripts/run_experiments_sacred.py \
    --data_dir ../compressed --manifest ../compressed/manifest.vls \
    --output_dir out --dataset animals10 --pilot --skip_existing
```

`--pilot` ⇒ MobileNetV2, seed 42, `split_id=1`, `data_order_id ∈ {0,1}`,
qualities `original,10,5,1`. Each training evaluates all four test qualities in
one pass (homogeneous + heterogeneous). Re-running with `--skip_existing` must
skip everything (idempotence check).

## 4. Official matrix (3 models × 4 qualities × 5 orders = 60 trainings)

```bash
cd cnn
uv run python scripts/run_experiments_sacred.py \
    --data_dir ../compressed --manifest ../compressed/manifest.vls \
    --output_dir out --dataset animals10 \
    --models MobileNetV2 VGG16 VGG19 \
    --train_qualities original 10 5 1 \
    --seeds 42 --split_id 1 --data_order_ids 0 1 2 3 4 \
    --skip_existing
```

Reuses the pilot runs. Idempotent (`--skip_existing`): safe to re-run after
interruptions; run in batches if the GPU budget requires. Checkpoints land in
`out/{model}_{qtag}_seed42_order{n}/` (`best.pt` = lowest val_loss, `last.pt` =
most recent). Clean results append to the consolidated long-format CSV.

## 5. Adversarial matrix (FGSM technical + PGD A/B/C official)

The driver attacks the **manifest test split** of all 60 checkpoints in one call:

```bash
cd cnn
uv run python scripts/run_adversarial_matrix.py \
    --data_dir ../compressed --manifest ../compressed/manifest.vls \
    --output_dir out \
    --models MobileNetV2 VGG16 VGG19 \
    --train_qualities original 10 5 1 \
    --seed 42 --split_id 1 --data_order_ids 0 1 2 3 4 \
    --fgsm_epsilons 1,2,4,8 --epsilons 4,8 \
    --jpeg_qualities 10,5,1 --scenarios A,B,C \
    --protocol controlled-v1
```

- **FGSM** (`--fgsm_epsilons 1,2,4,8`) → `adversarial_fgsm.csv`,
  `result_kind=technical-validation` (single-step sanity, 240 rows).
- **PGD** (`--epsilons 4,8`, scenarios A/B/C, `--protocol controlled-v1` ⇒
  `kind=official`) → `adversarial_scenarios.csv` (840 rows). Scenario A =
  attack→compress; B = compress→attack; C = cross-quality.

Use `--dry_run` to print the per-checkpoint commands without executing, and
`--no_fgsm` / `--no_pgd` to run only one family. Individual checkpoints can also
be attacked directly with `scripts/evaluate_adversarial.py` (FGSM) or
`scripts/run_adversarial_scenarios.py` (PGD).

## 6. Statistical analysis

```bash
cd cnn
uv run python scripts/analyze_adversarial_stats.py \
    --fgsm_csv adversarial_fgsm.csv \
    --pgd_csv adversarial_scenarios.csv \
    --output_dir results/adversarial --eps_k 4
```

One-way ANOVA per scientific question, with a Levene-gated post-hoc (Tukey HSD
for homogeneous variances, Games-Howell otherwise). Writes
`results/adversarial/tables/adversarial_anova.csv` (13 questions) and
`adversarial_posthoc.csv` (48 comparisons). Findings are interpreted in
[`adversarial-robustness-controlled-v1.md`](adversarial-robustness-controlled-v1.md).

## 7. Artifacts produced

| Artifact | Content |
|---|---|
| `compressed/manifest.vls` | Typed quality schema + split (`split_id=1`). |
| `compressed/{original,q1,q5,q10}/` | Four derived qualities (parity-checked). |
| `cnn/out/{model}_{qtag}_seed42_order{n}/` | Checkpoints (`best.pt`, `last.pt`). |
| `cnn/sacred_runs/` | Per-run provenance (manifest hash, four seeds, protocol). |
| `cnn/tabela_resultados.csv` | Clean train×test results (long format). |
| `cnn/adversarial_fgsm.csv` | FGSM technical validation (240 rows). |
| `cnn/adversarial_scenarios.csv` | PGD official A/B/C (840 rows). |
| `cnn/results/adversarial/tables/` | ANOVA + post-hoc tables. |

## 8. Related documents

- [`controlled-v1-protocol.md`](controlled-v1-protocol.md) — normative rules and
  gates (the "what must be true").
- [`datasets.md`](datasets.md) — Animals-10 dataset card.
- [`adversarial-robustness-controlled-v1.md`](adversarial-robustness-controlled-v1.md)
  — interpretation of the adversarial results.
- [`expansion-criteria.md`](expansion-criteria.md) — criteria for adding new
  benchmarks or media.
