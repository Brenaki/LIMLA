# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

LIMLA (Lossy Impact on Machine Learning Algorithms) is a research project measuring how lossy
compression (currently JPEG) degrades CNN image-classification performance, building toward
adversarial-robustness experiments. It has **two coupled components**:

1. **Rust compression pipeline** (repo root, `src/`) — reads a class-folder image dataset, applies
   JPEG compression at multiple quality factors, and emits a flat per-quality directory tree plus a
   `manifest.vls` describing train/val/test splits.
2. **Python CNN trainer** (`cnn/`) — trains/evaluates torchvision models (MobileNetV2, VGG16, VGG19)
   on the pipeline's output, following Clean Architecture.

The Rust `run` subcommand shells out to the Python trainer (`src/training/mod.rs` runs
`cd cnn && source .venv/bin/activate && python main.py ...`), so the `run` path requires `cnn/.venv`
to already exist. Only the **first** numeric JPEG quality is forwarded to the CNN in that path.

## Commands

### Rust pipeline (repo root)
```bash
cargo build --release
cargo test                       # all tests
cargo test test_compress_jpeg    # single test by name
# run pipeline only (compress + write manifest.vls):
cargo run --release -- --path ./dataset --quality "original,1,5,10" --output ./compressed --runs 3
# compress then auto-train via the Python CNN:
cargo run --release -- --path ./dataset --quality "1,5,10" --output ./compressed run --model MobileNetV2 --epochs 50
```
CLI flag quirk: `--train`'s short flag is `-r` (not `-t`), because `-t` is `--test`. See `src/cli.rs`.

### Python CNN (`cnn/`)
```bash
uv sync                                  # install (uses ROCm PyTorch index by default — AMD GPU)
uv run pytest tests/ -v                  # all tests
uv run pytest tests/test_manifest_dataset.py::test_name -v   # single test
python main.py --model MobileNetV2 --data_dir ../compressed --quality 1 \
    --manifest ../compressed/manifest.vls --run 1 --epochs 50   # manifest mode (preferred)
python main_sacred.py with model=VGG16 train_quality=5 seed=123   # Sacred-tracked entry point
```
`main.py` uses argparse; `main_sacred.py` mirrors it but takes config via Sacred `with key=value` and
logs runs to `sacred_runs/`. Both still write the same CSVs (backward-compatible).

## Architecture notes that span files

### The manifest is the coupling contract
`manifest.vls` (TOML) is how Rust hands splits to Python. It uses a **typed quality schema** —
`[[quality]]` entries of `{id, kind, path, quality_factor}` (`kind` is `"original"` or `"jpeg"`) plus
`[[run]]` entries listing `train`/`val`/`test` as `class/stem` paths. Changing this format is a
breaking change on both sides. Rust writes it in `src/manifest/{builder,writer}.rs`; Python reads it
in `cnn/src/data/{manifest_dataset,quality_paths}.py`. Quality values flow as either an `int`
(1–100) or the string `'original'` throughout — `normalize_quality_value`/`validate_quality_value`/
`quality_tag` in `quality_paths.py` are the canonical converters.

### Two data-loading modes (both live in `cnn/src/data/dataloader.py`)
- **Manifest mode** (`--manifest`, preferred): splits come from `manifest.vls`; images are stored
  flat as `{quality.path}/{class}/{stem}.{ext}`. Guarantees the *same* split across all qualities.
- **Folder mode** (legacy, no `--manifest`): splits are encoded in directory names, e.g.
  `q1/train/class/…`. `main.py` auto-detects available test qualities by scanning folders.
Never assume one mode — most `create_*` functions and `main.py` branch on `args.manifest`.

### The `original` quality is a controlled baseline, not raw input
`original` is produced by the *same geometric pipeline* as the JPEG variants, saved losslessly as
**PNG**, skipping only JPEG quantization (`src/image/compressor.rs::save_original`). The goal is
byte-for-byte parity of stems/counts/splits with the compressed variants so it can serve as the
control in adversarial experiments. Parity is enforced by tests — do not "optimize" original
generation in a way that diverges from the JPEG path.

### CNN Clean Architecture layers (`cnn/src/`)
`domain/` (entities, `ModelType`/`SUPPORTED_MODELS`, interfaces) → `data/` (datasets, dataloaders,
path resolution) → `use_cases/` (`train.py`, `early_stopping.py`) → `infrastructure/`
(`model_builder.py`, `checkpoint.py`, `sacred_experiment.py`) → `presentation/` (`cli.py`,
`progress.py`). Models use transfer learning with **frozen `features`** and a replaced `classifier`
head; add new architectures in both `domain/models.py` (the enum) and `model_builder.py`.

### Checkpointing & resume
Training auto-resumes from `{output_dir}/{model}_{qtag}[_seed{n}]/last.pt` if present; corrupt
checkpoints are quarantined (renamed) and fall back to `best.pt` rather than crashing. `best.pt` is
lowest val_loss, `last.pt` is most recent. Results append to consolidated long-format CSVs.

## Engineering standards (required)

- **Test coverage must stay above 80% across the whole project** (Rust + Python combined). New
  functional code ships with tests; do not merge changes that drop total coverage below 80%.
- **Design philosophy**: SOLID principles and Clean Architecture (already reflected in `cnn/src/`
  layering), guided by:
  - **Martin Fowler — _Refactoring_**: prefer small, behavior-preserving refactors backed by tests;
    remove duplication and improve names/structure continuously rather than in big rewrites.
  - **Kent Beck — TDD**: red → green → refactor. Write the failing test first, make it pass, then
    clean up.
  - **Eric Evans — DDD**: keep the domain layer (`cnn/src/domain/`) expressive and dependency-free;
    use a ubiquitous language (`quality`, `manifest`, `run`, `split`, `original`) consistently across
    Rust and Python.

## Conventions

- **Code comments and docstrings in the `cnn/` Python code are written in Brazilian Portuguese.**
  Match that when editing Python; Rust comments are in English.
- Reproducibility is a first-class concern: seeding flows through `set_seed`, DataLoader
  `worker_init_fn`, and `torch.Generator`. The in-progress `controlled-v1` protocol (see below) splits
  randomness into independent seeds — preserve seed plumbing when refactoring training code.
- CI (`.github/workflows/`): `rust.yml` runs `cargo build`+`cargo test`; `python.yml` runs
  `pytest tests/` on Python 3.11 with **CPU** PyTorch. Keep tests runnable without a GPU.

## Project context lives in ai-memory (OpenSpec retired)

OpenSpec is no longer used (retired 2026-12-09). Decisions, architecture notes, results, procedures
and gotchas are kept in the ai-memory server (project `brenaki-limla`). Query it before designing or
changing anything; start with `project/visao-geral.md`, which links to the other pages. The
`openspec/` folder on disk is a gitignored historical archive only.

The IC cycle (`controlled-v1`: typed manifest, controlled `original` baseline, four seeds,
deterministic augmentation, Sacred traceability, train×test matrix runner, ART FGSM/PGD with
scenarios A/B/C) is complete on Animals-10 and Imagenette. The project is now being extended into
the author's TCC: new image architectures and codecs, then audio, then video. The TCC plan and its
decisions are recorded in ai-memory. `PDR.md` and `ROADMAP.md` hold the IC research plan and
schedule.
