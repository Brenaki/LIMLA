# Storage and archival

> Canonical English version. Portuguese translation:
> [`docs/i18n/pt/storage-and-archival.md`](i18n/pt/storage-and-archival.md).

This document describes how LIMLA stores its heavy artifacts across disks, what is
regenerable versus irreplaceable, and how to archive the Animals-10 cycle to a
single verified container so its working copies can be cleared — for example to
free space before running a second benchmark
([`imagenette-benchmark.md`](imagenette-benchmark.md)) or a new medium.

## 1. Disk layout

The repository keeps only code, docs, and small CSVs on the primary disk. The
heavy artifacts live on external disks, reached through symlinks in the repo:

| Symlink (in repo) | Target | Content |
|---|---|---|
| `compressed` | `/data/nvme/LIMLA/compressed` | Derived dataset (`original` + q10/q5/q1) + `manifest.vls` |
| `cnn/out` | `/data/hd/LIMLA/out` | Training checkpoints (`best.pt`, `last.pt`) |
| `cnn/sacred_runs` | `/data/hd/LIMLA/sacred_runs` | Per-run Sacred provenance/logs |

`raw-img/` (the raw Animals-10 folder) and the consolidated result CSVs
(`cnn/*.csv`, `cnn/results/`) stay on the primary disk.

## 2. Regenerable vs. irreplaceable

Before deleting anything, classify what you would lose:

| Asset | Typical size | Regenerable? | Notes |
|---|---:|---|---|
| `raw-img/` | ~0.6 GB | Re-downloadable from Kaggle, but **reproduction anchor** | The exact bytes define the 51 skipped/unreadable files (26 179 → 26 128). A different download can shift that set and break split parity. Treat as near-irreplaceable. |
| `compressed/` | ~5 GB | **Yes** — fully derived | Deterministic from `raw-img` (`split_seed=42`) via one `cargo run`. Keep only `manifest.vls` (+`classes.json`) to preserve the exact split contract cheaply. |
| `cnn/out` (checkpoints) | ~18 GB | Yes, but **expensive** | The whole controlled matrix (60 GPU trainings). Adversarial attacks (FGSM/PGD) need the **exact weights**; regenerating is costly. |
| `cnn/sacred_runs` | ~9 GB | No (faithful copy) | Provenance/logs; not recreatable identically. |
| CSVs, `results/`, docs | KB | git-tracked | The scientific output. Safe regardless. |

**Do not "remove everything."** Deleting `raw-img` + checkpoints breaks
reproduction of the exact controlled results (attacks are gradient-based and need
the exact weights; split parity needs the exact source bytes). Archive first.

## 3. Archive the full cycle

[`scripts/archive_limla_full.sh`](../scripts/archive_limla_full.sh) packs
everything into one `.tar.zst` on `/data/hd`. It follows the symlinks (`tar -h`,
`--dereference`) so the archive stores the **real data**, not dangling links —
this is the critical flag; without it the container would be empty of the heavy
artifacts.

```bash
./scripts/archive_limla_full.sh
```

Steps performed:

1. **Preflight** — lists each item with its size and shows free space on the
   destination.
2. **Archive** — `tar -c -h --totals --use-compress-program='zstd -T0 -3'` over
   `raw-img`, `compressed`, `cnn/out`, `cnn/sacred_runs`, `cnn/results`, and the
   result CSVs, writing `/data/hd/LIMLA/archive/LIMLA-full-<STAMP>.tar.zst`.
3. **Verify** — `zstd -t` (validates the whole container), a top-level file list
   (`.filelist`), and a `sha256sum` (`.sha256`).

Override the compression level with `ZSTD_LEVEL=6 ./scripts/archive_limla_full.sh`
(higher = smaller/slower; the `.pt` and JPEG payloads compress little).

## 4. Clean up (only after `ZSTD OK`)

The script **does not delete anything**; it prints the cleanup commands. Run them
yourself only after the verification prints `ZSTD OK`:

```bash
rm -rf /data/nvme/LIMLA/compressed/*      # ~5 GB, keeps the folder + symlink
rm -rf /data/hd/LIMLA/out/*               # ~18 GB checkpoints
rm -rf /data/hd/LIMLA/sacred_runs/*       # ~9 GB provenance
rm -rf raw-img/*                          # ~0.6 GB raw
```

Deleting the **contents** (not the directories) preserves the symlinks, so the
pipeline works after a restore or a regeneration without reconfiguring links.

## 5. Restore

```bash
cd /home/cbnk/Documents/github/LIMLA
tar -x -I zstd -f /data/hd/LIMLA/archive/LIMLA-full-<STAMP>.tar.zst
```

On restore the dereferenced entries extract as **real directories** (`compressed/`,
`cnn/out`, `cnn/sacred_runs`) in place of the symlinks; re-create the symlinks
afterward if you want the external-disk layout back. Keep the `.sha256` next to
the archive as the integrity record.

## 6. Free-space guidance for expansion

The bottleneck is **not** the Animals-10 cycle. At time of writing `/data/hd` has
~277 GB free, `/data/nvme` ~38 GB, primary ~33 GB. Adding a second **image**
benchmark (Imagenette raw ~1.5 GB + derived variants a few GB) fits on `/data/hd`
with no cleanup — the Imagenette pipeline defaults its output there. Only a new
**medium** (video/audio, hundreds of GB) would justify archiving and clearing
Animals-10, and those are deferred by criteria
([`expansion-criteria.md`](expansion-criteria.md) §2).

## 7. Related documents

- [`imagenette-benchmark.md`](imagenette-benchmark.md) — second benchmark whose
  output lands on `/data/hd`, independent of the Animals-10 working copies.
- [`reproduction-guide.md`](reproduction-guide.md) — the cycle that produced the
  archived artifacts.
- [`datasets.md`](datasets.md) — Animals-10 dataset card and integrity inventory.
