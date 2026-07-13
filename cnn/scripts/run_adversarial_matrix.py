#!/usr/bin/env python
"""
Driver idempotente da matriz adversarial (Issue #12, Marco M5).

Itera os checkpoints controlled-v1 em `out/` e, por checkpoint, dispara:
  1. FGSM standalone  (`evaluate_adversarial.py`)      → validação técnica
  2. PGD cenários A/B/C (`run_adversarial_scenarios.py`) → oficial

Design (convencional): cada modelo é atacado no **próprio split de teste da
qualidade que treinou** — `attack_quality = train_quality` e a qualidade do
split limpo (`--quality`) = `train_quality`. A variação de `data_order_id` dá as
réplicas para a ANOVA.

Idempotência: cada script de ataque anexa linhas com a coluna `checkpoint`. Antes
de rodar, o driver lê os CSVs de saída e **pula** qualquer checkpoint já presente
(por tipo de ataque). Seguro reexecutar após interrupções.

Piloto (padrão): `--data_order_ids 0` ⇒ 12 checkpoints (3 modelos × 4 qualidades).
Oficial completo: `--data_order_ids 0 1 2 3 4` ⇒ 60 checkpoints.

Exemplo (piloto):
    python scripts/run_adversarial_matrix.py \
        --data_dir ../compressed --manifest ../compressed/manifest.vls \
        --output_dir out --data_order_ids 0
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Set, Tuple

# scripts/ vive fora do pacote src — insere a raiz do cnn/ no path.
_CNN_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_CNN_ROOT))

from src.data.quality_paths import normalize_quality_value, quality_tag  # noqa: E402

DEFAULT_MODELS = ["MobileNetV2", "VGG16", "VGG19"]
DEFAULT_TRAIN_QUALITIES = ["original", "10", "5", "1"]


def checkpoint_dir_name(model: str, train_quality: str, seed: int, order: int) -> str:
    """Nome do diretório do checkpoint: {model}_{qtag}_seed{seed}_order{order}."""
    qtag = quality_tag(normalize_quality_value(train_quality))
    return f"{model}_{qtag}_seed{seed}_order{order}"


def enumerate_cells(
    models: List[str],
    train_qualities: List[str],
    orders: List[int],
) -> List[Tuple[str, str, int]]:
    """Produto cartesiano (model, train_quality, order) — uma célula por checkpoint."""
    return [
        (model, tq, order)
        for model in models
        for tq in train_qualities
        for order in orders
    ]


def load_done_checkpoints(csv_path: Path) -> Set[str]:
    """
    Lê a coluna `checkpoint` de um CSV de saída e retorna o conjunto de caminhos
    já processados. CSV inexistente ou sem a coluna ⇒ conjunto vazio.
    """
    if not csv_path.exists():
        return set()
    done: Set[str] = set()
    with open(csv_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "checkpoint" not in reader.fieldnames:
            return set()
        for row in reader:
            ckpt = row.get("checkpoint")
            if ckpt:
                done.add(ckpt)
    return done


def build_fgsm_cmd(args, checkpoint: str, model: str, train_quality: str) -> List[str]:
    return [
        sys.executable, str(_CNN_ROOT / "scripts" / "evaluate_adversarial.py"),
        "--model", model,
        "--checkpoint", checkpoint,
        "--data_dir", args.data_dir,
        "--manifest", args.manifest,
        "--split_id", str(args.split_id),
        "--quality", train_quality,
        "--epsilons", args.fgsm_epsilons,
        "--batch_size", str(args.batch_size),
        "--num_workers", str(args.num_workers),
        "--device", args.device,
        "--output", args.fgsm_output,
    ]


def build_pgd_cmd(
    args, checkpoint: str, model: str, train_quality: str, order: int
) -> List[str]:
    return [
        sys.executable, str(_CNN_ROOT / "scripts" / "run_adversarial_scenarios.py"),
        "--model", model,
        "--checkpoint", checkpoint,
        "--data_dir", args.data_dir,
        "--manifest", args.manifest,
        "--split_id", str(args.split_id),
        "--quality", train_quality,
        "--attack", "pgd",
        "--epsilons", args.epsilons,
        "--jpeg_qualities", args.jpeg_qualities,
        "--scenarios", args.scenarios,
        "--train_quality", train_quality,
        "--attack_quality", train_quality,
        "--data_order_id", str(order),
        "--protocol", args.protocol,
        "--pgd_max_iter", str(args.pgd_max_iter),
        "--pgd_eps_step", str(args.pgd_eps_step),
        "--batch_size", str(args.batch_size),
        "--num_workers", str(args.num_workers),
        "--device", args.device,
        "--output", args.pgd_output,
    ]


def _resolve_checkpoint(output_dir: Path, model, tq, seed, order, ckpt_file) -> Optional[str]:
    """Caminho do checkpoint se existir; senão None (treino ausente/incompleto)."""
    path = output_dir / checkpoint_dir_name(model, tq, seed, order) / ckpt_file
    return str(path) if path.exists() else None


def _run(cmd: List[str], dry_run: bool) -> bool:
    print("  $", " ".join(cmd))
    if dry_run:
        return True
    return subprocess.run(cmd, cwd=str(_CNN_ROOT)).returncode == 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Driver da matriz adversarial (FGSM + PGD A/B/C).")
    parser.add_argument("--data_dir", required=True, help="Base dos dados (../compressed)")
    parser.add_argument("--manifest", required=True, help="../compressed/manifest.vls")
    parser.add_argument("--output_dir", default="out", help="Onde vivem os checkpoints")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--train_qualities", nargs="+", default=DEFAULT_TRAIN_QUALITIES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split_id", type=int, default=1)
    parser.add_argument("--data_order_ids", nargs="+", type=int, default=[0],
                        help="Piloto: 0. Oficial completo: 0 1 2 3 4")
    parser.add_argument("--checkpoint_file", default="best.pt", help="best.pt | last.pt")
    # Ataques
    parser.add_argument("--epsilons", default="4,8", help="PGD: numeradores k/255")
    parser.add_argument("--jpeg_qualities", default="10,5,1",
                        help="Fatores JPEG p/ cenários A/B (q5 incluído: melhor compromisso de robustez)")
    parser.add_argument("--scenarios", default="A,B,C")
    parser.add_argument("--fgsm_epsilons", default="1,2,4,8", help="FGSM: numeradores k/255")
    parser.add_argument("--protocol", default="controlled-v1")
    parser.add_argument("--pgd_max_iter", type=int, default=10)
    parser.add_argument("--pgd_eps_step", type=float, default=2 / 255)
    # Toggles
    parser.add_argument("--no_fgsm", action="store_true", help="Pula a validação FGSM")
    parser.add_argument("--no_pgd", action="store_true", help="Pula o PGD oficial")
    parser.add_argument("--no_skip_existing", action="store_true",
                        help="Não pula checkpoints já presentes nos CSVs")
    parser.add_argument("--dry_run", action="store_true", help="Só imprime os comandos")
    # Saídas / execução
    parser.add_argument("--fgsm_output", default="adversarial_fgsm.csv")
    parser.add_argument("--pgd_output", default="adversarial_scenarios.csv")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    cells = enumerate_cells(args.models, args.train_qualities, args.data_order_ids)
    skip_existing = not args.no_skip_existing
    fgsm_done = load_done_checkpoints(Path(args.fgsm_output)) if skip_existing else set()
    pgd_done = load_done_checkpoints(Path(args.pgd_output)) if skip_existing else set()

    print("=" * 60)
    print("DRIVER ADVERSARIAL — FGSM (validação) + PGD A/B/C (oficial)")
    print("=" * 60)
    print(f"Modelos:         {args.models}")
    print(f"Train qualities: {args.train_qualities}")
    print(f"Ordens:          {args.data_order_ids}")
    print(f"Checkpoints:     {len(cells)}  (arquivo: {args.checkpoint_file})")
    print(f"FGSM:            {'OFF' if args.no_fgsm else args.fgsm_epsilons} → {args.fgsm_output}")
    print(f"PGD:             {'OFF' if args.no_pgd else f'eps={args.epsilons} jpeg={args.jpeg_qualities} cen={args.scenarios}'} → {args.pgd_output}")
    print(f"Skip existing:   {skip_existing}")
    print("=" * 60)

    n_fgsm = n_pgd = n_skip = n_missing = n_fail = 0
    for model, tq, order in cells:
        checkpoint = _resolve_checkpoint(
            output_dir, model, tq, args.seed, order, args.checkpoint_file
        )
        label = checkpoint_dir_name(model, tq, args.seed, order)
        if checkpoint is None:
            print(f"[AUSENTE] {label} — sem {args.checkpoint_file}, pulando")
            n_missing += 1
            continue

        print(f"\n[{label}]")
        if not args.no_fgsm:
            if skip_existing and checkpoint in fgsm_done:
                print("  FGSM já feito — pula")
                n_skip += 1
            elif _run(build_fgsm_cmd(args, checkpoint, model, tq), args.dry_run):
                n_fgsm += 1
            else:
                print("  FGSM FALHOU")
                n_fail += 1
        if not args.no_pgd:
            if skip_existing and checkpoint in pgd_done:
                print("  PGD já feito — pula")
                n_skip += 1
            elif _run(build_pgd_cmd(args, checkpoint, model, tq, order), args.dry_run):
                n_pgd += 1
            else:
                print("  PGD FALHOU")
                n_fail += 1

    print("\n" + "=" * 60)
    print(f"FGSM ok: {n_fgsm} | PGD ok: {n_pgd} | pulados: {n_skip} | "
          f"ausentes: {n_missing} | falhas: {n_fail}")
    print("=" * 60)
    if n_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
