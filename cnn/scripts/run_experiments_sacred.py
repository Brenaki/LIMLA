"""
Grid runner para experimentos Sacred no LIMLA.

Executa combinações de modelo × qualidade × seed × data_order_id,
invocando main_sacred.py com a sintaxe Sacred 'with param=value'.

Idempotência primária: verifica sacred_runs/ por runs já concluídos.
Idempotência secundária (fallback): verifica o CSV existente.

Uso:
    python scripts/run_experiments_sacred.py \\
        --data_dir /caminho/dados \\
        --models MobileNetV2 VGG16 \\
        --train_qualities 1 5 10 \\
        --seeds 42 123 \\
        --data_order_ids 0 1 \\
        --dataset meu_dataset \\
        --skip_existing
"""

import json
import logging
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

# Adiciona o diretório cnn/ ao path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.quality_paths import (
    QualityValue,
    normalize_quality_value,
    quality_tag,
    validate_quality_value,
)


# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging(
    log_dir: Path,
    model: str,
    train_quality: QualityValue,
    seed: int,
    data_order_id: int,
) -> logging.Logger:
    """Configura logging por run."""
    log_dir.mkdir(parents=True, exist_ok=True)
    run_quality = quality_tag(train_quality)
    log_file = log_dir / f"{model}_{run_quality}_seed{seed}_order{data_order_id}.log"

    logger_name = f"{model}_{run_quality}_seed{seed}_order{data_order_id}"
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ─────────────────────────────────────────────────────────────────────────────
# Idempotência
# ─────────────────────────────────────────────────────────────────────────────

def check_sacred_already_run(
    sacred_runs_dir: Path,
    model: str,
    train_quality: QualityValue,
    seed: int,
    data_order_id: int,
) -> bool:
    """
    Verifica se já existe um run Sacred com status COMPLETED para esta combinação.

    Escaneia sacred_runs/*/config.json + run.json.
    """
    if not sacred_runs_dir.exists():
        return False

    for run_dir in sorted(sacred_runs_dir.iterdir()):
        config_file = run_dir / "config.json"
        run_file = run_dir / "run.json"

        if not config_file.exists() or not run_file.exists():
            continue

        try:
            with open(config_file) as f:
                config = json.load(f)
            with open(run_file) as f:
                run_info = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue

        if run_info.get("status") != "COMPLETED":
            continue

        if (
            config.get("model") == model
            and config.get("train_quality") == train_quality
            and config.get("seed") == seed
            and config.get("data_order_id") == data_order_id
        ):
            return True

    return False


def check_csv_already_run(
    csv_path: Path,
    model: str,
    train_quality: QualityValue,
    seed: int,
) -> bool:
    """Fallback: verifica o CSV de resultados para idempotência."""
    if not csv_path.exists():
        return False

    try:
        import pandas as pd

        df = pd.read_csv(csv_path)
        run_id = f"{model}_{quality_tag(train_quality)}_seed{seed}"
        exists = (
            (df["run_id"] == run_id)
            & (df["split"] == "test")
            & (df["epoch_type"] == "best")
            & (df["metric"] == "accuracy")
        ).any()
        return bool(exists)
    except Exception as e:
        print(f"AVISO ao verificar CSV: {e}")
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────────

def run_training_sacred(
    model: str,
    train_quality: QualityValue,
    seed: int,
    data_order_id: int,
    data_dir: str,
    output_dir: str,
    dataset: str = "",
    epochs: int = 50,
    batch_size: int = 32,
    patience: int = 5,
    checkpoint_interval: int = 5,
    attack_type: str = "none",
    attack_epsilon: float = 0.0,
    logger: Optional[logging.Logger] = None,
) -> bool:
    """
    Executa main_sacred.py via subprocess com a sintaxe Sacred 'with'.

    Retorna True se o processo terminou com sucesso.
    """
    log = logger.info if logger else print

    log(
        f"Iniciando: {model} quality={quality_tag(train_quality)} "
        f"seed={seed} order={data_order_id}"
    )

    # main_sacred.py fica em cnn/
    main_sacred_path = Path(__file__).parent.parent / "main_sacred.py"

    cmd = [
        sys.executable,
        str(main_sacred_path),
        "with",
        f"model={model}",
        f"train_quality={train_quality}",
        f"seed={seed}",
        f"data_order_id={data_order_id}",
        f"data_dir={data_dir}",
        f"output_dir={output_dir}",
        f"dataset={dataset}",
        f"epochs={epochs}",
        f"batch_size={batch_size}",
        f"patience={patience}",
        f"checkpoint_interval={checkpoint_interval}",
        f"attack_type={attack_type}",
        f"attack_epsilon={attack_epsilon}",
    ]

    try:
        # Remove console handlers para evitar duplicação
        if logger:
            for handler in logger.handlers[:]:
                if isinstance(handler, logging.StreamHandler) and not isinstance(
                    handler, logging.FileHandler
                ):
                    logger.removeHandler(handler)

        process = subprocess.Popen(
            cmd,
            cwd=Path(__file__).parent.parent,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True,
        )

        tqdm_pattern = re.compile(r".*\|\s*\d+%\|.*\[.*\].*it/s.*")
        tqdm_keywords = ["it/s", "Treinamento:", "Validação:", "Teste:"]
        tqdm_update_count = 0
        ansi_escape = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")

        for line in process.stdout:
            line = line.rstrip()
            if not line:
                continue

            clean_line = ansi_escape.sub("", line)

            is_tqdm = bool(tqdm_pattern.match(clean_line)) or (
                "it/s" in clean_line and ("|" in clean_line or "%" in clean_line)
            ) or (
                any(kw in clean_line for kw in tqdm_keywords)
                and ("%" in clean_line or "it/s" in clean_line)
            )

            if is_tqdm:
                tqdm_update_count += 1
                if logger and tqdm_update_count % 100 == 0:
                    logger.info(clean_line)
            else:
                print(clean_line, flush=True)
                if logger:
                    logger.info(clean_line)

        return_code = process.wait()

        if return_code != 0:
            msg = f"ERRO no treinamento: código de saída {return_code}"
            (logger.error if logger else print)(msg)
            return False

        log("Treinamento concluído com sucesso")
        return True

    except Exception as e:
        msg = f"ERRO ao executar treinamento: {e}"
        (logger.error if logger else print)(msg)
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Grid de experimentos Sacred para o LIMLA"
    )
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Diretório base dos dados comprimidos")
    parser.add_argument("--output_dir", type=str, default="out",
                        help="Diretório de saída para modelos")
    parser.add_argument("--dataset", type=str, default="",
                        help="Nome descritivo do dataset (ex: caltech101)")
    parser.add_argument("--models", type=str, nargs="+",
                        default=["MobileNetV2", "VGG16", "VGG19"],
                        help="Modelos para treinar")
    parser.add_argument("--train_qualities", type=str, nargs="+",
                        default=["1", "5", "10"],
                        help="Qualidades de treino (ex: 1 5 10 original)")
    parser.add_argument("--seeds", type=int, nargs="+",
                        default=[42, 123, 456, 789, 1000],
                        help="Seeds para replicações")
    parser.add_argument("--data_order_ids", type=int, nargs="+",
                        default=[0],
                        help="Offsets de ordem de dados (padrão: [0])")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--checkpoint_interval", type=int, default=5)
    parser.add_argument("--attack_type", type=str, default="none",
                        help="Tipo de ataque adversarial (padrão: none)")
    parser.add_argument("--attack_epsilon", type=float, default=0.0,
                        help="Epsilon do ataque (padrão: 0.0)")
    parser.add_argument("--skip_existing", action="store_true",
                        help="Pula experimentos já concluídos")

    args = parser.parse_args()

    try:
        args.train_qualities = [
            validate_quality_value(normalize_quality_value(q))
            for q in args.train_qualities
        ]
    except ValueError as exc:
        parser.error(str(exc))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log_dir = output_dir / "logs_sacred"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Sacred runs ficam dentro de cnn/
    sacred_runs_dir = Path(__file__).parent.parent / "sacred_runs"

    # CSV path para idempotência de fallback
    csv_path = output_dir.parent / "tabela_resultados.csv"

    print("=" * 60)
    print("GRID DE EXPERIMENTOS SACRED — LIMLA")
    print("=" * 60)
    print(f"Modelos:        {args.models}")
    print(f"Train qualities:{args.train_qualities}")
    print(f"Seeds:          {args.seeds}")
    print(f"Data order IDs: {args.data_order_ids}")
    print(f"Attack type:    {args.attack_type} (ε={args.attack_epsilon})")
    print(f"Sacred runs:    {sacred_runs_dir}")
    print(f"Skip existing:  {args.skip_existing}")
    print("=" * 60 + "\n")

    total = (
        len(args.models)
        * len(args.train_qualities)
        * len(args.seeds)
        * len(args.data_order_ids)
    )
    completed = skipped = failed = 0

    for model in args.models:
        for train_q in args.train_qualities:
            for seed in args.seeds:
                for data_order_id in args.data_order_ids:
                    # Idempotência primária (Sacred)
                    if args.skip_existing and check_sacred_already_run(
                        sacred_runs_dir, model, train_q, seed, data_order_id
                    ):
                        print(
                            f"Pulando {model} {quality_tag(train_q)} "
                            f"seed{seed} order{data_order_id} (Sacred: COMPLETED)"
                        )
                        skipped += 1
                        continue

                    # Idempotência secundária (CSV) — apenas para data_order_id=0
                    if (
                        args.skip_existing
                        and data_order_id == 0
                        and check_csv_already_run(csv_path, model, train_q, seed)
                    ):
                        print(
                            f"Pulando {model} {quality_tag(train_q)} "
                            f"seed{seed} order{data_order_id} (CSV fallback)"
                        )
                        skipped += 1
                        continue

                    logger = setup_logging(log_dir, model, train_q, seed, data_order_id)

                    success = run_training_sacred(
                        model=model,
                        train_quality=train_q,
                        seed=seed,
                        data_order_id=data_order_id,
                        data_dir=args.data_dir,
                        output_dir=args.output_dir,
                        dataset=args.dataset,
                        epochs=args.epochs,
                        batch_size=args.batch_size,
                        patience=args.patience,
                        checkpoint_interval=args.checkpoint_interval,
                        attack_type=args.attack_type,
                        attack_epsilon=args.attack_epsilon,
                        logger=logger,
                    )

                    if success:
                        completed += 1
                    else:
                        failed += 1

                    done = completed + skipped + failed
                    print(
                        f"\nProgresso: {done}/{total} "
                        f"(completos: {completed}, pulados: {skipped}, falhas: {failed})\n"
                    )

    print("=" * 60)
    print("RESUMO FINAL")
    print("=" * 60)
    print(f"Total:     {total}")
    print(f"Completos: {completed}")
    print(f"Pulados:   {skipped}")
    print(f"Falhas:    {failed}")
    print("=" * 60)


if __name__ == "__main__":
    main()
