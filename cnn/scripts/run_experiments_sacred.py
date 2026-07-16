"""
Runner idempotente da matriz treino × teste (protocolo controlled-v1).

Executa a matriz `train_quality × test_quality` para cada `(model, seed,
split_id, data_order_id)`, invocando main_sacred.py com a sintaxe Sacred
'with param=value'. Cada célula da matriz é

    (model, train_quality, test_quality, split_id, data_order_id)

e o runner pula células já concluídas — recomputar runs terminadas desperdiça
tempo computacional (a matriz com múltiplos data_order_id é cara).

Uma única execução do main_sacred.py treina em `train_quality` e avalia em TODAS
as qualidades de teste disponíveis, preenchendo uma linha inteira da matriz. Por
isso a unidade de trabalho (subprocess) é `(model, train_q, seed, split_id,
data_order_id)`, mas a idempotência é verificada por célula: um treino é pulado
somente quando TODAS as suas células de teste esperadas já constam do CSV.

Fonte de verdade da idempotência: o CSV consolidado `tabela_resultados.csv`
(linhas de teste: split=test, epoch_type=best, metric=accuracy), lido apenas com
a biblioteca padrão (sem pandas). Um checador Sacred secundário complementa o
gate quando o CSV foi movido/renomeado.

Uso:
    # Piloto MobileNetV2 (data_order_id ∈ {0,1}, seed=42, split_id=1)
    python scripts/run_experiments_sacred.py --data_dir ../compressed \\
        --manifest ../compressed/manifest.vls --pilot --skip_existing

    # Matriz completa manual
    python scripts/run_experiments_sacred.py --data_dir ../compressed \\
        --manifest ../compressed/manifest.vls \\
        --models MobileNetV2 VGG16 \\
        --train_qualities original 10 5 1 \\
        --test_qualities original 10 5 1 \\
        --seeds 42 --split_id 1 --data_order_ids 0 1 --skip_existing
"""

import argparse
import csv
import json
import logging
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

# Adiciona o diretório cnn/ ao path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.quality_paths import (
    QualityValue,
    normalize_quality_value,
    quality_tag,
    validate_quality_value,
)


# ─────────────────────────────────────────────────────────────────────────────
# Configuração da matriz e do piloto (protocolo controlled-v1)
# ─────────────────────────────────────────────────────────────────────────────

# Qualidades canônicas da matriz homogênea + heterogênea.
DEFAULT_MATRIX_QUALITIES: List[str] = ["original", "10", "5", "1"]

# Piloto MobileNetV2: valida a mecânica antes de escalar para VGG16/VGG19.
PILOT_CONFIG: Dict[str, object] = {
    "models": ["MobileNetV2"],
    "seeds": [42],
    "data_order_ids": [0, 1],
    "split_id": 1,
}

# Chave de idempotência: uma célula completa da matriz.
CellKey = Tuple[str, str, str, str, str]


# ─────────────────────────────────────────────────────────────────────────────
# Idempotência por célula (model, train_q, test_q, split_id, data_order_id)
# ─────────────────────────────────────────────────────────────────────────────

def _normalize_id(value: object) -> str:
    """
    Normaliza split_id/data_order_id para comparação estável entre o CSV (strings)
    e a configuração (ints). None e vazio viram "" — linhas legadas sem as colunas
    de proveniência não colidem com runs controlled-v1.
    """
    if value is None:
        return ""
    text = str(value).strip()
    if text == "":
        return ""
    try:
        return str(int(float(text)))
    except (TypeError, ValueError):
        return text


def cell_key(
    model: object,
    train_quality: QualityValue,
    test_quality: QualityValue,
    split_id: object,
    data_order_id: object,
) -> CellKey:
    """
    Constrói a chave canônica de uma célula da matriz.

    As qualidades passam por `quality_tag` para que 1, "1", "q1" convirjam à mesma
    tag ("q1"); split_id/data_order_id são normalizados por `_normalize_id`. Isso
    garante que a chave gerada pela requisição case exatamente com a lida do CSV.
    """
    return (
        str(model).strip(),
        quality_tag(train_quality),
        quality_tag(test_quality),
        _normalize_id(split_id),
        _normalize_id(data_order_id),
    )


def load_completed_cells(
    csv_path: Path,
    *,
    split: str = "test",
    epoch_type: str = "best",
    metric: str = "accuracy",
) -> Set[CellKey]:
    """
    Lê o CSV consolidado e retorna o conjunto de células já concluídas.

    Considera concluída uma célula que tenha uma linha de teste do melhor modelo
    (split=test, epoch_type=best, metric=accuracy). Usa apenas a biblioteca padrão
    (`csv`) para permanecer executável na CI enxuta (sem pandas). Linhas com
    qualidade inválida são ignoradas.
    """
    completed: Set[CellKey] = set()
    path = Path(csv_path)
    if not path.exists():
        return completed

    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if (
                row.get("split") != split
                or row.get("epoch_type") != epoch_type
                or row.get("metric") != metric
            ):
                continue
            try:
                key = cell_key(
                    row.get("model", ""),
                    row.get("train_quality", ""),
                    row.get("test_quality", ""),
                    row.get("split_id"),
                    row.get("data_order_id"),
                )
            except ValueError:
                # Qualidade fora do domínio (linha corrompida/experimental): ignora.
                continue
            completed.add(key)
    return completed


def training_run_complete(
    completed: Set[CellKey],
    *,
    model: str,
    train_quality: QualityValue,
    split_id: object,
    data_order_id: object,
    test_qualities: Sequence[QualityValue],
) -> bool:
    """
    Um treino está completo quando TODAS as suas células de teste esperadas já
    constam do conjunto concluído. Sem qualidades esperadas, nunca está completo
    (não há o que pular).
    """
    if not test_qualities:
        return False
    return all(
        cell_key(model, train_quality, test_q, split_id, data_order_id) in completed
        for test_q in test_qualities
    )


def training_runs(
    models: Sequence[str],
    train_qualities: Sequence[QualityValue],
    seeds: Sequence[int],
    data_order_ids: Sequence[int],
    split_id: int,
) -> List[Tuple[str, QualityValue, int, int, int]]:
    """Unidades de trabalho (subprocess): uma por (model, train_q, seed, split_id, data_order_id)."""
    return [
        (model, train_q, seed, split_id, data_order_id)
        for model in models
        for train_q in train_qualities
        for seed in seeds
        for data_order_id in data_order_ids
    ]


def matrix_cells(
    models: Sequence[str],
    train_qualities: Sequence[QualityValue],
    test_qualities: Sequence[QualityValue],
    seeds: Sequence[int],
    data_order_ids: Sequence[int],
    split_id: int,
) -> List[Tuple[str, QualityValue, QualityValue, int, int, int]]:
    """Todas as células da matriz (homogêneas Qx→Qx e heterogêneas Qx→Qy)."""
    return [
        (model, train_q, test_q, seed, split_id, data_order_id)
        for model in models
        for train_q in train_qualities
        for test_q in test_qualities
        for seed in seeds
        for data_order_id in data_order_ids
    ]


def apply_pilot(args: argparse.Namespace) -> argparse.Namespace:
    """Aplica o piloto MobileNetV2 (data_order_id ∈ {0,1}, seed=42, split_id=1)."""
    args.models = list(PILOT_CONFIG["models"])
    args.seeds = list(PILOT_CONFIG["seeds"])
    args.data_order_ids = list(PILOT_CONFIG["data_order_ids"])
    args.split_id = PILOT_CONFIG["split_id"]
    return args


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
# Idempotência secundária (Sacred)
# ─────────────────────────────────────────────────────────────────────────────

def check_sacred_already_run(
    sacred_runs_dir: Path,
    model: str,
    train_quality: QualityValue,
    seed: int,
    data_order_id: int,
    split_id: Optional[int] = None,
    dataset: str = "",
) -> bool:
    """
    Verifica se já existe um run Sacred COMPLETED para esta combinação.

    Complementa o gate baseado no CSV (útil quando o CSV foi movido). Quando
    `split_id` é fornecido, ele entra na chave — respeitando o 5-tuplo do
    protocolo. `dataset` também entra na chave: como `sacred_runs/` é
    compartilhado entre benchmarks (ex.: Animals-10 e Imagenette), sem esse
    filtro os runs de um dataset falsamente pulariam os do outro (mesmo
    model/quality/seed/order/split_id). `dataset=""` só casa com runs cujo
    config tem dataset vazio/ausente (retrocompatível com Animals-10).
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
            and (split_id is None or config.get("split_id") == split_id)
            and (config.get("dataset", "") or "") == (dataset or "")
        ):
            return True

    return False


# ─────────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────────

def build_sacred_command(
    python_exe: str,
    script_path: Path,
    params: Dict[str, object],
) -> List[str]:
    """
    Monta o comando `python main_sacred.py with k=v ...`.

    Função pura (sem I/O) para permitir teste do encaminhamento de parâmetros —
    em especial split_id e manifest, dimensões da chave de idempotência.
    """
    cmd = [str(python_exe), str(script_path), "with"]
    cmd.extend(f"{key}={value}" for key, value in params.items())
    return cmd


def run_training_sacred(
    model: str,
    train_quality: QualityValue,
    seed: int,
    data_order_id: int,
    data_dir: str,
    output_dir: str,
    split_id: int = 1,
    manifest: str = "",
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
        f"seed={seed} split_id={split_id} order={data_order_id}"
    )

    # main_sacred.py fica em cnn/
    main_sacred_path = Path(__file__).parent.parent / "main_sacred.py"

    params: Dict[str, object] = {
        "model": model,
        "train_quality": train_quality,
        "seed": seed,
        "data_order_id": data_order_id,
        "split_id": split_id,
        "manifest": manifest,
        "data_dir": data_dir,
        "output_dir": output_dir,
        "dataset": dataset,
        "epochs": epochs,
        "batch_size": batch_size,
        "patience": patience,
        "checkpoint_interval": checkpoint_interval,
        "attack_type": attack_type,
        "attack_epsilon": attack_epsilon,
    }
    cmd = build_sacred_command(sys.executable, main_sacred_path, params)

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

def _normalize_qualities(raw: Sequence[str]) -> List[QualityValue]:
    """Normaliza e valida uma lista de qualidades da CLI."""
    return [validate_quality_value(normalize_quality_value(q)) for q in raw]


def main():
    parser = argparse.ArgumentParser(
        description="Runner idempotente da matriz treino × teste (controlled-v1)"
    )
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Diretório base dos dados comprimidos")
    parser.add_argument("--manifest", type=str, default="",
                        help="Caminho para manifest.vls (manifest-mode). Vazio = folder-mode")
    parser.add_argument("--output_dir", type=str, default="out",
                        help="Diretório de saída para modelos")
    parser.add_argument("--dataset", type=str, default="",
                        help="Nome descritivo do dataset (ex: caltech101)")
    parser.add_argument("--models", type=str, nargs="+",
                        default=["MobileNetV2", "VGG16", "VGG19"],
                        help="Modelos para treinar")
    parser.add_argument("--train_qualities", type=str, nargs="+",
                        default=list(DEFAULT_MATRIX_QUALITIES),
                        help="Qualidades de treino (ex: original 10 5 1)")
    parser.add_argument("--test_qualities", type=str, nargs="+", default=None,
                        help="Qualidades de teste esperadas p/ idempotência "
                             "(padrão: iguais a --train_qualities)")
    parser.add_argument("--seeds", type=int, nargs="+",
                        default=[42],
                        help="Seeds para replicações")
    parser.add_argument("--split_id", type=int, default=1,
                        help="ID do split no manifest (1-based)")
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
    parser.add_argument("--pilot", action="store_true",
                        help="Piloto MobileNetV2: seed=42, split_id=1, data_order_id ∈ {0,1}")
    parser.add_argument("--skip_existing", action="store_true",
                        help="Pula células (model,train_q,test_q,split_id,data_order_id) já concluídas")

    args = parser.parse_args()

    if args.pilot:
        apply_pilot(args)

    try:
        args.train_qualities = _normalize_qualities(args.train_qualities)
        raw_test = args.test_qualities if args.test_qualities is not None else args.train_qualities
        args.test_qualities = _normalize_qualities(raw_test)
    except ValueError as exc:
        parser.error(str(exc))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log_dir = output_dir / "logs_sacred"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Sacred runs ficam dentro de cnn/
    sacred_runs_dir = Path(__file__).parent.parent / "sacred_runs"

    # CSV consolidado — fonte de verdade da idempotência.
    csv_path = output_dir.parent / "tabela_resultados.csv"
    completed_cells = load_completed_cells(csv_path)

    runs = training_runs(
        args.models,
        args.train_qualities,
        args.seeds,
        args.data_order_ids,
        args.split_id,
    )
    cells = matrix_cells(
        args.models,
        args.train_qualities,
        args.test_qualities,
        args.seeds,
        args.data_order_ids,
        args.split_id,
    )

    print("=" * 60)
    print("RUNNER IDEMPOTENTE — MATRIZ TREINO × TESTE (controlled-v1)")
    print("=" * 60)
    print(f"Modelos:         {args.models}")
    print(f"Train qualities: {args.train_qualities}")
    print(f"Test qualities:  {args.test_qualities}")
    print(f"Seeds:           {args.seeds}")
    print(f"Split ID:        {args.split_id}")
    print(f"Data order IDs:  {args.data_order_ids}")
    print(f"Attack type:     {args.attack_type} (ε={args.attack_epsilon})")
    print(f"Sacred runs:     {sacred_runs_dir}")
    print(f"Skip existing:   {args.skip_existing}")
    print(f"Treinos:         {len(runs)} | Células da matriz: {len(cells)}")
    print(f"Células já concluídas no CSV: {len(completed_cells)}")
    print("=" * 60 + "\n")

    total = len(runs)
    completed = skipped = failed = 0

    for model, train_q, seed, split_id, data_order_id in runs:
        # Gate de idempotência: CSV por célula (primário) ou Sacred (secundário).
        csv_complete = training_run_complete(
            completed_cells,
            model=model,
            train_quality=train_q,
            split_id=split_id,
            data_order_id=data_order_id,
            test_qualities=args.test_qualities,
        )
        sacred_complete = check_sacred_already_run(
            sacred_runs_dir, model, train_q, seed, data_order_id,
            split_id=split_id, dataset=args.dataset,
        )

        if args.skip_existing and (csv_complete or sacred_complete):
            reason = "CSV: todas as células" if csv_complete else "Sacred: COMPLETED"
            print(
                f"Pulando {model} {quality_tag(train_q)} seed{seed} "
                f"split{split_id} order{data_order_id} ({reason})"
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
            split_id=split_id,
            manifest=args.manifest,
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
            # Recarrega as células concluídas para refletir o treino recém-terminado.
            completed_cells = load_completed_cells(csv_path)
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
    print(f"Total de treinos: {total}")
    print(f"Completos:        {completed}")
    print(f"Pulados:          {skipped}")
    print(f"Falhas:           {failed}")
    print("=" * 60)


if __name__ == "__main__":
    main()
