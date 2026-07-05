"""
Módulo central de rastreabilidade Sacred para o LIMLA.

Define o Experiment, a configuração canônica de parâmetros,
o SacredLogger e helpers para métricas sklearn.

Uso:
    from src.infrastructure.sacred_experiment import ex, SacredLogger, compute_sklearn_metrics
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from sacred import Experiment
from sacred.observers import FileStorageObserver
from sklearn.metrics import f1_score, precision_score, recall_score

# Diretório de runs relativo ao cnn/
_SACRED_RUNS_DIR = str(Path(__file__).parent.parent.parent / "sacred_runs")

ex = Experiment("limla_cnn", save_git_info=False)
ex.observers.append(FileStorageObserver(_SACRED_RUNS_DIR))


@ex.config
def cfg():
    # ── Modelo e dados ──────────────────────────────────────────────────────
    model = "MobileNetV2"       # MobileNetV2 | VGG16 | VGG19
    train_quality = 1           # int 1-100 ou 'original'

    # None = avaliar em TODAS as qualidades disponíveis no data_dir (auto-detect)
    test_quality = None

    # Nome descritivo do dataset (ex: 'caltech101', 'flowers102')
    dataset = ""

    # Caminho para o diretório de dados comprimidos
    data_dir = ""

    # Caminho para manifest.vls (schema tipado de qualidades + splits).
    # Vazio = folder-mode (varredura de pastas, backward-compat).
    manifest = ""

    # ID do run/split no manifest.vls (1-based). Usado como run_id nas
    # funções create_manifest_*. O mesmo split_id garante splits idênticos
    # entre original/q10/q5/q1. Só tem efeito em manifest-mode.
    split_id = 1

    # ── Reprodutibilidade ───────────────────────────────────────────────────
    seed = 42

    # Offset para seed do DataLoader: varia apenas a ordem de embaralhamento,
    # sem alterar inicialização do modelo, splits ou hiperparâmetros.
    # Seed efetivo do DataLoader = seed + data_order_id * 1000.
    # data_order_id=0 → comportamento atual (seed direto).
    data_order_id = 0

    # ── Ataques adversariais (futuros) ──────────────────────────────────────
    # Registrados no schema mas NÃO calculados ainda.
    # robust_accuracy e tasr serão None até a fase de robustez.
    attack_type = "none"        # 'none' | 'fgsm' | 'pgd'
    attack_epsilon = 0.0        # 0.0 = sem ataque

    # ── Hiperparâmetros de treino ───────────────────────────────────────────
    epochs = 50
    batch_size = 32
    learning_rate = 0.001
    patience = 5
    min_delta = 0.001
    checkpoint_interval = 5
    num_workers = 4
    deterministic = False

    # ── Saída ───────────────────────────────────────────────────────────────
    output_dir = "out"


# ─────────────────────────────────────────────────────────────────────────────
# Métricas sklearn
# ─────────────────────────────────────────────────────────────────────────────

def compute_sklearn_metrics(
    all_labels: List[int],
    all_preds: List[int],
) -> Dict[str, Any]:
    """
    Computa precision, recall e F1 via scikit-learn (média macro).

    robust_accuracy e tasr são None — placeholders para a etapa de
    ataques adversariais.

    Args:
        all_labels: Rótulos verdadeiros (índices de classe).
        all_preds:  Predições do modelo (índices de classe).

    Returns:
        Dicionário com precision, recall, f1, robust_accuracy, tasr.
    """
    avg = "macro"
    return {
        "precision": float(
            precision_score(all_labels, all_preds, average=avg, zero_division=0)
        ),
        "recall": float(
            recall_score(all_labels, all_preds, average=avg, zero_division=0)
        ),
        "f1": float(
            f1_score(all_labels, all_preds, average=avg, zero_division=0)
        ),
        # Placeholders — serão preenchidos quando attack_type != 'none'
        "robust_accuracy": None,
        "tasr": None,
    }


# ─────────────────────────────────────────────────────────────────────────────
# SacredLogger
# ─────────────────────────────────────────────────────────────────────────────

class SacredLogger:
    """
    Helpers para registrar métricas e metadados no Sacred run (_run).

    Todos os métodos são estáticos — não há estado interno.
    """

    @staticmethod
    def log_epoch(
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
        _run,
    ) -> None:
        """
        Registra métricas de treino e validação de uma época.

        Usa step = epoch + 1 para indexação 1-based legível.
        """
        step = epoch + 1
        _run.log_scalar("train.loss", train_metrics["loss"], step=step)
        _run.log_scalar("train.accuracy", train_metrics["accuracy"], step=step)
        _run.log_scalar("val.loss", val_metrics["loss"], step=step)
        _run.log_scalar("val.accuracy", val_metrics["accuracy"], step=step)

    @staticmethod
    def log_test_metrics(
        test_q: str,
        accuracy: float,
        loss: float,
        sklearn_metrics: Dict[str, Any],
        _run,
    ) -> None:
        """
        Registra métricas finais de teste para uma determinada qualidade.

        Usa step = int(test_q) quando possível; 0 para 'original'.
        """
        try:
            step = int(test_q)
        except (ValueError, TypeError):
            step = 0

        prefix = f"test_q{test_q}"
        _run.log_scalar(f"{prefix}.accuracy", accuracy, step=step)
        _run.log_scalar(f"{prefix}.loss", loss, step=step)
        _run.log_scalar(f"{prefix}.precision", sklearn_metrics["precision"], step=step)
        _run.log_scalar(f"{prefix}.recall", sklearn_metrics["recall"], step=step)
        _run.log_scalar(f"{prefix}.f1", sklearn_metrics["f1"], step=step)

        # Placeholders: registra no info quando não-None
        if sklearn_metrics.get("robust_accuracy") is not None:
            _run.log_scalar(
                f"{prefix}.robust_accuracy",
                sklearn_metrics["robust_accuracy"],
                step=step,
            )
        if sklearn_metrics.get("tasr") is not None:
            _run.log_scalar(f"{prefix}.tasr", sklearn_metrics["tasr"], step=step)

    @staticmethod
    def log_metadata(meta: Dict[str, Any], _run) -> None:
        """
        Armazena metadados estruturais do experimento em _run.info.

        Campos esperados: device, n_train, n_val, n_test, checkpoint_path, timestamp.
        """
        for key, value in meta.items():
            _run.info[key] = value
