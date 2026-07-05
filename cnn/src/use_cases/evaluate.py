"""
Avaliação limpa (multi-qualidade) do modelo treinado.

Módulo de use case SEM dependência de Sacred: resolve as qualidades de teste e
avalia o modelo em cada uma, retornando resultados estruturados. O tracking
(Sacred) e a gravação de CSV ficam a cargo do orquestrador, que consome estes
resultados via os callbacks/laços próprios — mantendo a paridade de saída.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..data.dataloader import create_manifest_test_loader, create_test_loader
from ..data.manifest_dataset import load_manifest
from ..data.quality_paths import find_original_dir, manifest_quality_values


@dataclass
class QualityEvaluation:
    """Resultado da avaliação em uma única qualidade de teste."""

    test_quality: str
    n_test: int
    metrics: Dict[str, Any]           # loss, accuracy, all_labels, all_preds
    sklearn_metrics: Dict[str, Any]   # precision, recall, f1, robust_accuracy, tasr


def resolve_test_qualities(
    manifest: str,
    data_dir: str,
) -> Tuple[List[str], Optional[Path]]:
    """
    Determina as qualidades de teste disponíveis.

    Manifest-mode: lê as qualidades declaradas (sem varrer pastas).
    Folder-mode: detecta pastas `q<N>/test` e o diretório `original`.

    Returns:
        (test_qualities, original_dir) — original_dir é None em manifest-mode.
    """
    data_dir_path = Path(data_dir)
    original_dir: Optional[Path] = None

    if manifest:
        manifest_data = load_manifest(manifest)
        test_qualities = [
            str(q) for q in manifest_quality_values(manifest_data, include_unknown=False)
        ]
        print(f"Qualidades do manifest disponíveis para teste: {test_qualities}")
        return test_qualities, original_dir

    # Folder-mode: detecta qualidades por estrutura de pastas
    available_qualities = []
    for item in data_dir_path.iterdir():
        if item.is_dir() and item.name.startswith("q") and item.name[1:].isdigit():
            quality_num = int(item.name[1:])
            if (item / "test").exists():
                available_qualities.append(quality_num)
    available_qualities.sort()
    test_qualities = [str(q) for q in available_qualities]

    original_dir = find_original_dir(data_dir_path, split="test")
    if original_dir:
        test_qualities.append("original")
        print(f"Pasta original detectada: {original_dir.name}")

    print(f"Qualidades disponíveis para teste: {test_qualities}")
    return test_qualities, original_dir


def evaluate_quality(
    model: nn.Module,
    *,
    test_quality: str,
    manifest: str,
    data_dir: str,
    split_id: int,
    batch_size: int,
    num_workers: int,
    classes: List[str],
    data_order_seed: int,
    augmentation_seed: int,
    original_dir: Optional[Path],
    criterion: nn.Module,
    device: torch.device,
) -> QualityEvaluation:
    """
    Avalia o modelo em uma qualidade de teste, retornando métricas estruturadas.

    Constrói o test loader (manifest ou folder-mode), roda `evaluate_test` e
    calcula precision/recall/F1. Os imports de `train` (tqdm) e `metrics`
    (scikit-learn) são adiados para o corpo, de modo que o módulo permaneça
    importável na CI enxuta — só `resolve_test_qualities` roda lá.
    """
    # Imports adiados: mantêm o módulo importável mesmo sem tqdm/scikit-learn.
    from .metrics import compute_sklearn_metrics
    from .train import evaluate_test

    if manifest:
        test_loader, _ = create_manifest_test_loader(
            data_dir=data_dir,
            manifest_path=manifest,
            test_quality=test_quality,
            run_id=split_id,
            batch_size=batch_size,
            num_workers=num_workers,
            classes=classes,
            seed=data_order_seed,
            augmentation_seed=augmentation_seed,
        )
    else:
        original_data_dir = None
        if test_quality == "original" and original_dir:
            original_data_dir = str(original_dir)

        test_loader, _ = create_test_loader(
            data_dir=data_dir,
            test_quality=test_quality,
            batch_size=batch_size,
            num_workers=num_workers,
            classes=classes,
            seed=data_order_seed,
            augmentation_seed=augmentation_seed,
            original_data_dir=original_data_dir,
        )

    n_test = len(test_loader.dataset)
    print(f"Imagens de teste: {n_test}")

    test_metrics = evaluate_test(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=device,
    )

    sklearn_metrics = compute_sklearn_metrics(
        test_metrics["all_labels"],
        test_metrics["all_preds"],
    )

    return QualityEvaluation(
        test_quality=test_quality,
        n_test=n_test,
        metrics=test_metrics,
        sklearn_metrics=sklearn_metrics,
    )
