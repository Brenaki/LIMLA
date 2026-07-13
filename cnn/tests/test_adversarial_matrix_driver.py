"""
Testes da lógica pura do driver da matriz adversarial (Issue #12, Marco M5).

Cobre naming de checkpoint, enumeração de células e skip idempotente por CSV. O
driver vive em `scripts/`, fora de `src`, e é carregado por caminho (importlib).
Só importa `src.data.quality_paths` (puro) + stdlib → roda na CI enxuta, sem
torch/ART (que os scripts de ataque só carregam via subprocess).
"""

import csv
import importlib.util
from pathlib import Path

_CNN_ROOT = Path(__file__).resolve().parents[1]
_DRIVER_PATH = _CNN_ROOT / "scripts" / "run_adversarial_matrix.py"


def _load_driver():
    spec = importlib.util.spec_from_file_location("_adv_matrix", _DRIVER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


driver = _load_driver()


def test_checkpoint_dir_name_matches_training_convention():
    # original → sufixo 'original'; numérica → 'q{n}'. Bate com main_sacred.
    assert driver.checkpoint_dir_name("MobileNetV2", "original", 42, 0) == \
        "MobileNetV2_original_seed42_order0"
    assert driver.checkpoint_dir_name("VGG16", "10", 42, 3) == \
        "VGG16_q10_seed42_order3"
    assert driver.checkpoint_dir_name("VGG19", "1", 42, 4) == \
        "VGG19_q1_seed42_order4"


def test_enumerate_cells_is_full_cartesian_product():
    cells = driver.enumerate_cells(
        ["MobileNetV2", "VGG16", "VGG19"],
        ["original", "10", "5", "1"],
        [0, 1, 2, 3, 4],
    )
    assert len(cells) == 60          # 3 × 4 × 5
    assert len(set(cells)) == 60     # sem duplicatas
    assert ("VGG16", "5", 2) in cells


def test_enumerate_cells_pilot_single_order():
    cells = driver.enumerate_cells(
        ["MobileNetV2", "VGG16", "VGG19"],
        ["original", "10", "5", "1"],
        [0],
    )
    assert len(cells) == 12          # 3 × 4 × 1 (piloto)
    assert {order for _, _, order in cells} == {0}


def test_load_done_checkpoints_missing_file_is_empty(tmp_path):
    assert driver.load_done_checkpoints(tmp_path / "nao_existe.csv") == set()


def test_load_done_checkpoints_reads_checkpoint_column(tmp_path):
    csv_path = tmp_path / "adv.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["checkpoint", "robust_accuracy"])
        writer.writeheader()
        writer.writerow({"checkpoint": "out/VGG16_q1_seed42_order0/best.pt", "robust_accuracy": "10.0"})
        writer.writerow({"checkpoint": "out/VGG16_q1_seed42_order0/best.pt", "robust_accuracy": "5.0"})
        writer.writerow({"checkpoint": "out/VGG19_q5_seed42_order0/best.pt", "robust_accuracy": "8.0"})
    done = driver.load_done_checkpoints(csv_path)
    assert done == {
        "out/VGG16_q1_seed42_order0/best.pt",
        "out/VGG19_q5_seed42_order0/best.pt",
    }


def test_load_done_checkpoints_without_column_is_empty(tmp_path):
    csv_path = tmp_path / "sem_coluna.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "robust_accuracy"])
        writer.writeheader()
        writer.writerow({"model": "VGG16", "robust_accuracy": "10.0"})
    assert driver.load_done_checkpoints(csv_path) == set()
