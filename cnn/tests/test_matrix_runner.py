"""
Testes do runner idempotente da matriz treino × teste (Issue #10, Marco M3).

Foco na lógica pura de idempotência e enumeração da matriz — sem invocar
subprocess nem treinar. O runner é carregado por caminho (importlib) porque vive
em `scripts/`, fora do pacote `src`. Só usa a biblioteca padrão, então roda na CI
enxuta (torch/pillow apenas): a idempotência lê o CSV com o módulo `csv`, não
pandas.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

_CNN_ROOT = Path(__file__).resolve().parents[1]
_RUNNER_PATH = _CNN_ROOT / "scripts" / "run_experiments_sacred.py"


def _load_runner():
    """Carrega scripts/run_experiments_sacred.py como módulo isolado."""
    spec = importlib.util.spec_from_file_location("_matrix_runner", _RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = _load_runner()


# CSV consolidado mínimo: uma linha de teste 'best/accuracy' por célula, mais
# ruído que deve ser ignorado (train split, métrica não-accuracy, época não-best).
def _write_csv(path: Path, rows) -> None:
    header = [
        "run_id", "seed", "model", "train_quality", "test_quality", "split",
        "metric", "value", "epoch_type", "epoch", "timestamp",
        "n_train", "n_val", "n_test", "device",
        "split_id", "data_order_id", "quality_kind",
    ]
    lines = [",".join(header)]
    for row in rows:
        lines.append(",".join(str(v) for v in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _test_row(model, train_q, test_q, split_id, data_order_id,
              metric="accuracy", split="test", epoch_type="best"):
    return [
        f"{model}_{train_q}_seed42", "seed42", model, train_q, test_q, split,
        metric, "90.0", epoch_type, "7", "2026-07-05T00:00:00",
        "100", "20", "30", "cpu",
        split_id, data_order_id, "jpeg",
    ]


# ── cell_key normalization ───────────────────────────────────────────────────

def test_cell_key_normalizes_qualities_and_ids():
    # 1, "1" e "q1" convergem para a mesma tag; ids int/str também.
    a = runner.cell_key("MobileNetV2", 1, "10", 1, 0)
    b = runner.cell_key("MobileNetV2", "q1", 10, "1", "0")
    assert a == b == ("MobileNetV2", "q1", "q10", "1", "0")


def test_cell_key_original_and_none_ids():
    key = runner.cell_key("VGG16", "original", "original", None, None)
    assert key == ("VGG16", "original", "original", "", "")


# ── load_completed_cells ─────────────────────────────────────────────────────

def test_load_completed_cells_missing_file(tmp_path):
    assert runner.load_completed_cells(tmp_path / "nao_existe.csv") == set()


def test_load_completed_cells_filters_noise(tmp_path):
    csv_path = tmp_path / "tabela_resultados.csv"
    _write_csv(csv_path, [
        _test_row("MobileNetV2", "q10", "10", 1, 0),                       # conta
        _test_row("MobileNetV2", "q10", "1", 1, 0),                        # conta
        _test_row("MobileNetV2", "q10", "5", 1, 0, metric="f1"),           # ignora (métrica)
        _test_row("MobileNetV2", "q10", "5", 1, 0, split="train"),         # ignora (split)
        _test_row("MobileNetV2", "q10", "5", 1, 0, epoch_type="last"),     # ignora (epoch)
    ])
    completed = runner.load_completed_cells(csv_path)
    assert completed == {
        ("MobileNetV2", "q10", "q10", "1", "0"),
        ("MobileNetV2", "q10", "q1", "1", "0"),
    }


def test_load_completed_cells_legacy_rows_have_empty_ids(tmp_path):
    # Linha legada: split_id/data_order_id vazios → ids "" (não colidem com controlled).
    csv_path = tmp_path / "tabela_resultados.csv"
    _write_csv(csv_path, [_test_row("VGG16", "q5", "5", "", "")])
    completed = runner.load_completed_cells(csv_path)
    assert ("VGG16", "q5", "q5", "", "") in completed
    # Uma requisição controlled-v1 (split_id=1, order=0) NÃO é considerada completa.
    assert not runner.training_run_complete(
        completed, model="VGG16", train_quality=5, split_id=1,
        data_order_id=0, test_qualities=[5],
    )


# ── training_run_complete ────────────────────────────────────────────────────

def test_training_run_complete_all_cells_present(tmp_path):
    csv_path = tmp_path / "tabela_resultados.csv"
    _write_csv(csv_path, [
        _test_row("MobileNetV2", "original", "original", 1, 0),
        _test_row("MobileNetV2", "original", "10", 1, 0),
        _test_row("MobileNetV2", "original", "1", 1, 0),
    ])
    completed = runner.load_completed_cells(csv_path)
    assert runner.training_run_complete(
        completed, model="MobileNetV2", train_quality="original",
        split_id=1, data_order_id=0, test_qualities=["original", "10", "1"],
    )


def test_training_run_incomplete_when_one_test_missing(tmp_path):
    csv_path = tmp_path / "tabela_resultados.csv"
    _write_csv(csv_path, [
        _test_row("MobileNetV2", "original", "original", 1, 0),
        _test_row("MobileNetV2", "original", "10", 1, 0),
        # falta test_quality=1
    ])
    completed = runner.load_completed_cells(csv_path)
    assert not runner.training_run_complete(
        completed, model="MobileNetV2", train_quality="original",
        split_id=1, data_order_id=0, test_qualities=["original", "10", "1"],
    )


def test_training_run_incomplete_for_other_split_or_order(tmp_path):
    csv_path = tmp_path / "tabela_resultados.csv"
    _write_csv(csv_path, [_test_row("MobileNetV2", "q10", "10", 1, 0)])
    completed = runner.load_completed_cells(csv_path)
    # split_id diferente → não completo
    assert not runner.training_run_complete(
        completed, model="MobileNetV2", train_quality=10, split_id=2,
        data_order_id=0, test_qualities=[10],
    )
    # data_order_id diferente → não completo
    assert not runner.training_run_complete(
        completed, model="MobileNetV2", train_quality=10, split_id=1,
        data_order_id=1, test_qualities=[10],
    )


def test_training_run_complete_empty_qualities_is_false():
    assert not runner.training_run_complete(
        set(), model="MobileNetV2", train_quality=1, split_id=1,
        data_order_id=0, test_qualities=[],
    )


# ── enumeração da matriz ─────────────────────────────────────────────────────

def test_matrix_cells_covers_homogeneous_and_heterogeneous():
    qualities = ["original", "10", "1"]
    cells = runner.matrix_cells(
        models=["MobileNetV2"], train_qualities=qualities,
        test_qualities=qualities, seeds=[42], data_order_ids=[0], split_id=1,
    )
    assert len(cells) == 1 * 3 * 3 * 1 * 1
    pairs = {(train_q, test_q) for _, train_q, test_q, *_ in cells}
    # Homogêneas Qx→Qx
    assert all((q, q) in pairs for q in qualities)
    # Heterogêneas Qx→Qy
    assert ("original", "10") in pairs and ("1", "original") in pairs


def test_training_runs_counts_and_shape():
    runs = runner.training_runs(
        models=["MobileNetV2", "VGG16"], train_qualities=["10", "1"],
        seeds=[42], data_order_ids=[0, 1], split_id=1,
    )
    assert len(runs) == 2 * 2 * 1 * 2
    # split_id fixo em cada tupla (model, train_q, seed, split_id, data_order_id)
    assert {run[3] for run in runs} == {1}
    assert {run[4] for run in runs} == {0, 1}


# ── piloto ───────────────────────────────────────────────────────────────────

def test_apply_pilot_sets_mobilenet_two_orders():
    import argparse

    args = argparse.Namespace(
        models=["VGG16"], seeds=[999], data_order_ids=[7], split_id=5,
    )
    runner.apply_pilot(args)
    assert args.models == ["MobileNetV2"]
    assert args.seeds == [42]
    assert args.data_order_ids == [0, 1]
    assert args.split_id == 1


# ── encaminhamento de parâmetros ─────────────────────────────────────────────

def test_build_sacred_command_forwards_split_id_and_manifest():
    cmd = runner.build_sacred_command(
        "python", Path("main_sacred.py"),
        {"model": "MobileNetV2", "train_quality": 10, "split_id": 1,
         "manifest": "../compressed/manifest.vls", "data_order_id": 0},
    )
    assert cmd[:3] == ["python", "main_sacred.py", "with"]
    assert "split_id=1" in cmd
    assert "manifest=../compressed/manifest.vls" in cmd
    assert "train_quality=10" in cmd
    assert "data_order_id=0" in cmd


# ── independência da CI enxuta ───────────────────────────────────────────────

def test_runner_imports_without_sacred_or_pandas():
    """O runner deve carregar sem sacred/pandas (indisponíveis na CI enxuta)."""
    code = (
        "import builtins\n"
        "_real = builtins.__import__\n"
        "def _block(name, *a, **k):\n"
        "    if name in ('sacred', 'pandas') or name.startswith('sacred.'):\n"
        "        raise ImportError(name + ' bloqueado no teste')\n"
        "    return _real(name, *a, **k)\n"
        "builtins.__import__ = _block\n"
        "import importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('_r', r'{_RUNNER_PATH}')\n"
        "m = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(m)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_CNN_ROOT),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


# ── idempotência Sacred: escopo por dataset ──────────────────────────────────
# sacred_runs/ é compartilhado entre benchmarks; sem filtro de dataset os runs de
# um (ex.: Animals-10) falsamente pulariam os do outro (ex.: Imagenette) por terem
# o mesmo model/quality/seed/order/split_id.

def _write_sacred_run(sacred_dir: Path, idx: int, config, status="COMPLETED") -> Path:
    run_dir = sacred_dir / str(idx)
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (run_dir / "run.json").write_text(json.dumps({"status": status}), encoding="utf-8")
    return run_dir


def _sacred_config(**overrides):
    cfg = {
        "model": "MobileNetV2", "train_quality": "original", "seed": 42,
        "data_order_id": 0, "split_id": 1, "dataset": "imagenette",
    }
    cfg.update(overrides)
    return cfg


def _check(sacred_dir, dataset):
    return runner.check_sacred_already_run(
        sacred_dir, "MobileNetV2", "original", 42, 0,
        split_id=1, dataset=dataset,
    )


def test_check_sacred_skips_when_same_dataset(tmp_path):
    _write_sacred_run(tmp_path, 1, _sacred_config(dataset="imagenette"))
    assert _check(tmp_path, "imagenette") is True


def test_check_sacred_ignores_run_of_other_dataset(tmp_path):
    # Run Animals-10 (dataset="") não deve pular a mesma célula do Imagenette.
    _write_sacred_run(tmp_path, 1, _sacred_config(dataset=""))
    assert _check(tmp_path, "imagenette") is False


def test_check_sacred_legacy_missing_dataset_matches_empty(tmp_path):
    # Runs antigos sem o campo dataset (Animals-10) casam com dataset="" (retrocompat).
    cfg = _sacred_config()
    del cfg["dataset"]
    _write_sacred_run(tmp_path, 1, cfg)
    assert _check(tmp_path, "") is True
    assert _check(tmp_path, "imagenette") is False


def test_check_sacred_ignores_non_completed(tmp_path):
    _write_sacred_run(tmp_path, 1, _sacred_config(dataset="imagenette"), status="RUNNING")
    assert _check(tmp_path, "imagenette") is False
