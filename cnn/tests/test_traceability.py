"""
Testes de rastreabilidade de experimentos — parte independente de Sacred
(protocolo controlled-v1, Issue #8).

Cobre as colunas de proveniência (`split_id`, `data_order_id`, `quality_kind`)
nos CSVs, acrescentadas ao final de forma compatível com leituras existentes, e
o helper `quality_kind`. Estes testes não dependem de `sacred`/`scikit-learn`,
logo rodam na CI enxuta (só torch/pillow). A parte que depende de Sacred fica em
`test_provenance.py`.
"""

import csv

from src.data.quality_paths import quality_kind
from src.infrastructure.checkpoint import (
    save_results_to_csv,
    save_test_results_to_csv,
)


# Colunas legadas (posição estável) + novas colunas de proveniência ao final.
_LEGACY_HEADER = [
    'run_id', 'seed', 'model', 'train_quality', 'test_quality', 'split',
    'metric', 'value', 'epoch_type', 'epoch', 'timestamp',
    'n_train', 'n_val', 'n_test', 'device',
]
_PROVENANCE_HEADER = ['split_id', 'data_order_id', 'quality_kind']


def _read_csv(path):
    with open(path, newline='', encoding='utf-8') as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = list(reader)
    return header, rows


def _history(n_epochs: int = 3):
    return {
        'train_loss': [1.0 - 0.1 * i for i in range(n_epochs)],
        'train_accuracy': [50.0 + i for i in range(n_epochs)],
        'val_loss': [0.9 - 0.1 * i for i in range(n_epochs)],
        'val_accuracy': [55.0 + i for i in range(n_epochs)],
    }


# ── quality_kind ─────────────────────────────────────────────────────────────

def test_quality_kind_maps_original_and_jpeg():
    assert quality_kind('original') == 'original'
    assert quality_kind(1) == 'jpeg'
    assert quality_kind('10') == 'jpeg'
    assert quality_kind('q5') == 'jpeg'


# ── CSV: colunas de proveniência ─────────────────────────────────────────────

def test_train_csv_appends_provenance_columns(tmp_path):
    output_dir = tmp_path / "out"
    save_results_to_csv(
        model_name="MobileNetV2",
        train_quality="original",
        test_quality="original",
        seed=42,
        history=_history(),
        output_dir=str(output_dir),
        n_train=10,
        n_val=5,
        n_test=None,
        device="cpu",
        split_id=1,
        data_order_id=3,
    )

    header, rows = _read_csv(tmp_path / "tabela_resultados.csv")
    # Compatibilidade posicional: colunas legadas intactas no início.
    assert header[:15] == _LEGACY_HEADER
    assert header[15:] == _PROVENANCE_HEADER

    for row in rows:
        record = dict(zip(header, row))
        assert record["split_id"] == "1"
        assert record["data_order_id"] == "3"
        assert record["quality_kind"] == "original"


def test_test_csv_appends_provenance_columns(tmp_path):
    output_dir = tmp_path / "out"
    save_test_results_to_csv(
        model_name="VGG16",
        train_quality=5,
        test_quality="10",
        seed=42,
        test_metrics={"loss": 0.42, "accuracy": 88.5},
        output_dir=str(output_dir),
        best_epoch=7,
        n_train=10,
        n_val=5,
        n_test=8,
        device="cpu",
        split_id=2,
        data_order_id=0,
    )

    header, rows = _read_csv(tmp_path / "tabela_resultados.csv")
    assert header[15:] == _PROVENANCE_HEADER
    for row in rows:
        record = dict(zip(header, row))
        assert record["split_id"] == "2"
        assert record["data_order_id"] == "0"
        # test_quality '10' → kind jpeg.
        assert record["quality_kind"] == "jpeg"


def test_csv_provenance_defaults_are_backward_compatible(tmp_path):
    """Sem os novos parâmetros, os campos ficam vazios (append compatível)."""
    output_dir = tmp_path / "out"
    save_test_results_to_csv(
        model_name="VGG19",
        train_quality="original",
        test_quality="original",
        seed=None,
        test_metrics={"loss": 0.3},
        output_dir=str(output_dir),
        best_epoch=1,
    )

    header, rows = _read_csv(tmp_path / "tabela_resultados.csv")
    record = dict(zip(header, rows[0]))
    # split_id/data_order_id None → célula vazia; quality_kind ainda é derivado.
    assert record["split_id"] == ""
    assert record["data_order_id"] == ""
    assert record["quality_kind"] == "original"
