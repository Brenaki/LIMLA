"""
Testes de rastreabilidade de experimentos (protocolo controlled-v1, Issue #8).

Cobre:
- carimbo de proveniência no Sacred (`log_provenance`): hash do manifest, quatro
  seeds independentes, split/data_order, política de augmentation e `protocol`;
- colunas de proveniência (`split_id`, `data_order_id`, `quality_kind`) nos CSVs,
  acrescentadas ao final de forma compatível com leituras existentes.
"""

import csv
import hashlib
from types import SimpleNamespace

from src.data.quality_paths import quality_kind
from src.infrastructure.checkpoint import (
    save_results_to_csv,
    save_test_results_to_csv,
)
from src.infrastructure.sacred_experiment import (
    PROTOCOL_VERSION,
    SacredLogger,
    compute_file_sha256,
)
from src.infrastructure.seeding import derive_seeds


# Colunas legadas (posição estável) + novas colunas de proveniência ao final.
_LEGACY_HEADER = [
    'run_id', 'seed', 'model', 'train_quality', 'test_quality', 'split',
    'metric', 'value', 'epoch_type', 'epoch', 'timestamp',
    'n_train', 'n_val', 'n_test', 'device',
]
_PROVENANCE_HEADER = ['split_id', 'data_order_id', 'quality_kind']


def _fake_run() -> SimpleNamespace:
    """Run Sacred mínimo: só precisa de `.info` (dict) para `log_metadata`."""
    return SimpleNamespace(info={})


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


# ── compute_file_sha256 ──────────────────────────────────────────────────────

def test_compute_file_sha256_matches_hashlib(tmp_path):
    manifest = tmp_path / "manifest.vls"
    payload = b"[[quality]]\nid = 1\nkind = 'original'\n"
    manifest.write_bytes(payload)
    assert compute_file_sha256(manifest) == hashlib.sha256(payload).hexdigest()


def test_compute_file_sha256_none_for_missing_or_empty(tmp_path):
    assert compute_file_sha256(None) is None
    assert compute_file_sha256("") is None
    assert compute_file_sha256(tmp_path / "inexistente.vls") is None


# ── log_provenance ───────────────────────────────────────────────────────────

def test_log_provenance_stamps_protocol_seeds_and_manifest_hash(tmp_path):
    manifest = tmp_path / "manifest.vls"
    manifest.write_bytes(b"conteudo do manifest")
    seeds = derive_seeds(base_seed=42, data_order_id=2)
    run = _fake_run()

    SacredLogger.log_provenance(
        run,
        manifest_path=str(manifest),
        split_id=1,
        data_order_id=2,
        seeds=seeds,
        augmentation_policy={"version": "v1"},
    )

    info = run.info
    assert info["protocol"] == PROTOCOL_VERSION == "controlled-v1"
    assert info["manifest_path"] == str(manifest)
    assert info["manifest_sha256"] == compute_file_sha256(manifest)
    assert info["split_id"] == 1
    assert info["data_order_id"] == 2
    # Os quatro seeds independentes.
    assert info["split_seed"] == seeds.split_seed
    assert info["model_init_seed"] == seeds.model_init_seed
    assert info["augmentation_seed"] == seeds.augmentation_seed
    assert info["data_order_seed"] == seeds.data_order_seed
    # Política de augmentation registrada como metadado.
    assert info["augmentation_policy"] == {"version": "v1"}


def test_log_provenance_without_manifest_has_none_hash():
    run = _fake_run()
    SacredLogger.log_provenance(
        run,
        manifest_path=None,
        split_id=1,
        data_order_id=0,
        seeds=derive_seeds(),
    )
    assert run.info["manifest_path"] == ""
    assert run.info["manifest_sha256"] is None
    # Sem política informada, a chave não é registrada.
    assert "augmentation_policy" not in run.info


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
