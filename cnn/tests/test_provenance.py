"""
Testes do carimbo de proveniência no Sacred (protocolo controlled-v1, Issue #8).

Dependem de `sacred` (e, transitivamente, `scikit-learn`), que não fazem parte
da CI enxuta (só torch/pillow). O `importorskip` abaixo pula o módulo inteiro
quando `sacred` não está instalado, mantendo a CI verde; localmente (uv) roda
normalmente. Os testes de CSV/`quality_kind`, independentes de Sacred, ficam em
`test_traceability.py`.
"""

import hashlib
from types import SimpleNamespace

import pytest

pytest.importorskip("sacred")

from src.infrastructure.sacred_experiment import (  # noqa: E402
    PROTOCOL_VERSION,
    SacredLogger,
    compute_file_sha256,
)
from src.infrastructure.seeding import derive_seeds  # noqa: E402


def _fake_run() -> SimpleNamespace:
    """Run Sacred mínimo: só precisa de `.info` (dict) para `log_metadata`."""
    return SimpleNamespace(info={})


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
