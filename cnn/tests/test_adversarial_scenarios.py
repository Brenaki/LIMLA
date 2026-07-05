"""
Testes dos cenários adversariais A/B/C (Issue #12, Marco M5).

Duas camadas, como em test_adversarial.py:
- **CI enxuta** (torch + Pillow, sem ART): oficialidade, operador de compressão
  JPEG e o encanamento dos cenários com `attack_type='none'`.
- **Guardadas por `importorskip('art')`**: cenários com FGSM/PGD reais.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.use_cases.adversarial_scenarios import (
    PROTOCOL_OFFICIAL,
    SCENARIOS,
    ScenarioResult,
    evaluate_scenario_a,
    evaluate_scenario_b,
    evaluate_scenario_c,
    jpeg_compress_batch,
    result_kind,
)

_CNN_ROOT = Path(__file__).resolve().parents[1]


# ── importabilidade sem sacred/ART (coleta segura na CI enxuta) ──────────────

def test_scenarios_module_imports_without_sacred_or_art():
    code = (
        "import builtins\n"
        "_real = builtins.__import__\n"
        "_blocked = ('sacred', 'art')\n"
        "def _block(name, *a, **k):\n"
        "    if name in _blocked or any(name.startswith(b + '.') for b in _blocked):\n"
        "        raise ImportError(name + ' bloqueado no teste')\n"
        "    return _real(name, *a, **k)\n"
        "builtins.__import__ = _block\n"
        "import src.use_cases.adversarial_scenarios\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_CNN_ROOT), capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


# ── oficialidade ─────────────────────────────────────────────────────────────

def test_result_kind_official_only_for_controlled():
    assert PROTOCOL_OFFICIAL == "controlled-v1"
    assert result_kind("controlled-v1") == "official"
    assert result_kind("legacy") == "technical-validation"
    assert result_kind(None) == "technical-validation"


def test_scenarios_constant():
    assert SCENARIOS == ("A", "B", "C")


# ── operador JPEG (Pillow — na CI enxuta) ────────────────────────────────────

def test_jpeg_compress_batch_shape_and_range():
    rng = np.random.default_rng(0)
    x = rng.random((3, 3, 16, 16), dtype=np.float32)
    out = jpeg_compress_batch(x, quality=50)
    assert out.shape == x.shape
    assert out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_jpeg_lower_quality_degrades_more():
    rng = np.random.default_rng(1)
    x = rng.random((2, 3, 32, 32), dtype=np.float32)
    err_high = np.mean((jpeg_compress_batch(x, quality=95) - x) ** 2)
    err_low = np.mean((jpeg_compress_batch(x, quality=10) - x) ** 2)
    assert err_low > err_high


# ── cenários com attack_type='none' (sem ART) ────────────────────────────────

def test_scenario_a_none_runs_without_art():
    result = evaluate_scenario_a(
        _LinearBrightness(), _uniform_loader(),
        attack_type="none", epsilon=0.0, jpeg_quality=90,
        device=torch.device("cpu"), train_quality="10", protocol="controlled-v1",
    )
    assert isinstance(result, ScenarioResult)
    assert result.scenario == "A"
    assert result.kind == "official"
    assert result.jpeg_quality == 90
    # Imagens uniformes sobrevivem ao JPEG ⇒ robusta == limpa, sem ataque.
    assert result.delta_accuracy == 0.0
    assert result.robust_accuracy == result.extra["clean_accuracy"]


def test_scenario_b_none_baseline_is_compressed():
    result = evaluate_scenario_b(
        _LinearBrightness(), _uniform_loader(),
        attack_type="none", epsilon=0.0, jpeg_quality=80,
        device=torch.device("cpu"), protocol="legacy",
    )
    assert result.scenario == "B"
    assert result.kind == "technical-validation"
    assert result.delta_accuracy == 0.0


def test_scenario_c_records_quality_pair():
    result = evaluate_scenario_c(
        _LinearBrightness(), _uniform_loader(),
        attack_type="none", epsilon=0.0,
        train_quality="10", attack_quality="1",
        device=torch.device("cpu"), protocol="controlled-v1",
    )
    assert result.scenario == "C"
    assert result.train_quality == "10"
    assert result.attack_quality == "1"
    assert result.jpeg_quality is None
    assert result.kind == "official"


# ── cenários com ataque real (guardado) ──────────────────────────────────────

def _skip_without_art():
    return pytest.importorskip("art", reason="ART ausente (CI enxuta)")


def test_scenario_a_fgsm_produces_valid_metrics():
    _skip_without_art()
    result = evaluate_scenario_a(
        _LinearBrightness(), _uniform_loader(),
        attack_type="fgsm", epsilon=8 / 255, jpeg_quality=90,
        device=torch.device("cpu"), nb_classes=2, input_shape=(3, 8, 8),
        train_quality="10", protocol="controlled-v1",
    )
    assert 0.0 <= result.robust_accuracy <= 100.0
    assert 0.0 <= result.tasr <= 1.0
    assert result.kind == "official"


def test_scenario_b_pgd_runs():
    _skip_without_art()
    result = evaluate_scenario_b(
        _LinearBrightness(), _uniform_loader(),
        attack_type="pgd", epsilon=16 / 255, jpeg_quality=75,
        device=torch.device("cpu"), nb_classes=2, input_shape=(3, 8, 8),
        eps_step=4 / 255, max_iter=5, protocol="controlled-v1",
    )
    assert result.scenario == "B"
    assert 0.0 <= result.robust_accuracy <= 100.0


# ── fixtures ─────────────────────────────────────────────────────────────────

class _LinearBrightness(nn.Module):
    """Classificador linear por brilho (pesos ±0.01 → gradiente não-nulo)."""

    def __init__(self) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(3 * 8 * 8, 2, bias=False)
        with torch.no_grad():
            self.fc.weight.zero_()
            self.fc.weight[0].fill_(-0.01)
            self.fc.weight[1].fill_(0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.flatten(x))


def _uniform_loader() -> DataLoader:
    """8 imagens 3×8×8 uniformes (sobrevivem ao JPEG), 2 classes por brilho."""
    dark = torch.full((4, 3, 8, 8), 0.2)
    bright = torch.full((4, 3, 8, 8), 0.8)
    images = torch.cat([dark, bright], dim=0)
    labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    return DataLoader(TensorDataset(images, labels), batch_size=4, shuffle=False)
