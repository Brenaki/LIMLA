"""
Testes do contrato de avaliação adversarial isolada (Issue #9).

A decomposição do entry point exige que a avaliação adversarial resida em um
módulo próprio, Sacred-free e reutilizável por scripts standalone. A
implementação dos ataques chega nas Issues #11/#12; aqui validamos apenas o
contrato: o módulo importa sem Sacred, expõe a estrutura de resultado e sinaliza
explicitamente que a avaliação ainda não está implementada.
"""

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from src.use_cases.adversarial import (
    SUPPORTED_ATTACKS,
    AdversarialResult,
    evaluate_adversarial,
)

_CNN_ROOT = Path(__file__).resolve().parents[1]


def test_module_imports_without_sacred():
    """A avaliação adversarial deve residir num módulo Sacred-free."""
    code = (
        "import builtins\n"
        "_real = builtins.__import__\n"
        "def _block(name, *a, **k):\n"
        "    if name == 'sacred' or name.startswith('sacred.'):\n"
        "        raise ImportError('sacred bloqueado no teste')\n"
        "    return _real(name, *a, **k)\n"
        "builtins.__import__ = _block\n"
        "import src.use_cases.adversarial\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_CNN_ROOT),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_supported_attacks_declared():
    assert SUPPORTED_ATTACKS == ["none", "fgsm", "pgd"]


def test_adversarial_result_holds_robustness_metrics():
    result = AdversarialResult(
        attack_type="fgsm",
        epsilon=0.03,
        robust_accuracy=60.0,
        tasr=0.4,
        delta_accuracy=30.0,
    )
    assert result.attack_type == "fgsm"
    assert result.epsilon == 0.03
    assert result.robust_accuracy == 60.0
    assert result.tasr == 0.4
    assert result.delta_accuracy == 30.0
    assert result.extra == {}


def test_evaluate_adversarial_not_implemented_yet():
    """Sinaliza ausência explicitamente (implementação nas Issues #11/#12)."""
    with pytest.raises(NotImplementedError):
        evaluate_adversarial(
            model=torch.nn.Linear(2, 2),
            dataloader=[],
            attack_type="fgsm",
            epsilon=0.03,
            device=torch.device("cpu"),
        )
