"""
Testes da avaliação adversarial (Issue #11, Marco M4).

Duas camadas:
- **Puras / sem ART** (rodam na CI enxuta): contrato Sacred-free, importabilidade
  sem ART, métricas de robustez, ramo `attack_type='none'` e sinalização de PGD.
- **Guardadas por `importorskip('art')`**: FGSM real via ART (paridade da
  acurácia limpa, sanidade `eps=0`, monotonicidade da robustez). São puladas
  quando o ART não está instalado — como na CI, que só traz torch/pillow.
"""

import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.use_cases.adversarial import (
    DEFAULT_FGSM_EPSILONS,
    DEFAULT_PGD_EPS_STEP,
    DEFAULT_PGD_MAX_ITER,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SUPPORTED_ATTACKS,
    AdversarialResult,
    compute_robustness_metrics,
    evaluate_adversarial,
)

_CNN_ROOT = Path(__file__).resolve().parents[1]


# ── contrato Sacred-free / ART-free ──────────────────────────────────────────

def test_module_imports_without_sacred():
    """A avaliação adversarial deve residir num módulo Sacred-free."""
    _assert_imports_with_blocked(("sacred",))


def test_module_imports_without_art():
    """O módulo deve importar sem ART (indisponível na CI enxuta)."""
    _assert_imports_with_blocked(("art",))


def _assert_imports_with_blocked(blocked):
    names = repr(blocked)
    code = (
        "import builtins\n"
        "_real = builtins.__import__\n"
        f"_blocked = {names}\n"
        "def _block(name, *a, **k):\n"
        "    if name in _blocked or any(name.startswith(b + '.') for b in _blocked):\n"
        "        raise ImportError(name + ' bloqueado no teste')\n"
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


def test_default_fgsm_epsilons_are_pixel_space():
    assert DEFAULT_FGSM_EPSILONS == (1 / 255, 2 / 255, 4 / 255, 8 / 255)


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


# ── métricas puras ───────────────────────────────────────────────────────────

def test_metrics_clean_equals_robust_when_no_flip():
    m = compute_robustness_metrics([0, 1, 1], [0, 1, 1], [0, 1, 1])
    assert m["clean_accuracy"] == 100.0
    assert m["robust_accuracy"] == 100.0
    assert m["delta_accuracy"] == 0.0
    assert m["tasr"] == 0.0


def test_metrics_tasr_counts_only_flipped_correct():
    # 4 amostras, todas corretas limpas; ataque derruba 2 → tasr=0.5, robusta=50%.
    clean = [0, 1, 0, 1]
    adv = [0, 1, 1, 0]  # amostras 2 e 3 viram erradas
    labels = [0, 1, 0, 1]
    m = compute_robustness_metrics(clean, adv, labels)
    assert m["clean_accuracy"] == 100.0
    assert m["robust_accuracy"] == 50.0
    assert m["delta_accuracy"] == 50.0
    assert m["tasr"] == 0.5


def test_metrics_tasr_ignores_originally_wrong():
    # Amostra 0 já errada limpa; não conta como sucesso do ataque.
    clean = [1, 1]      # rótulos [0,1] → só a 2ª está correta limpa
    adv = [1, 0]        # a 2ª vira errada
    labels = [0, 1]
    m = compute_robustness_metrics(clean, adv, labels)
    assert m["clean_accuracy"] == 50.0
    assert m["robust_accuracy"] == 0.0
    assert m["tasr"] == 1.0   # 1 de 1 originalmente correta foi derrubada


def test_metrics_empty_is_zeroed():
    m = compute_robustness_metrics([], [], [])
    assert m == {
        "clean_accuracy": 0.0,
        "robust_accuracy": 0.0,
        "delta_accuracy": 0.0,
        "tasr": 0.0,
    }


# ── validação de attack_type (sem ART) ───────────────────────────────────────

def test_evaluate_adversarial_rejects_unknown_attack():
    with pytest.raises(ValueError):
        evaluate_adversarial(
            model=nn.Linear(2, 2), dataloader=[],
            attack_type="deepfool", epsilon=0.01, device=torch.device("cpu"),
        )


def test_default_pgd_params():
    assert DEFAULT_PGD_EPS_STEP == 2 / 255
    assert DEFAULT_PGD_MAX_ITER == 10


def test_fgsm_requires_nb_classes():
    with pytest.raises(ValueError):
        evaluate_adversarial(
            model=nn.Linear(2, 2), dataloader=_tiny_loader(),
            attack_type="fgsm", epsilon=0.01, device=torch.device("cpu"),
            nb_classes=None,
        )


def test_pgd_requires_nb_classes():
    # A checagem de nb_classes ocorre antes de importar o ART (CI-safe).
    with pytest.raises(ValueError):
        evaluate_adversarial(
            model=nn.Linear(2, 2), dataloader=_tiny_loader(),
            attack_type="pgd", epsilon=0.03, device=torch.device("cpu"),
            nb_classes=None,
        )


# ── ramo 'none' (sem ART) ────────────────────────────────────────────────────

def test_none_attack_reports_clean_as_robust():
    model = _MeanBrightnessClassifier()
    loader = _tiny_loader()
    result = evaluate_adversarial(
        model, loader,
        attack_type="none", epsilon=0.0, device=torch.device("cpu"),
    )
    assert result.attack_type == "none"
    assert result.tasr == 0.0
    assert result.delta_accuracy == 0.0
    # Dataset construído linearmente separável → acurácia limpa 100%.
    assert result.robust_accuracy == 100.0
    assert result.extra["clean_accuracy"] == 100.0


# ── FGSM real via ART (guardado) ─────────────────────────────────────────────

def _skip_without_art():
    return pytest.importorskip("art", reason="ART ausente (CI enxuta)")


def test_build_art_classifier_config():
    _skip_without_art()
    from src.use_cases.adversarial import build_art_classifier

    clf = build_art_classifier(
        _MeanBrightnessClassifier(),
        nb_classes=2, device=torch.device("cpu"),
        input_shape=(3, 8, 8),
    )
    assert clf.nb_classes == 2
    assert clf.input_shape == (3, 8, 8)
    assert tuple(clf.clip_values) == (0.0, 1.0)


def test_fgsm_eps_zero_equals_clean():
    _skip_without_art()
    model = _MeanBrightnessClassifier()
    loader = _tiny_loader()

    clean = evaluate_adversarial(
        model, loader, attack_type="none", epsilon=0.0,
        device=torch.device("cpu"),
    )
    adv0 = evaluate_adversarial(
        model, loader, attack_type="fgsm", epsilon=0.0,
        device=torch.device("cpu"), nb_classes=2, input_shape=(3, 8, 8),
    )
    assert adv0.robust_accuracy == clean.robust_accuracy


def test_fgsm_robust_accuracy_is_monotonic():
    _skip_without_art()
    model = _MeanBrightnessClassifier()
    loader = _tiny_loader()

    accuracies = []
    for k in (0, 8, 64, 200):
        result = evaluate_adversarial(
            model, loader, attack_type="fgsm", epsilon=k / 255.0,
            device=torch.device("cpu"), nb_classes=2, input_shape=(3, 8, 8),
        )
        accuracies.append(result.robust_accuracy)
    # Modelo linear ⇒ FGSM degrada a robustez de forma não-crescente.
    assert all(a >= b for a, b in zip(accuracies, accuracies[1:])), accuracies
    assert accuracies[0] >= accuracies[-1]
    assert accuracies[-1] < accuracies[0]


def test_pgd_at_least_as_strong_as_fgsm():
    """Robust Accuracy sob PGD ≤ sob FGSM ao mesmo eps (critério da spec)."""
    _skip_without_art()
    model = _MeanBrightnessClassifier()
    loader = _tiny_loader()

    for k in (64, 128, 200):
        eps = k / 255.0
        fgsm = evaluate_adversarial(
            model, loader, attack_type="fgsm", epsilon=eps,
            device=torch.device("cpu"), nb_classes=2, input_shape=(3, 8, 8),
        )
        pgd = evaluate_adversarial(
            model, loader, attack_type="pgd", epsilon=eps,
            device=torch.device("cpu"), nb_classes=2, input_shape=(3, 8, 8),
            eps_step=eps / 4, max_iter=10,
        )
        assert pgd.robust_accuracy <= fgsm.robust_accuracy + 1e-9, (
            k, pgd.robust_accuracy, fgsm.robust_accuracy
        )


def test_wrapper_clean_parity():
    """A acurácia limpa via wrapper ART coincide com o forward normalizado."""
    _skip_without_art()
    model = _MeanBrightnessClassifier()
    loader = _tiny_loader()

    manual = evaluate_adversarial(
        model, loader, attack_type="none", epsilon=0.0,
        device=torch.device("cpu"),
    ).extra["clean_accuracy"]
    # eps=0 via ART ⇒ predição limpa do wrapper (mesma normalização delegada).
    wrapper = evaluate_adversarial(
        model, loader, attack_type="fgsm", epsilon=0.0,
        device=torch.device("cpu"), nb_classes=2, input_shape=(3, 8, 8),
    ).robust_accuracy
    assert wrapper == manual


# ── fixtures sintéticas ──────────────────────────────────────────────────────

class _MeanBrightnessClassifier(nn.Module):
    """
    Classificador linear determinístico: prevê a classe pelo brilho médio.

    logit_1 − logit_0 ∝ soma dos pixels normalizados ⇒ imagens claras → classe 1,
    escuras → classe 0. Linear ⇒ FGSM produz robustez monotônica em eps.

    Pesos pequenos (±0.01) mantêm o softmax fora da saturação: logits grandes
    zerariam o gradiente e o FGSM não perturbaria nada (`sign(0) = 0`).
    """

    def __init__(self) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(3 * 8 * 8, 2, bias=False)
        with torch.no_grad():
            self.fc.weight.zero_()
            self.fc.weight[0].fill_(-0.01)   # classe 0 favorecida por brilho baixo
            self.fc.weight[1].fill_(0.01)    # classe 1 favorecida por brilho alto

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.flatten(x))


def _tiny_loader() -> DataLoader:
    """8 imagens 3×8×8 em [0,1] linearmente separáveis por brilho, 2 classes."""
    dark = torch.full((4, 3, 8, 8), 0.2)
    bright = torch.full((4, 3, 8, 8), 0.8)
    images = torch.cat([dark, bright], dim=0)
    labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    return DataLoader(TensorDataset(images, labels), batch_size=4, shuffle=False)
