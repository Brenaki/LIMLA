"""
Cenários adversariais que cruzam ataque com compressão JPEG (Issue #12, M5).

Responde à pergunta científica do Stage 3 — a compressão degrada ou mitiga
perturbações adversariais? — avaliando três cenários:

- **A (ataque → compressão):** gera o exemplo adversarial e SÓ ENTÃO o comprime
  em JPEG antes da inferência (mede se a compressão "limpa" a perturbação).
- **B (compressão → ataque):** comprime a imagem limpa e ataca a versão já
  comprimida (mede robustez do modelo sobre o domínio comprimido).
- **C (cruzado por qualidade):** modelo treinado em Qx é atacado com dados de
  qualidade Qy; registra o par `(train_quality, attack_quality)`.

Composição, não reimplementação: reusa as primitivas de `adversarial.py`
(`build_art_classifier`, `build_attack`, `predict_labels`, `predict_numpy`,
`compute_robustness_metrics`). Sacred-free; imports do ART adiados. A compressão
JPEG usa Pillow — que ESTÁ na CI enxuta —, então o ramo `attack_type='none'`
exercita todo o encanamento (compressão + predição) sem ART.

Oficialidade: métricas só são `official` quando derivadas de modelos
`protocol=controlled-v1`; caso contrário, `technical-validation`.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .adversarial import (
    DEFAULT_INPUT_SHAPE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    _gather_inputs,
    build_art_classifier,
    build_attack,
    compute_robustness_metrics,
    predict_labels,
    predict_numpy,
)

# Rótulo de protocolo que qualifica um resultado como oficial.
PROTOCOL_OFFICIAL = "controlled-v1"

# Nomes canônicos dos cenários.
SCENARIOS: Tuple[str, ...] = ("A", "B", "C")


def result_kind(protocol: Optional[str]) -> str:
    """
    Classifica o resultado como 'official' (protocolo controlled-v1) ou
    'technical-validation' (qualquer outro / desconhecido).
    """
    return "official" if protocol == PROTOCOL_OFFICIAL else "technical-validation"


@dataclass
class ScenarioResult:
    """Métricas de robustez de um cenário adversarial (A/B/C)."""

    scenario: str
    attack_type: str
    epsilon: float
    jpeg_quality: Optional[int]
    train_quality: Optional[str]
    attack_quality: Optional[str]
    robust_accuracy: float
    delta_accuracy: float
    tasr: float
    kind: str  # 'official' | 'technical-validation'
    extra: Dict[str, Any] = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# Operador de compressão JPEG (Pillow — disponível na CI enxuta)
# ─────────────────────────────────────────────────────────────────────────────

def jpeg_compress_batch(x, quality: int):
    """
    Comprime um lote numpy de imagens RGB em [0, 1] (N, 3, H, W) em JPEG e
    decodifica de volta para [0, 1], reproduzindo a degradação por qualidade.

    `quality` é o fator JPEG (1–100). A imagem é levada a uint8, salva num buffer
    JPEG e relida — o mesmo caminho lossy que os dados comprimidos do pipeline.
    """
    import io

    import numpy as np
    from PIL import Image

    x = np.asarray(x, dtype="float32")
    out = np.empty_like(x)
    for i in range(x.shape[0]):
        chw = np.clip(x[i], 0.0, 1.0)
        hwc = np.transpose(chw, (1, 2, 0))
        uint8 = (hwc * 255.0 + 0.5).astype("uint8")

        buffer = io.BytesIO()
        Image.fromarray(uint8, mode="RGB").save(
            buffer, format="JPEG", quality=int(quality)
        )
        buffer.seek(0)
        decoded = np.asarray(
            Image.open(buffer).convert("RGB"), dtype="float32"
        ) / 255.0
        out[i] = np.transpose(decoded, (2, 0, 1))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Motor comum: escolhe preditor e ataque conforme haja ART
# ─────────────────────────────────────────────────────────────────────────────

def _predictor_and_attack(
    model: nn.Module,
    *,
    attack_type: str,
    epsilon: float,
    device: torch.device,
    nb_classes: Optional[int],
    mean: Sequence[float],
    std: Sequence[float],
    input_shape: Tuple[int, int, int],
    attack_kwargs: Dict[str, Any],
) -> Tuple[Callable[[Any], List[int]], Optional[Any]]:
    """
    Retorna `(predict_fn, attack)`.

    - `attack_type='none'`: predição por forward normalizado (sem ART); ataque
      None (o "adversarial" é a própria imagem). Ramo executável na CI enxuta.
    - `attack_type in {'fgsm','pgd'}`: monta o wrapper ART; predições e ataque
      passam por ele (mesma normalização delegada → paridade da acurácia limpa).
    """
    if attack_type == "none":
        def predict_fn(arr):
            return predict_numpy(model, arr, mean=mean, std=std, device=device)

        return predict_fn, None

    if nb_classes is None:
        raise ValueError(
            f"nb_classes é obrigatório para o ataque {attack_type.upper()}."
        )

    classifier = build_art_classifier(
        model,
        nb_classes=nb_classes,
        device=device,
        mean=mean,
        std=std,
        input_shape=input_shape,
    )

    def predict_fn(arr):
        return predict_labels(classifier, arr)

    attack = build_attack(
        classifier, attack_type=attack_type, epsilon=epsilon, **attack_kwargs
    )
    return predict_fn, attack


def _finalize(
    *,
    scenario: str,
    attack_type: str,
    epsilon: float,
    jpeg_quality: Optional[int],
    train_quality: Optional[str],
    attack_quality: Optional[str],
    clean_preds: List[int],
    robust_preds: List[int],
    labels: List[int],
    protocol: Optional[str],
    n: int,
) -> ScenarioResult:
    metrics = compute_robustness_metrics(clean_preds, robust_preds, labels)
    return ScenarioResult(
        scenario=scenario,
        attack_type=attack_type,
        epsilon=float(epsilon),
        jpeg_quality=jpeg_quality,
        train_quality=train_quality,
        attack_quality=attack_quality,
        robust_accuracy=metrics["robust_accuracy"],
        delta_accuracy=metrics["delta_accuracy"],
        tasr=metrics["tasr"],
        kind=result_kind(protocol),
        extra={"clean_accuracy": metrics["clean_accuracy"], "n": n},
    )


# ─────────────────────────────────────────────────────────────────────────────
# Cenários
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_scenario_a(
    model: nn.Module,
    dataloader: DataLoader,
    *,
    attack_type: str,
    epsilon: float,
    jpeg_quality: int,
    device: torch.device,
    nb_classes: Optional[int] = None,
    train_quality: Optional[str] = None,
    protocol: Optional[str] = None,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    input_shape: Tuple[int, int, int] = DEFAULT_INPUT_SHAPE,
    **attack_kwargs: Any,
) -> ScenarioResult:
    """Cenário A: gera o adversarial e o comprime em JPEG antes de inferir."""
    x, y = _gather_inputs(dataloader)
    labels = y.tolist()
    predict_fn, attack = _predictor_and_attack(
        model, attack_type=attack_type, epsilon=epsilon, device=device,
        nb_classes=nb_classes, mean=mean, std=std, input_shape=input_shape,
        attack_kwargs=attack_kwargs,
    )
    clean_preds = predict_fn(x)
    adv = x if attack is None else attack.generate(x=x)
    adv_compressed = jpeg_compress_batch(adv, quality=jpeg_quality)
    robust_preds = predict_fn(adv_compressed)
    return _finalize(
        scenario="A", attack_type=attack_type, epsilon=epsilon,
        jpeg_quality=jpeg_quality, train_quality=train_quality,
        attack_quality=str(jpeg_quality), clean_preds=clean_preds,
        robust_preds=robust_preds, labels=labels, protocol=protocol, n=len(labels),
    )


def evaluate_scenario_b(
    model: nn.Module,
    dataloader: DataLoader,
    *,
    attack_type: str,
    epsilon: float,
    jpeg_quality: int,
    device: torch.device,
    nb_classes: Optional[int] = None,
    train_quality: Optional[str] = None,
    protocol: Optional[str] = None,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    input_shape: Tuple[int, int, int] = DEFAULT_INPUT_SHAPE,
    **attack_kwargs: Any,
) -> ScenarioResult:
    """Cenário B: comprime a imagem limpa e ataca a versão já comprimida."""
    x, y = _gather_inputs(dataloader)
    labels = y.tolist()
    predict_fn, attack = _predictor_and_attack(
        model, attack_type=attack_type, epsilon=epsilon, device=device,
        nb_classes=nb_classes, mean=mean, std=std, input_shape=input_shape,
        attack_kwargs=attack_kwargs,
    )
    x_compressed = jpeg_compress_batch(x, quality=jpeg_quality)
    # Baseline limpa do cenário B é a imagem comprimida (sem ataque).
    clean_preds = predict_fn(x_compressed)
    adv = x_compressed if attack is None else attack.generate(x=x_compressed)
    robust_preds = predict_fn(adv)
    return _finalize(
        scenario="B", attack_type=attack_type, epsilon=epsilon,
        jpeg_quality=jpeg_quality, train_quality=train_quality,
        attack_quality=str(jpeg_quality), clean_preds=clean_preds,
        robust_preds=robust_preds, labels=labels, protocol=protocol, n=len(labels),
    )


def evaluate_scenario_c(
    model: nn.Module,
    dataloader: DataLoader,
    *,
    attack_type: str,
    epsilon: float,
    train_quality: str,
    attack_quality: str,
    device: torch.device,
    nb_classes: Optional[int] = None,
    protocol: Optional[str] = None,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    input_shape: Tuple[int, int, int] = DEFAULT_INPUT_SHAPE,
    **attack_kwargs: Any,
) -> ScenarioResult:
    """
    Cenário C: ataque cruzado por qualidade. O `dataloader` traz dados da
    qualidade `attack_quality`; o modelo foi treinado em `train_quality`. Sem
    reaplicar compressão — o par (Qx, Qy) é o objeto de estudo.
    """
    x, y = _gather_inputs(dataloader)
    labels = y.tolist()
    predict_fn, attack = _predictor_and_attack(
        model, attack_type=attack_type, epsilon=epsilon, device=device,
        nb_classes=nb_classes, mean=mean, std=std, input_shape=input_shape,
        attack_kwargs=attack_kwargs,
    )
    clean_preds = predict_fn(x)
    adv = x if attack is None else attack.generate(x=x)
    robust_preds = predict_fn(adv)
    return _finalize(
        scenario="C", attack_type=attack_type, epsilon=epsilon,
        jpeg_quality=None, train_quality=train_quality,
        attack_quality=attack_quality, clean_preds=clean_preds,
        robust_preds=robust_preds, labels=labels, protocol=protocol, n=len(labels),
    )
