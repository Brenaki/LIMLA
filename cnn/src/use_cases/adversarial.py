"""
Avaliação adversarial (protocolo controlled-v1) — módulo isolado e SEM Sacred.

A decomposição do entry point (Issue #9) reservou aqui o *contrato* da avaliação
adversarial. A Issue #11 implementou FGSM via ART; a Issue #12 adiciona PGD
(`ProjectedGradientDescent`, iterativo) sobre o mesmo wrapper. Os três cenários
que cruzam ataque com compressão JPEG (A/B/C) vivem em `adversarial_scenarios.py`,
que compõe as primitivas daqui (`build_art_classifier`, `build_attack`,
`predict_labels`, `compute_robustness_metrics`).

Princípios de projeto:
- **Sacred-free**: scripts e testes importam e compõem este módulo sem arrastar
  a camada de tracking.
- **ART com import adiado**: `adversarial-robustness-toolbox` NÃO está na CI
  enxuta (só torch/pillow). Os imports do ART vivem dentro das funções que os
  usam, de modo que o módulo permaneça importável sem ART; a lógica pura de
  métricas (`compute_robustness_metrics`) roda em qualquer ambiente.
- **Epsilon em espaço de pixel**: o wrapper recebe a entrada em [0, 1] com
  `clip_values=(0,1)` e delega a normalização ImageNet via `preprocessing`,
  tornando `eps` interpretável em unidades de pixel (`k/255`).
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Ataques suportados pelo protocolo; 'none' desliga a avaliação adversarial.
SUPPORTED_ATTACKS: List[str] = ["none", "fgsm", "pgd"]

# Normalização ImageNet delegada ao wrapper ART (entrada do loader em [0, 1]).
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

# Grade padrão de epsilons FGSM em espaço de pixel (design.md): {1,2,4,8}/255.
DEFAULT_FGSM_EPSILONS: Tuple[float, ...] = (1 / 255, 2 / 255, 4 / 255, 8 / 255)

# Padrões do PGD (design.md): passo por iteração e número de iterações.
DEFAULT_PGD_EPS_STEP: float = 2 / 255
DEFAULT_PGD_MAX_ITER: int = 10

# Formato de entrada esperado pelos modelos (transfer learning ImageNet).
DEFAULT_INPUT_SHAPE: Tuple[int, int, int] = (3, 224, 224)


@dataclass
class AdversarialResult:
    """
    Métricas de robustez de uma avaliação adversarial.

    robust_accuracy: acurácia sob ataque (%).
    tasr: taxa de sucesso do ataque — fração das amostras originalmente corretas
        que o ataque passou a classificar errado (equivalente ao
        `compute_success` não-alvo do ART, restrito ao subconjunto correto).
    delta_accuracy: queda de acurácia (limpa − adversarial), em pontos %.
    """

    attack_type: str
    epsilon: float
    robust_accuracy: float
    tasr: float
    delta_accuracy: float
    extra: Dict[str, Any] = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# Métricas puras (sem torch/ART) — testáveis em qualquer ambiente
# ─────────────────────────────────────────────────────────────────────────────

def compute_robustness_metrics(
    clean_preds: Sequence[int],
    adv_preds: Sequence[int],
    labels: Sequence[int],
) -> Dict[str, float]:
    """
    Deriva métricas de robustez a partir de predições limpas, adversariais e
    rótulos verdadeiros — função pura, sem dependências pesadas.

    Returns:
        Dicionário com `clean_accuracy`, `robust_accuracy`, `delta_accuracy`
        (todas em %) e `tasr` (fração em [0, 1]).
    """
    n = len(labels)
    if n == 0:
        return {
            "clean_accuracy": 0.0,
            "robust_accuracy": 0.0,
            "delta_accuracy": 0.0,
            "tasr": 0.0,
        }

    clean_correct = [c == t for c, t in zip(clean_preds, labels)]
    adv_correct = [a == t for a, t in zip(adv_preds, labels)]

    clean_accuracy = 100.0 * sum(clean_correct) / n
    robust_accuracy = 100.0 * sum(adv_correct) / n
    delta_accuracy = clean_accuracy - robust_accuracy

    n_clean_correct = sum(clean_correct)
    if n_clean_correct == 0:
        tasr = 0.0
    else:
        flipped = sum(
            1 for cc, ac in zip(clean_correct, adv_correct) if cc and not ac
        )
        tasr = flipped / n_clean_correct

    return {
        "clean_accuracy": clean_accuracy,
        "robust_accuracy": robust_accuracy,
        "delta_accuracy": delta_accuracy,
        "tasr": tasr,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Coleta de entradas e predição limpa (sem ART)
# ─────────────────────────────────────────────────────────────────────────────

def _gather_inputs(dataloader: DataLoader):
    """
    Empilha todas as imagens ([0, 1]) e rótulos do loader em arrays numpy.

    O ART opera sobre o array completo (idioma da biblioteca); o batching
    interno da geração/predição é responsabilidade do próprio ART.
    """
    import numpy as np

    xs: List[Any] = []
    ys: List[Any] = []
    for images, labels in dataloader:
        xs.append(images.detach().cpu().numpy())
        ys.append(labels.detach().cpu().numpy())

    if not xs:
        empty_x = np.empty((0, *DEFAULT_INPUT_SHAPE), dtype="float32")
        return empty_x, np.empty((0,), dtype="int64")
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def _predict_clean(
    model: nn.Module,
    dataloader: DataLoader,
    *,
    mean: Sequence[float],
    std: Sequence[float],
    device: torch.device,
) -> Tuple[List[int], List[int]]:
    """
    Predição limpa aplicando a normalização ImageNet manualmente (sem ART).

    Recebe imagens em [0, 1] e normaliza `(x - mean) / std` antes do forward,
    reproduzindo o forward do wrapper ART sem depender dele — usado no caminho
    `attack_type='none'` para manter esse ramo executável na CI enxuta.
    """
    model = model.to(device)
    model.eval()
    mean_t = torch.tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    preds: List[int] = []
    all_labels: List[int] = []
    with torch.no_grad():
        for images, labels in dataloader:
            x = images.to(device, dtype=torch.float32)
            logits = model((x - mean_t) / std_t)
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
    return preds, all_labels


def predict_numpy(
    model: nn.Module,
    x,
    *,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    device: torch.device,
    batch_size: int = 256,
) -> List[int]:
    """
    Prediz rótulos para um lote numpy em [0, 1], normalizando manualmente (sem
    ART). Usado pelos cenários (adversarial_scenarios.py) para prever imagens
    já comprimidas no ramo `attack_type='none'`, mantendo-o executável sem ART.
    """
    model = model.to(device)
    model.eval()
    mean_t = torch.tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    x_t = torch.as_tensor(x, dtype=torch.float32, device=device)
    preds: List[int] = []
    with torch.no_grad():
        for start in range(0, x_t.shape[0], batch_size):
            batch = x_t[start:start + batch_size]
            logits = model((batch - mean_t) / std_t)
            preds.extend(logits.argmax(dim=1).cpu().tolist())
    return preds


# ─────────────────────────────────────────────────────────────────────────────
# Wrapper ART
# ─────────────────────────────────────────────────────────────────────────────

def build_art_classifier(
    model: nn.Module,
    *,
    nb_classes: int,
    device: torch.device,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    input_shape: Tuple[int, int, int] = DEFAULT_INPUT_SHAPE,
):
    """
    Envolve o modelo PyTorch num `PyTorchClassifier` do ART, em espaço de pixel.

    Entrada em [0, 1] com `clip_values=(0, 1)`; a normalização ImageNet é
    delegada via `preprocessing=(mean, std)`, de modo que `eps` seja
    interpretável em pixels. Import do ART adiado (indisponível na CI enxuta).
    """
    import numpy as np
    from art.estimators.classification import PyTorchClassifier

    model = model.to(device)
    model.eval()

    mean_arr = np.asarray(mean, dtype="float32").reshape((len(mean), 1, 1))
    std_arr = np.asarray(std, dtype="float32").reshape((len(std), 1, 1))

    return PyTorchClassifier(
        model=model,
        loss=nn.CrossEntropyLoss(),
        input_shape=input_shape,
        nb_classes=nb_classes,
        clip_values=(0.0, 1.0),
        preprocessing=(mean_arr, std_arr),
        device_type="gpu" if device.type == "cuda" else "cpu",
    )


def build_attack(classifier, *, attack_type: str, epsilon: float, **kwargs: Any):
    """
    Constrói o objeto de ataque do ART (FGSM ou PGD) sobre um classificador.

    FGSM (`FastGradientMethod`) é o passo único; PGD (`ProjectedGradientDescent`)
    é iterativo com `eps_step`/`max_iter` configuráveis (padrões em
    DEFAULT_PGD_*). Import do ART adiado. Primitiva reutilizada pelos cenários
    A/B/C (Issue #12), que intercalam compressão entre gerar e prever.
    """
    if attack_type == "fgsm":
        from art.attacks.evasion import FastGradientMethod

        return FastGradientMethod(estimator=classifier, eps=float(epsilon), **kwargs)

    if attack_type == "pgd":
        from art.attacks.evasion import ProjectedGradientDescent

        params: Dict[str, Any] = {
            "eps": float(epsilon),
            "eps_step": float(kwargs.pop("eps_step", DEFAULT_PGD_EPS_STEP)),
            "max_iter": int(kwargs.pop("max_iter", DEFAULT_PGD_MAX_ITER)),
        }
        params.update(kwargs)
        return ProjectedGradientDescent(estimator=classifier, **params)

    raise ValueError(f"Ataque sem construtor ART: {attack_type!r}.")


def predict_labels(classifier, x) -> List[int]:
    """Rótulos preditos (argmax) pelo classificador ART para um lote numpy."""
    return classifier.predict(x).argmax(axis=1).tolist()


# ─────────────────────────────────────────────────────────────────────────────
# Avaliação adversarial
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_adversarial(
    model: nn.Module,
    dataloader: DataLoader,
    *,
    attack_type: str,
    epsilon: float,
    device: torch.device,
    clean_accuracy: Optional[float] = None,
    nb_classes: Optional[int] = None,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    input_shape: Tuple[int, int, int] = DEFAULT_INPUT_SHAPE,
    **attack_kwargs: Any,
) -> AdversarialResult:
    """
    Avalia o modelo sob ataque adversarial e retorna métricas de robustez.

    Args:
        model: Modelo já treinado a ser atacado.
        dataloader: Loader do conjunto a atacar, com imagens em [0, 1] (RAW, sem
            `Normalize` — a normalização é delegada ao wrapper ART).
        attack_type: Um de SUPPORTED_ATTACKS. 'none' apenas mede a acurácia
            limpa (robust == clean); 'fgsm' aplica FGSM; 'pgd' aplica PGD
            iterativo (`eps_step`/`max_iter` via **attack_kwargs).
        epsilon: Orçamento de perturbação L-infinito em espaço de pixel.
        device: Dispositivo de execução.
        clean_accuracy: Ignorado para 'fgsm'/'pgd'/'none' (a acurácia limpa é
            medida a partir das predições); mantido por compatibilidade.
        nb_classes: Número de classes — obrigatório para FGSM/PGD (wrapper ART).
        mean, std: Normalização delegada ao wrapper.
        input_shape: Forma da entrada do modelo.
        **attack_kwargs: Parâmetros extras do ataque (ex.: `eps_step`, `max_iter`
            do PGD) repassados ao construtor do ART.
    """
    if attack_type not in SUPPORTED_ATTACKS:
        raise ValueError(
            f"attack_type inválido: {attack_type!r}. "
            f"Suportados: {SUPPORTED_ATTACKS}"
        )

    if attack_type == "none":
        # Sem ataque: robust == clean. Ramo sem ART (executável na CI enxuta).
        clean_preds, labels = _predict_clean(
            model, dataloader, mean=mean, std=std, device=device
        )
        metrics = compute_robustness_metrics(clean_preds, clean_preds, labels)
        return AdversarialResult(
            attack_type="none",
            epsilon=0.0,
            robust_accuracy=metrics["robust_accuracy"],
            tasr=0.0,
            delta_accuracy=0.0,
            extra={
                "clean_accuracy": metrics["clean_accuracy"],
                "n": len(labels),
            },
        )

    # ── FGSM / PGD (ART) ────────────────────────────────────────────────────
    if nb_classes is None:
        raise ValueError(
            f"nb_classes é obrigatório para o ataque {attack_type.upper()}."
        )

    x, y = _gather_inputs(dataloader)
    labels = y.tolist()

    classifier = build_art_classifier(
        model,
        nb_classes=nb_classes,
        device=device,
        mean=mean,
        std=std,
        input_shape=input_shape,
    )

    clean_preds = predict_labels(classifier, x)

    attack = build_attack(
        classifier, attack_type=attack_type, epsilon=epsilon, **attack_kwargs
    )
    x_adv = attack.generate(x=x)
    adv_preds = predict_labels(classifier, x_adv)

    metrics = compute_robustness_metrics(clean_preds, adv_preds, labels)
    return AdversarialResult(
        attack_type=attack_type,
        epsilon=float(epsilon),
        robust_accuracy=metrics["robust_accuracy"],
        tasr=metrics["tasr"],
        delta_accuracy=metrics["delta_accuracy"],
        extra={
            "clean_accuracy": metrics["clean_accuracy"],
            "n": len(labels),
        },
    )
