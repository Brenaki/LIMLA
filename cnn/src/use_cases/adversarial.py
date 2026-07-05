"""
Avaliação adversarial (protocolo controlled-v1) — módulo isolado e SEM Sacred.

A decomposição do entry point (Issue #9) reserva aqui o *contrato* da avaliação
adversarial, reutilizável por scripts standalone e pelo runner da matriz. A
implementação dos ataques chega depois: ART + FGSM na Issue #11 e PGD na
Issue #12. Manter o contrato Sacred-free garante que scripts e testes possam
importar e compor este módulo sem arrastar a camada de tracking.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Ataques suportados pelo protocolo; 'none' desliga a avaliação adversarial.
SUPPORTED_ATTACKS: List[str] = ["none", "fgsm", "pgd"]


@dataclass
class AdversarialResult:
    """
    Métricas de robustez de uma avaliação adversarial.

    robust_accuracy: acurácia sob ataque.
    tasr: taxa de sucesso do ataque (Targeted/Attack Success Rate).
    delta_accuracy: queda de acurácia (limpa − adversarial).
    """

    attack_type: str
    epsilon: float
    robust_accuracy: float
    tasr: float
    delta_accuracy: float
    extra: Dict[str, Any] = field(default_factory=dict)


def evaluate_adversarial(
    model: nn.Module,
    dataloader: DataLoader,
    *,
    attack_type: str,
    epsilon: float,
    device: torch.device,
    clean_accuracy: Optional[float] = None,
    **attack_kwargs: Any,
) -> AdversarialResult:
    """
    Avalia o modelo sob ataque adversarial e retorna métricas de robustez.

    Contrato definido na decomposição do entry point (Issue #9). A implementação
    dos ataques chega nas Issues #11 (ART/FGSM) e #12 (PGD); até lá esta função
    sinaliza a ausência explicitamente, em vez de silenciar.

    Args:
        model: Modelo já treinado a ser atacado.
        dataloader: Loader do conjunto a atacar (entrada em [0, 1]).
        attack_type: Um de SUPPORTED_ATTACKS.
        epsilon: Orçamento de perturbação L-infinito.
        device: Dispositivo de execução.
        clean_accuracy: Acurácia limpa de referência (para delta_accuracy).
        **attack_kwargs: Parâmetros específicos do ataque (ex.: passos do PGD).
    """
    raise NotImplementedError(
        "Avaliação adversarial chega nas Issues #11 (ART/FGSM) e #12 (PGD). "
        "Este módulo define o contrato Sacred-free reutilizável por scripts "
        "standalone e pelo runner da matriz."
    )
