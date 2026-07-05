"""
Seeds independentes para reprodutibilidade controlada (protocolo controlled-v1).

Separa a aleatoriedade em quatro eixos independentes para que variar apenas a
ordem de apresentação dos dados (``data_order_id``) NÃO contamine o split, a
inicialização do modelo nem a augmentation:

- ``split_seed``:        controla a divisão treino/val/test.
- ``model_init_seed``:   controla a inicialização dos pesos do modelo.
- ``augmentation_seed``: controla a augmentation e o RNG dos workers.
- ``data_order_seed``:   controla APENAS a ordem de apresentação (shuffle).

Os três primeiros permanecem fixos no seed base; só ``data_order_seed`` varia
com ``data_order_id`` (``data_order_seed = seed_base + data_order_id * 1000``).
"""

import random
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

# Passo entre ordens de apresentação. Grande o bastante para não colidir com
# os seeds base fixos ao variar data_order_id.
_DATA_ORDER_STEP = 1000


@dataclass(frozen=True)
class SeedSet:
    """Conjunto de quatro seeds independentes (protocolo controlled-v1)."""

    split_seed: int
    model_init_seed: int
    augmentation_seed: int
    data_order_seed: int


def derive_seeds(base_seed: int = 42, data_order_id: int = 0) -> SeedSet:
    """
    Deriva os quatro seeds independentes a partir de um seed base.

    ``split_seed``, ``model_init_seed`` e ``augmentation_seed`` ficam fixos no
    seed base — independem de ``data_order_id``. Apenas ``data_order_seed``
    incorpora ``data_order_id``, de modo que variar a ordem de apresentação não
    altera split, inicialização do modelo nem augmentation.

    Args:
        base_seed: Seed base (fixo em 42 no protocolo controlled-v1).
        data_order_id: Índice da ordem de apresentação (0 = ordem canônica).

    Returns:
        SeedSet com os quatro seeds independentes.
    """
    return SeedSet(
        split_seed=base_seed,
        model_init_seed=base_seed,
        augmentation_seed=base_seed,
        data_order_seed=base_seed + data_order_id * _DATA_ORDER_STEP,
    )


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """
    Semeia o RNG global do processo (random, numpy e torch).

    Args:
        seed: Valor do seed.
        deterministic: Se True, força algoritmos determinísticos no cuDNN/torch
            (mais lento). Não altera flags quando False.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True)
        except Exception as e:  # pragma: no cover - depende do backend
            print(f"AVISO: Não foi possível habilitar algoritmos determinísticos: {e}")


def make_worker_init_fn(augmentation_seed: int) -> Callable[[int], None]:
    """
    Cria um ``worker_init_fn`` semeado a partir de ``augmentation_seed``.

    Cada worker recebe ``augmentation_seed + worker_id`` como seed de random,
    numpy e torch — independente do generator do DataLoader (que controla apenas
    a ordem). Assim, variar ``data_order_id`` não altera a augmentation nem o
    estado dos workers.

    Args:
        augmentation_seed: Seed base da augmentation/workers.

    Returns:
        Função ``worker_init_fn(worker_id)`` para o DataLoader.
    """

    def _init(worker_id: int) -> None:
        worker_seed = (augmentation_seed + worker_id) % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return _init
