"""
Testes de independência dos quatro seeds (protocolo controlled-v1).

Garante que variar apenas ``data_order_id`` altera SOMENTE a ordem de
apresentação — sem contaminar split, inicialização do modelo ou augmentation.
"""

import random

import numpy as np
import pytest
import torch

from src.infrastructure.model_builder import build_model
from src.infrastructure.seeding import (
    SeedSet,
    derive_seeds,
    make_worker_init_fn,
    seed_everything,
)


# ── derive_seeds ─────────────────────────────────────────────────────────────

def test_derive_seeds_defaults():
    """Com defaults, os quatro seeds valem o seed base (data_order_id=0)."""
    seeds = derive_seeds()
    assert seeds == SeedSet(42, 42, 42, 42)


def test_data_order_seed_formula():
    """data_order_seed = base + data_order_id * 1000."""
    assert derive_seeds(42, 0).data_order_seed == 42
    assert derive_seeds(42, 1).data_order_seed == 1042
    assert derive_seeds(42, 5).data_order_seed == 5042
    assert derive_seeds(7, 3).data_order_seed == 3007


@pytest.mark.parametrize("data_order_id", [0, 1, 2, 10])
def test_fixed_seeds_independent_of_data_order(data_order_id):
    """split/model_init/augmentation NÃO dependem de data_order_id."""
    base = derive_seeds(42, 0)
    other = derive_seeds(42, data_order_id)
    assert other.split_seed == base.split_seed
    assert other.model_init_seed == base.model_init_seed
    assert other.augmentation_seed == base.augmentation_seed


def test_only_data_order_seed_changes():
    """Variar data_order_id altera apenas data_order_seed."""
    a = derive_seeds(42, 0)
    b = derive_seeds(42, 1)
    assert a.data_order_seed != b.data_order_seed
    assert (a.split_seed, a.model_init_seed, a.augmentation_seed) == (
        b.split_seed,
        b.model_init_seed,
        b.augmentation_seed,
    )


# ── seed_everything ──────────────────────────────────────────────────────────

def test_seed_everything_is_reproducible():
    """Mesmo seed → mesmas amostras de random/numpy/torch."""
    seed_everything(123)
    draws = (random.random(), float(np.random.rand()), float(torch.rand(1)))

    seed_everything(123)
    draws2 = (random.random(), float(np.random.rand()), float(torch.rand(1)))

    assert draws == draws2


# ── make_worker_init_fn ──────────────────────────────────────────────────────

def _worker_rng_snapshot(augmentation_seed: int, worker_id: int = 0):
    """Aplica o worker_init_fn e captura o estado dos três RNGs."""
    init = make_worker_init_fn(augmentation_seed)
    init(worker_id)
    return (random.random(), float(np.random.rand()), float(torch.rand(1)))


def test_worker_seed_independent_of_data_order():
    """
    Como augmentation_seed independe de data_order_id, o estado dos workers é
    idêntico ao variar apenas a ordem de apresentação.
    """
    aug_a = derive_seeds(42, 0).augmentation_seed
    aug_b = derive_seeds(42, 7).augmentation_seed
    assert aug_a == aug_b
    assert _worker_rng_snapshot(aug_a) == _worker_rng_snapshot(aug_b)


def test_worker_seed_varies_per_worker_id():
    """Workers distintos recebem seeds distintos (evita duplicar augmentation)."""
    aug = derive_seeds(42, 0).augmentation_seed
    assert _worker_rng_snapshot(aug, worker_id=0) != _worker_rng_snapshot(aug, worker_id=1)


# ── Independência da inicialização do modelo ────────────────────────────────

def _first_linear_weight(model) -> torch.Tensor:
    """Retorna o peso do primeiro Linear do classificador (init aleatório)."""
    for module in model.classifier:
        if isinstance(module, torch.nn.Linear):
            return module.weight.detach().clone()
    raise AssertionError("Classificador sem camada Linear")


def test_model_init_identical_across_data_order():
    """
    Critério de aceite: mesma inicialização de modelo sob data_order_id
    diferentes (model_init_seed é o mesmo).
    """
    seeds_a = derive_seeds(42, 0)
    seeds_b = derive_seeds(42, 3)

    seed_everything(seeds_a.model_init_seed)
    weight_a = _first_linear_weight(
        build_model("MobileNetV2", num_classes=3, pretrained=False)
    )

    seed_everything(seeds_b.model_init_seed)
    weight_b = _first_linear_weight(
        build_model("MobileNetV2", num_classes=3, pretrained=False)
    )

    assert torch.equal(weight_a, weight_b)
