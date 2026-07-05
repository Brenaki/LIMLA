"""
Testes da augmentation determinística por amostra (protocolo controlled-v1).

Garante que a mesma imagem, na mesma época, recebe a mesma augmentation
independentemente da ordem de apresentação (data_order_id), e que a augmentation
varia entre épocas. Também valida a política versionada `v1` serializável.
"""

import json
import random

import numpy as np
import torch
from PIL import Image

from src.data.augmentation import (
    DeterministicAugmentationMixin,
    DeterministicAugmentationV1,
    sample_seed,
)


def _gradient_image(w: int = 140, h: int = 120) -> Image.Image:
    """Imagem RGB não-uniforme (gradiente) — crop/flip produzem saídas distintas."""
    img = Image.new("RGB", (w, h))
    px = img.load()
    for x in range(w):
        for y in range(h):
            px[x, y] = (x % 256, y % 256, (x + y) % 256)
    return img


def _perturb_global_rng(seed: int) -> None:
    """Altera o RNG global (simula ordens de apresentação diferentes)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ── sample_seed ──────────────────────────────────────────────────────────────

def test_sample_seed_is_stable_and_distinct():
    """Determinístico por chave; muda com stem, augmentation_seed e epoch."""
    base = sample_seed("cat_01", 42, 0)
    assert base == sample_seed("cat_01", 42, 0)          # estável
    assert base != sample_seed("cat_02", 42, 0)          # muda por stem
    assert base != sample_seed("cat_01", 43, 0)          # muda por seed
    assert base != sample_seed("cat_01", 42, 1)          # muda por época


# ── Determinismo / independência da ordem ────────────────────────────────────

def test_same_image_same_epoch_identical_across_orders():
    """
    Critério de aceite: mesma imagem, mesma época → augmentation idêntica sob
    duas ordens de apresentação diferentes (RNG global perturbado de formas
    distintas antes de cada chamada).
    """
    policy = DeterministicAugmentationV1()
    img = _gradient_image()

    _perturb_global_rng(1)
    out_a = policy(img, "gato/img_007", 42, 3)

    _perturb_global_rng(9999)
    out_b = policy(img, "gato/img_007", 42, 3)

    assert torch.equal(out_a, out_b)


def test_output_shape_and_type():
    """Saída é tensor float normalizado 3×224×224."""
    out = DeterministicAugmentationV1()(_gradient_image(), "s", 42, 0)
    assert out.shape == (3, 224, 224)
    assert out.dtype == torch.float32


def test_augmentation_varies_between_epochs():
    """A augmentation pode/deve variar entre épocas para a mesma imagem."""
    policy = DeterministicAugmentationV1()
    img = _gradient_image()
    signatures = {
        policy(img, "gato/img_007", 42, epoch).numpy().tobytes()
        for epoch in range(8)
    }
    assert len(signatures) > 1


def test_augmentation_independent_of_augmentation_seed_value():
    """Seeds de augmentation diferentes produzem augmentations diferentes."""
    img = _gradient_image()
    policy = DeterministicAugmentationV1()
    a = policy(img, "gato/img_007", 42, 0)
    b = policy(img, "gato/img_007", 1042, 0)
    assert not torch.equal(a, b)


# ── Política versionada / serializável ───────────────────────────────────────

def test_describe_is_versioned_v1():
    desc = DeterministicAugmentationV1().describe()
    assert desc["version"] == "v1"
    names = [t["name"] for t in desc["transforms"]]
    assert names == ["Resize", "RandomCrop", "RandomHorizontalFlip", "ToTensor", "Normalize"]
    assert desc["seed_formula"] == "hash(stem + augmentation_seed + epoch)"


def test_policy_exports_versioned_artifact(tmp_path):
    """Critério de aceite: política exportável como artefato versionado v1."""
    out = tmp_path / "augmentation_v1.json"
    DeterministicAugmentationV1().save(out)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["version"] == "v1"
    assert len(loaded["transforms"]) == 5


# ── Mixin ────────────────────────────────────────────────────────────────────

class _DummyDataset(DeterministicAugmentationMixin):
    """Dataset mínimo para exercitar o mixin sem I/O de disco."""


def test_mixin_prefers_policy_and_tracks_epoch():
    ds = _DummyDataset()
    ds.augmentation_policy = DeterministicAugmentationV1()
    ds.augmentation_seed = 42
    ds.epoch = 0
    img = _gradient_image()

    out_epoch0 = ds.apply_transform(img, "/data/gato/img_007.png")
    ds.set_epoch(5)
    assert ds.epoch == 5
    out_epoch5 = ds.apply_transform(img, "/data/gato/img_007.png")

    assert out_epoch0.shape == (3, 224, 224)
    # A época mudou o seed por amostra → saída diferente.
    assert not torch.equal(out_epoch0, out_epoch5)


def test_mixin_falls_back_to_classic_transform():
    """Sem política, usa o transform clássico (backward-compat)."""
    ds = _DummyDataset()
    ds.augmentation_policy = None
    ds.transform = lambda image: "TRANSFORMED"
    assert ds.apply_transform(_gradient_image(), "/x/y.png") == "TRANSFORMED"
