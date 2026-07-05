"""
Augmentation determinística por amostra (protocolo controlled-v1).

As augmentations clássicas do torchvision (`RandomCrop`, `RandomHorizontalFlip`)
consomem o RNG global dentro do `__getitem__`, acoplando a transformação à ordem
de apresentação — o que contaminaria o estudo de `data_order_id`.

Aqui a augmentation de treino é derivada de `hash(stem + augmentation_seed +
epoch)`. Assim, a mesma imagem na mesma época recebe exatamente a mesma
transformação, independentemente do `data_order_id`; e a augmentation varia
entre épocas. A política `v1` reproduz o comportamento atual:
Resize 256 → RandomCrop 224 → HFlip 0.5 → ToTensor → Normalize ImageNet.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import torchvision.transforms.functional as F
from PIL import Image
from torch import Tensor

# Constantes ImageNet — mesma normalização do pipeline clássico.
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]

_RESIZE = 256
_CROP = 224
_FLIP_P = 0.5


def sample_seed(stem: str, augmentation_seed: int, epoch: int) -> int:
    """
    Deriva um seed estável de 64 bits para ``(stem, augmentation_seed, epoch)``.

    Usa SHA-256 (hash estável entre processos/execuções, ao contrário de
    ``hash()`` builtin que é randomizado por processo).
    """
    key = f"{stem}|{augmentation_seed}|{epoch}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:8], "big")


@dataclass(frozen=True)
class DeterministicAugmentationV1:
    """
    Política de augmentation ``v1``, determinística por amostra.

    Reproduz Resize 256 → RandomCrop 224 → HFlip 0.5 → ToTensor →
    Normalize ImageNet, mas com crop e flip derivados de
    ``hash(stem + augmentation_seed + epoch)`` em vez do RNG global.
    """

    version: str = "v1"
    resize: int = _RESIZE
    crop: int = _CROP
    flip_p: float = _FLIP_P
    mean: List[float] = field(default_factory=lambda: list(_IMAGENET_MEAN))
    std: List[float] = field(default_factory=lambda: list(_IMAGENET_STD))

    def __call__(
        self,
        image: Image.Image,
        stem: str,
        augmentation_seed: int,
        epoch: int,
    ) -> Tensor:
        """Aplica a augmentation determinística e devolve o tensor normalizado."""
        rng = random.Random(sample_seed(stem, augmentation_seed, epoch))

        # Resize determinístico para (resize, resize).
        image = F.resize(image, [self.resize, self.resize])

        # RandomCrop determinístico: offset em [0, resize - crop] (inclusive),
        # espelhando torchvision.transforms.RandomCrop.get_params.
        max_offset = self.resize - self.crop
        top = rng.randint(0, max_offset)
        left = rng.randint(0, max_offset)
        image = F.crop(image, top, left, self.crop, self.crop)

        # RandomHorizontalFlip determinístico.
        if rng.random() < self.flip_p:
            image = F.hflip(image)

        tensor = F.to_tensor(image)
        return F.normalize(tensor, self.mean, self.std)

    def describe(self) -> Dict[str, Any]:
        """Retorna representação serializável e versionada da política."""
        return {
            "version": self.version,
            "seed_formula": "hash(stem + augmentation_seed + epoch)",
            "transforms": [
                {"name": "Resize", "size": [self.resize, self.resize]},
                {"name": "RandomCrop", "size": self.crop, "deterministic": True},
                {"name": "RandomHorizontalFlip", "p": self.flip_p, "deterministic": True},
                {"name": "ToTensor"},
                {"name": "Normalize", "mean": self.mean, "std": self.std},
            ],
        }

    def save(self, path) -> None:
        """Exporta a política como artefato JSON versionado (`v1`)."""
        Path(path).write_text(
            json.dumps(self.describe(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


class DeterministicAugmentationMixin:
    """
    Mixin para datasets: aplica a política determinística quando presente,
    senão cai no ``transform`` clássico.

    O dataset deve definir ``augmentation_policy``, ``augmentation_seed``,
    ``transform`` e ``epoch`` (defaults abaixo garantem retrocompatibilidade).
    O loop de treino chama ``set_epoch`` a cada época para variar a augmentation.
    """

    augmentation_policy: Optional[DeterministicAugmentationV1] = None
    augmentation_seed: int = 0
    transform: Optional[callable] = None
    epoch: int = 0

    def set_epoch(self, epoch: int) -> None:
        """Atualiza a época corrente (afeta a augmentation determinística)."""
        self.epoch = int(epoch)

    def apply_transform(self, image: Image.Image, img_path: str) -> Tensor:
        """
        Aplica augmentation determinística (por stem/epoch) ou transform clássico.

        Args:
            image: Imagem PIL já convertida para RGB.
            img_path: Caminho do arquivo — o stem é derivado dele.
        """
        if self.augmentation_policy is not None:
            stem = Path(img_path).stem
            return self.augmentation_policy(
                image, stem, self.augmentation_seed, self.epoch
            )
        if self.transform is not None:
            return self.transform(image)
        return image
