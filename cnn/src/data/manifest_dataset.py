"""
Dataset PyTorch orientado a manifest.vls.
Carrega imagens a partir de um manifest TOML ao invés de varredura de pastas.

Estrutura esperada em disco: {data_dir}/{quality.path}/{class}/{stem}.{ext}
O manifest declara quais stems pertencem a cada split/run.
"""

import tomllib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset

from .augmentation import DeterministicAugmentationMixin, DeterministicAugmentationV1
from .quality_paths import (
    QualityValue,
    find_manifest_quality_entry,
    resolve_manifest_image_path,
)


def load_manifest(manifest_path: str) -> dict:
    """
    Lê e retorna o manifest.vls como dicionário Python.

    Args:
        manifest_path: Caminho para manifest.vls

    Returns:
        Dicionário com a estrutura do manifest
    """
    with open(manifest_path, "rb") as f:
        return tomllib.load(f)


def get_run(manifest: dict, run_id: int) -> dict:
    """
    Retorna o run pelo id.

    Args:
        manifest: Dicionário do manifest
        run_id: ID do run (1-based)

    Raises:
        ValueError: Se o run_id não for encontrado
    """
    for run in manifest["run"]:
        if run["id"] == run_id:
            return run
    available = [r["id"] for r in manifest["run"]]
    raise ValueError(
        f"Run {run_id} não encontrado no manifest. "
        f"Disponíveis: {available}"
    )


class ManifestDataset(DeterministicAugmentationMixin, Dataset):
    """
    Dataset orientado a manifest.vls para classificação de imagens.

    Ao invés de varrer pastas por split, lê a lista de stems do manifest
    e resolve o path pela tabela [[quality]].
    """

    def __init__(
        self,
        data_dir: str,
        manifest_path: str,
        quality: QualityValue,
        split: str,
        run_id: int = 1,
        classes: Optional[List[str]] = None,
        transform: Optional[callable] = None,
        augmentation_policy: Optional[DeterministicAugmentationV1] = None,
        augmentation_seed: int = 0,
    ):
        """
        Args:
            data_dir: Diretório base dos dados comprimidos (ex: ./compressed)
            manifest_path: Caminho para manifest.vls
            quality: Qualidade numérica (ex: 1, 5, 10) ou 'original'
            split: 'train', 'val' ou 'test'
            run_id: ID do run no manifest (1-based)
            classes: Lista de classes. Se None, detecta automaticamente a partir do manifest
            transform: Transformações a aplicar nas imagens
            augmentation_policy: Política determinística por amostra (controlled-v1).
                Se definida, tem precedência sobre `transform`.
            augmentation_seed: Seed base da augmentation determinística.
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.augmentation_policy = augmentation_policy
        self.augmentation_seed = augmentation_seed
        self.epoch = 0

        manifest = load_manifest(manifest_path)
        run = get_run(manifest, run_id)

        image_refs: List[str] = run[split]
        quality_entry = find_manifest_quality_entry(manifest, quality)
        quality_path = str(quality_entry.get("path", ""))
        if not quality_path:
            raise ValueError(f"Entrada de qualidade sem path no manifest: {quality_entry}")

        # Detecta classes a partir das referências se não fornecidas
        if classes is None:
            seen = []
            for ref in image_refs:
                cls = ref.split("/")[0]
                if cls not in seen:
                    seen.append(cls)
            self.classes = sorted(seen)
        else:
            self.classes = classes

        self.class_to_idx: Dict[str, int] = {
            cls: idx for idx, cls in enumerate(self.classes)
        }

        self.samples = self._build_samples(image_refs, quality_path)

        if not self.samples:
            raise ValueError(
                f"Nenhuma imagem encontrada para split='{split}', run={run_id}, "
                f"quality={quality}. Verifique manifest e data_dir."
            )

    def _build_samples(
        self, image_refs: List[str], quality_path: str
    ) -> List[Tuple[str, int]]:
        """
        Constrói lista de (caminho_absoluto, índice_classe) a partir das referências do manifest.

        O caminho é construído como: {data_dir}/{quality.path}/{class}/{stem}.{ext}
        """
        samples = []
        for ref in image_refs:
            parts = ref.split("/", 1)
            if len(parts) != 2:
                continue
            class_name, stem = parts
            if class_name not in self.class_to_idx:
                continue

            img_path = resolve_manifest_image_path(
                self.data_dir,
                quality_path,
                class_name,
                stem,
            )
            if img_path:
                samples.append((str(img_path), self.class_to_idx[class_name]))

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, class_idx = self.samples[idx]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Erro ao carregar imagem {img_path}: {e}")

        # Augmentation determinística (por stem/epoch) ou transform clássico.
        image = self.apply_transform(image, img_path)

        return image, class_idx

    def get_classes(self) -> List[str]:
        return self.classes
