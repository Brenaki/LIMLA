"""
DataLoaders e transformações de dados para treinamento.
"""

import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from pathlib import Path
from typing import Callable, Optional, Tuple, List

from .augmentation import DeterministicAugmentationV1
from .dataset import ImageClassificationDataset
from .manifest_dataset import ManifestDataset
from .quality_paths import QualityValue, find_original_dir, normalize_quality_value
# Helper puro de seeding (fonte única do worker_init_fn semeado por
# augmentation_seed). Importado da camada de infraestrutura para evitar
# duplicar a lógica de reprodutibilidade.
from ..infrastructure.seeding import make_worker_init_fn


def worker_init_fn(worker_id: int) -> None:
    """
    Inicializa seed para cada worker do DataLoader (modo legado).

    Deriva o seed de ``torch.initial_seed()`` — acoplado ao generator do
    DataLoader. Mantido para backward-compat (folder-mode sem augmentation_seed);
    no protocolo controlled-v1 prefira ``make_worker_init_fn(augmentation_seed)``,
    que independe da ordem de apresentação.

    Args:
        worker_id: ID do worker
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _train_augmentation_policy(
    augmentation_seed: Optional[int],
) -> Optional[DeterministicAugmentationV1]:
    """
    Retorna a política de augmentation determinística (`v1`) quando um
    ``augmentation_seed`` é fornecido (caminho controlled-v1); senão ``None``,
    caindo no transform clássico (backward-compat folder-mode).
    """
    return DeterministicAugmentationV1() if augmentation_seed is not None else None


def _resolve_worker_init(
    seed: Optional[int],
    augmentation_seed: Optional[int],
) -> Optional[Callable[[int], None]]:
    """
    Escolhe o ``worker_init_fn`` conforme os seeds fornecidos.

    - ``augmentation_seed`` definido → worker semeado por augmentation_seed
      (independente da ordem/generator); é o caminho controlled-v1.
    - Só ``seed`` definido → worker legado (derivado de ``torch.initial_seed()``).
    - Nenhum → sem semeadura de worker.
    """
    if augmentation_seed is not None:
        return make_worker_init_fn(augmentation_seed)
    if seed is not None:
        return worker_init_fn
    return None


def get_transforms(is_training: bool = True) -> transforms.Compose:
    """
    Retorna transformações de dados para treinamento ou validação.
    
    Args:
        is_training: Se True, aplica data augmentation. Se False, apenas normalização.
        
    Returns:
        Compose com transformações
    """
    if is_training:
        # Transformações para treinamento com data augmentation
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet mean
                std=[0.229, 0.224, 0.225]   # ImageNet std
            )
        ])
    else:
        # Transformações para validação/teste (sem augmentation)
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet mean
                std=[0.229, 0.224, 0.225]   # ImageNet std
            )
        ])


def create_dataloaders(
    data_dir: str,
    quality: QualityValue,
    batch_size: int = 32,
    num_workers: int = 4,
    classes: Optional[list] = None,
    seed: Optional[int] = None,
    augmentation_seed: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """
    Cria DataLoaders para treinamento e validação.

    Args:
        data_dir: Diretório base dos dados
        quality: Qualidade da imagem (1, 5, 10, etc) ou 'original'
        batch_size: Tamanho do batch
        num_workers: Número de workers para carregamento de dados
        classes: Lista de classes (opcional, detecta automaticamente se None)
        seed: Seed do generator — controla APENAS a ordem de apresentação
            (data_order_seed no protocolo controlled-v1).
        augmentation_seed: Seed da augmentation/workers. Se definido, os workers
            são semeados de forma independente da ordem (generator).

    Returns:
        Tupla (train_loader, val_loader, classes)
    """
    normalized_quality = normalize_quality_value(quality)

    # Política de augmentation determinística por amostra (controlled-v1).
    train_policy = _train_augmentation_policy(augmentation_seed)

    # Cria datasets
    train_dataset = ImageClassificationDataset(
        data_dir=data_dir,
        quality=normalized_quality,
        split='train',
        classes=classes,
        transform=get_transforms(is_training=True),
        augmentation_policy=train_policy,
        augmentation_seed=augmentation_seed or 0,
    )

    val_dataset = ImageClassificationDataset(
        data_dir=data_dir,
        quality=normalized_quality,
        split='val',
        classes=train_dataset.get_classes(),  # Usa as mesmas classes do treino
        transform=get_transforms(is_training=False)
    )
    
    # Obtém lista de classes
    classes = train_dataset.get_classes()
    
    # Configura generator (ordem de apresentação) para reprodutibilidade
    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    worker_fn = _resolve_worker_init(seed, augmentation_seed)

    # Cria DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        worker_init_fn=worker_fn,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        worker_init_fn=worker_fn,
        generator=generator
    )

    return train_loader, val_loader, classes


def create_test_loader(
    data_dir: str,
    test_quality: str,
    batch_size: int = 32,
    num_workers: int = 4,
    classes: Optional[list] = None,
    seed: Optional[int] = None,
    original_data_dir: Optional[str] = None,
    augmentation_seed: Optional[int] = None,
) -> Tuple[DataLoader, List[str]]:
    """
    Cria DataLoader para o conjunto de teste.
    Suporta test_quality diferente de train_quality, incluindo 'original'.
    
    Args:
        data_dir: Diretório base dos dados comprimidos
        test_quality: Qualidade da imagem para teste ('original' ou número 1-100)
        batch_size: Tamanho do batch
        num_workers: Número de workers para carregamento de dados
        classes: Lista de classes (opcional, detecta automaticamente se None)
        seed: Seed para reprodutibilidade (opcional)
        original_data_dir: Diretório com imagens originais (sem compressão) se test_quality='original'
        
    Returns:
        Tupla (test_loader, classes)
    """
    normalized_test_quality = normalize_quality_value(test_quality)

    # Se test_quality é 'original', usa original_data_dir ou estrutura especial
    if normalized_test_quality == 'original':
        if original_data_dir:
            # Usa diretório original fornecido
            # Assume estrutura: original_data_dir/test/{class}/
            custom_path = str(Path(original_data_dir) / 'test')
            test_dataset = ImageClassificationDataset(
                data_dir=str(Path(original_data_dir).parent),  # Base dir (compressed/)
                quality=100,  # Dummy, não usado
                split='test',
                classes=classes,
                transform=get_transforms(is_training=False),
                custom_split_path=custom_path
            )
        else:
            data_dir_path = Path(data_dir)
            original_dir = find_original_dir(data_dir_path, split='test')

            if original_dir:
                custom_path = str(original_dir / 'test')
                test_dataset = ImageClassificationDataset(
                    data_dir=str(data_dir_path),  # Base dir (compressed/)
                    quality=100,  # Dummy
                    split='test',
                    classes=classes,
                    transform=get_transforms(is_training=False),
                    custom_split_path=custom_path
                )
            else:
                # Fallback: tenta caminhos comuns
                possible_paths = [
                    Path(data_dir).parent / 'original' / 'test',
                    Path(data_dir) / 'original' / 'test'
                ]
                
                custom_path = None
                for path in possible_paths:
                    if path.exists():
                        custom_path = str(path)
                        break
                
                if custom_path:
                    test_dataset = ImageClassificationDataset(
                        data_dir=str(Path(custom_path).parent.parent),  # Base dir
                        quality=100,  # Dummy
                        split='test',
                        classes=classes,
                        transform=get_transforms(is_training=False),
                        custom_split_path=custom_path
                    )
                else:
                    # Fallback: usa qualidade máxima disponível como proxy
                    print(f"AVISO: Diretório original não encontrado. Tentando caminhos: {possible_paths}")
                    print("Usando qualidade 100 como proxy para original")
                    test_dataset = ImageClassificationDataset(
                        data_dir=data_dir,
                        quality=100,
                        split='test',
                        classes=classes,
                        transform=get_transforms(is_training=False)
                    )
    else:
        # Qualidade numérica
        quality_int = int(normalized_test_quality)
        test_dataset = ImageClassificationDataset(
            data_dir=data_dir,
            quality=quality_int,
            split='test',
            classes=classes,
            transform=get_transforms(is_training=False)
        )
    
    # Obtém lista de classes
    classes = test_dataset.get_classes()
    
    # Configura generator para reprodutibilidade se seed fornecido
    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    worker_fn = _resolve_worker_init(seed, augmentation_seed)

    # Cria DataLoader
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        worker_init_fn=worker_fn,
        generator=generator
    )

    return test_loader, classes


def create_manifest_dataloaders(
    data_dir: str,
    manifest_path: str,
    quality: QualityValue,
    run_id: int = 1,
    batch_size: int = 32,
    num_workers: int = 4,
    seed: Optional[int] = None,
    augmentation_seed: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """
    Cria DataLoaders para treinamento e validação a partir de manifest.vls.

    Args:
        data_dir: Diretório base dos dados comprimidos
        manifest_path: Caminho para manifest.vls
        quality: Qualidade da imagem (1, 5, 10, etc) ou 'original'
        run_id: ID do run no manifest (1-based)
        batch_size: Tamanho do batch
        num_workers: Número de workers
        seed: Seed do generator — controla APENAS a ordem de apresentação
            (data_order_seed no protocolo controlled-v1).
        augmentation_seed: Seed da augmentation/workers, independente da ordem.

    Returns:
        Tupla (train_loader, val_loader, classes)
    """
    normalized_quality = normalize_quality_value(quality)

    # Política de augmentation determinística por amostra (controlled-v1).
    train_policy = _train_augmentation_policy(augmentation_seed)

    train_dataset = ManifestDataset(
        data_dir=data_dir,
        manifest_path=manifest_path,
        quality=normalized_quality,
        split="train",
        run_id=run_id,
        transform=get_transforms(is_training=True),
        augmentation_policy=train_policy,
        augmentation_seed=augmentation_seed or 0,
    )

    val_dataset = ManifestDataset(
        data_dir=data_dir,
        manifest_path=manifest_path,
        quality=normalized_quality,
        split="val",
        run_id=run_id,
        classes=train_dataset.get_classes(),
        transform=get_transforms(is_training=False),
    )

    classes = train_dataset.get_classes()

    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    worker_fn = _resolve_worker_init(seed, augmentation_seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=worker_fn,
        generator=generator,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=worker_fn,
        generator=generator,
    )

    return train_loader, val_loader, classes


def create_manifest_test_loader(
    data_dir: str,
    manifest_path: str,
    test_quality: QualityValue,
    run_id: int = 1,
    batch_size: int = 32,
    num_workers: int = 4,
    classes: Optional[List[str]] = None,
    seed: Optional[int] = None,
    augmentation_seed: Optional[int] = None,
) -> Tuple[DataLoader, List[str]]:
    """
    Cria DataLoader para teste a partir de manifest.vls.

    Args:
        data_dir: Diretório base dos dados comprimidos
        manifest_path: Caminho para manifest.vls
        test_quality: Qualidade da imagem para teste
        run_id: ID do run no manifest (1-based)
        batch_size: Tamanho do batch
        num_workers: Número de workers
        classes: Lista de classes (detecta automaticamente se None)
        seed: Seed do generator (ordem de apresentação).
        augmentation_seed: Seed da augmentation/workers, independente da ordem.

    Returns:
        Tupla (test_loader, classes)
    """
    normalized_quality = normalize_quality_value(test_quality)

    test_dataset = ManifestDataset(
        data_dir=data_dir,
        manifest_path=manifest_path,
        quality=normalized_quality,
        split="test",
        run_id=run_id,
        classes=classes,
        transform=get_transforms(is_training=False),
    )

    classes = test_dataset.get_classes()

    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    worker_fn = _resolve_worker_init(seed, augmentation_seed)

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=worker_fn,
        generator=generator,
    )

    return test_loader, classes
