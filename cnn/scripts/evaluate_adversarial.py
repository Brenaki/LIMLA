#!/usr/bin/env python
"""
Avaliação adversarial standalone com FGSM (Issue #11, Marco M4).

Protótipo de robustez sobre modelos JÁ treinados (ex.: checkpoints em `out/`),
rodando em paralelo ao treino controlado. Os resultados aqui são **validação
técnica**, NÃO oficiais — o resultado oficial vem do protocolo controlled-v1
completo (PGD + cenários, Issue #12).

O wrapper ART recebe a entrada em [0, 1] (loader RAW, sem `Normalize`) e delega
a normalização ImageNet, tornando `eps` interpretável em espaço de pixel.

Exemplo:
    python scripts/evaluate_adversarial.py \
        --model MobileNetV2 --checkpoint out/MobileNetV2_q1/best.pt \
        --data_dir ../compressed/q1/test --epsilons 1,2,4,8 --output adv.csv
"""

import argparse
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List

# scripts/ vive fora do pacote src — insere a raiz do cnn/ no path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from src.infrastructure.model_builder import build_model
from src.infrastructure.checkpoint import load_checkpoint
from src.data.manifest_dataset import ManifestDataset
from src.data.quality_paths import normalize_quality_value
from src.use_cases.adversarial import (
    DEFAULT_FGSM_EPSILONS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    evaluate_adversarial,
)

# Marca de que estes números não são resultado oficial controlled-v1.
RESULT_KIND = "technical-validation"


def build_raw_test_loader(
    data_dir: str,
    *,
    batch_size: int,
    num_workers: int,
) -> DataLoader:
    """
    Loader de teste em espaço de pixel [0, 1] — mesmo pré-processamento
    geométrico de `get_transforms(is_training=False)` (Resize 224 → ToTensor),
    porém SEM `Normalize`: a normalização é delegada ao wrapper ART.
    """
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    dataset = datasets.ImageFolder(root=data_dir, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return loader


def build_manifest_raw_test_loader(
    data_dir: str,
    manifest_path: str,
    quality: str,
    *,
    split_id: int,
    batch_size: int,
    num_workers: int,
) -> DataLoader:
    """
    Loader do split de TESTE do manifest em [0, 1] (Resize 224 → ToTensor, SEM
    Normalize). Garante paridade metodológica com o treino: ataca apenas o split
    de teste do run (split_id) para a qualidade dada, não a pasta inteira
    (train+val+test) da qualidade. Reutiliza a resolução de split de
    `ManifestDataset`; a normalização ImageNet é delegada ao wrapper ART.
    """
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    dataset = ManifestDataset(
        data_dir=data_dir,
        manifest_path=manifest_path,
        quality=normalize_quality_value(quality),
        split="test",
        run_id=split_id,
        transform=transform,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )


def parse_epsilons(raw: str) -> List[float]:
    """Converte '1,2,4,8' (numeradores em /255) numa lista de floats em [0,1]."""
    values: List[float] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        num = float(token)
        # Numeradores >= 1 são interpretados como k/255 (espaço de pixel); frações
        # < 1 já vêm normalizadas. Assim "1" vira 1/255 (e não 1.0 = escala cheia).
        values.append(num / 255.0 if num >= 1.0 else num)
    return values


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FGSM standalone (validação técnica) sobre modelo treinado.",
    )
    parser.add_argument("--model", required=True, help="MobileNetV2 | VGG16 | VGG19")
    parser.add_argument("--checkpoint", required=True, help="Caminho do .pt treinado")
    parser.add_argument(
        "--data_dir", required=True,
        help="Base dos dados (../compressed no modo manifest; pasta de teste no folder-mode)",
    )
    parser.add_argument(
        "--manifest", default="",
        help="manifest.vls: usa o split de TESTE (paridade com o treino). Vazio = folder-mode",
    )
    parser.add_argument("--split_id", type=int, default=1, help="ID do run/split no manifest")
    parser.add_argument(
        "--quality", default="",
        help="Qualidade do split de teste (ex: 1, 5, 10, original). Obrigatório no modo manifest",
    )
    parser.add_argument(
        "--epsilons",
        default="1,2,4,8",
        help="Numeradores k/255 separados por vírgula (padrão: 1,2,4,8)",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--device",
        default="auto",
        help="auto | cpu | cuda",
    )
    parser.add_argument(
        "--output",
        default="",
        help="CSV de saída (opcional); anexa se já existir",
    )
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if args.manifest:
        if not args.quality:
            parser.error("--quality é obrigatório no modo manifest (qualidade do split de teste).")
        loader = build_manifest_raw_test_loader(
            args.data_dir, args.manifest, args.quality,
            split_id=args.split_id,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    else:
        loader = build_raw_test_loader(
            args.data_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    classes = loader.dataset.classes
    nb_classes = len(classes)
    print(f"Classes ({nb_classes}): {classes}")
    print(f"Imagens de teste: {len(loader.dataset)}")

    model = build_model(args.model, num_classes=nb_classes, pretrained=False)
    load_checkpoint(args.checkpoint, model)
    model = model.to(device)
    model.eval()

    # Baseline limpo (sem ART) — âncora para paridade e ΔAcc.
    clean = evaluate_adversarial(
        model, loader,
        attack_type="none", epsilon=0.0, device=device, nb_classes=nb_classes,
    )
    clean_accuracy = clean.extra["clean_accuracy"]
    print(f"\nAcurácia limpa (baseline): {clean_accuracy:.2f}%")

    epsilons = parse_epsilons(args.epsilons)
    print(f"Epsilons FGSM (pixel): {[round(e, 4) for e in epsilons]}\n")

    rows = []
    print(f"{'eps(k/255)':>12} {'robust_acc':>11} {'delta_acc':>10} {'tasr':>7}")
    for eps in epsilons:
        result = evaluate_adversarial(
            model, loader,
            attack_type="fgsm", epsilon=eps, device=device, nb_classes=nb_classes,
        )
        k = round(eps * 255.0)
        print(
            f"{k:>12} {result.robust_accuracy:>10.2f}% "
            f"{result.delta_accuracy:>9.2f}% {result.tasr:>7.3f}"
        )
        rows.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "result_kind": RESULT_KIND,
            "model": args.model,
            "checkpoint": args.checkpoint,
            "data_dir": args.data_dir,
            "split_id": args.split_id,
            "test_quality": args.quality or "",
            "n_test": len(loader.dataset),
            "attack": "fgsm",
            "epsilon": eps,
            "epsilon_k255": k,
            "clean_accuracy": round(clean_accuracy, 4),
            "robust_accuracy": round(result.robust_accuracy, 4),
            "delta_accuracy": round(result.delta_accuracy, 4),
            "tasr": round(result.tasr, 6),
        })

    if args.output:
        out_path = Path(args.output)
        write_header = not out_path.exists()
        with open(out_path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            if write_header:
                writer.writeheader()
            writer.writerows(rows)
        print(f"\nResultados ({RESULT_KIND}) anexados em: {out_path}")


if __name__ == "__main__":
    main()
