#!/usr/bin/env python
"""
Runner dos cenários adversariais A/B/C (Issue #12, Marco M5).

Executa PGD (ou FGSM) sobre um modelo treinado nos três cenários que cruzam
ataque e compressão JPEG e grava as métricas de robustez em CSV long-format.

Oficialidade: passe `--protocol controlled-v1` (padrão) apenas para modelos
treinados sob o protocolo controlado; qualquer outro valor marca os resultados
como `technical-validation`. Para o resultado OFICIAL, escale os modelos
`VGG16`/`VGG19` variando `--data_order_id ∈ {0,1,2,3,4}` (uma invocação por
ordem; o CSV acumula por linha).

Exemplo:
    python scripts/run_adversarial_scenarios.py \
        --model VGG16 --checkpoint out/VGG16_q1_seed42/best.pt \
        --data_dir ../compressed/q1/test --attack pgd \
        --epsilons 4,8 --jpeg_qualities 10,1 --scenarios A,B,C \
        --train_quality 1 --attack_quality 1 --data_order_id 0 \
        --protocol controlled-v1 --output adversarial_scenarios.csv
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
from src.use_cases.adversarial_scenarios import (
    evaluate_scenario_a,
    evaluate_scenario_b,
    evaluate_scenario_c,
)


def build_raw_test_loader(data_dir: str, *, batch_size: int, num_workers: int) -> DataLoader:
    """Loader de teste em [0, 1] (Resize 224 → ToTensor, SEM Normalize).

    Modo folder-mode (legado): varre a pasta inteira com ImageFolder.
    """
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    dataset = datasets.ImageFolder(root=data_dir, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)


def build_manifest_raw_test_loader(
    data_dir: str,
    manifest_path: str,
    quality: str,
    *,
    split_id: int,
    batch_size: int,
    num_workers: int,
) -> DataLoader:
    """Loader do split de TESTE do manifest em [0, 1] (Resize 224 → ToTensor, SEM Normalize).

    Garante paridade metodológica com o treino: ataca apenas o split de teste do run
    (split_id) para a qualidade dada, e não a pasta inteira (train+val+test) da
    qualidade. Reutiliza a resolução de split de `ManifestDataset`.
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
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)


def parse_int_list(raw: str) -> List[int]:
    return [int(tok) for tok in raw.split(",") if tok.strip()]


def parse_epsilons(raw: str) -> List[float]:
    """'4,8' (numeradores k/255) → floats em [0,1].

    Numeradores >= 1 viram k/255; frações < 1 já vêm normalizadas (assim "1" é
    1/255, não 1.0 = escala cheia).
    """
    out: List[float] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        num = float(tok)
        out.append(num / 255.0 if num >= 1.0 else num)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Cenários adversariais A/B/C.")
    parser.add_argument("--model", required=True, help="MobileNetV2 | VGG16 | VGG19")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir", required=True,
                        help="Base dos dados (../compressed no modo manifest; pasta de teste no folder-mode)")
    parser.add_argument("--manifest", default="",
                        help="manifest.vls: usa o split de TESTE (paridade com o treino). Vazio = folder-mode")
    parser.add_argument("--split_id", type=int, default=1, help="ID do run/split no manifest")
    parser.add_argument("--quality", default="",
                        help="Qualidade do split de teste limpo (ex: 1, 5, 10, original). Obrigatório no modo manifest")
    parser.add_argument("--attack", default="pgd", choices=["fgsm", "pgd"])
    parser.add_argument("--epsilons", default="4,8", help="Numeradores k/255")
    parser.add_argument("--jpeg_qualities", default="10,5,1", help="Fatores JPEG p/ A/B (q5 incluído)")
    parser.add_argument("--scenarios", default="A,B,C", help="Subconjunto de A,B,C")
    parser.add_argument("--train_quality", default="", help="Qx (qualidade de treino)")
    parser.add_argument("--attack_quality", default="", help="Qy (qualidade do ataque, cenário C)")
    parser.add_argument("--protocol", default="controlled-v1", help="controlled-v1 ⇒ oficial")
    parser.add_argument("--data_order_id", type=int, default=0)
    parser.add_argument("--pgd_eps_step", type=float, default=2 / 255)
    parser.add_argument("--pgd_max_iter", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    parser.add_argument("--output", default="", help="CSV de saída (anexa se existir)")
    args = parser.parse_args()

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else torch.device(args.device)
    )

    if args.manifest:
        if not args.quality:
            parser.error("--quality é obrigatório no modo manifest (qualidade do split de teste).")
        loader = build_manifest_raw_test_loader(
            args.data_dir, args.manifest, args.quality,
            split_id=args.split_id, batch_size=args.batch_size, num_workers=args.num_workers,
        )
    else:
        loader = build_raw_test_loader(
            args.data_dir, batch_size=args.batch_size, num_workers=args.num_workers
        )
    classes = loader.dataset.classes
    nb_classes = len(classes)
    print(f"Classes ({nb_classes}): {classes}")
    print(f"Imagens: {len(loader.dataset)}  |  protocolo: {args.protocol}")

    model = build_model(args.model, num_classes=nb_classes, pretrained=False)
    load_checkpoint(args.checkpoint, model)
    model = model.to(device)
    model.eval()

    scenarios = [s.strip().upper() for s in args.scenarios.split(",") if s.strip()]
    epsilons = parse_epsilons(args.epsilons)
    jpeg_qualities = parse_int_list(args.jpeg_qualities)
    attack_quality = args.attack_quality or args.train_quality

    pgd_kwargs = (
        {"eps_step": args.pgd_eps_step, "max_iter": args.pgd_max_iter}
        if args.attack == "pgd" else {}
    )
    common = dict(
        attack_type=args.attack, device=device, nb_classes=nb_classes,
        train_quality=args.train_quality or None, protocol=args.protocol,
    )

    rows = []
    for eps in epsilons:
        for scenario in scenarios:
            if scenario in ("A", "B"):
                fn = evaluate_scenario_a if scenario == "A" else evaluate_scenario_b
                for q in jpeg_qualities:
                    result = fn(model, loader, epsilon=eps, jpeg_quality=q, **common, **pgd_kwargs)
                    rows.append(_row(args, result, eps))
                    _print_row(result, eps)
            elif scenario == "C":
                result = evaluate_scenario_c(
                    model, loader, epsilon=eps, attack_quality=attack_quality,
                    **{k: v for k, v in common.items() if k != "train_quality"},
                    train_quality=args.train_quality or "", **pgd_kwargs,
                )
                rows.append(_row(args, result, eps))
                _print_row(result, eps)

    if args.output and rows:
        out_path = Path(args.output)
        write_header = not out_path.exists()
        with open(out_path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            if write_header:
                writer.writeheader()
            writer.writerows(rows)
        print(f"\n{len(rows)} linha(s) anexada(s) em: {out_path}")


def _row(args, result, eps) -> dict:
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "kind": result.kind,
        "protocol": args.protocol,
        "model": args.model,
        "checkpoint": args.checkpoint,
        "split_id": args.split_id,
        "data_order_id": args.data_order_id,
        "test_quality": args.quality or "",
        "scenario": result.scenario,
        "attack": result.attack_type,
        "epsilon": round(eps, 6),
        "epsilon_k255": round(eps * 255.0),
        "jpeg_quality": result.jpeg_quality if result.jpeg_quality is not None else "",
        "train_quality": result.train_quality or "",
        "attack_quality": result.attack_quality or "",
        "clean_accuracy": round(result.extra.get("clean_accuracy", 0.0), 4),
        "robust_accuracy": round(result.robust_accuracy, 4),
        "delta_accuracy": round(result.delta_accuracy, 4),
        "tasr": round(result.tasr, 6),
        "n_test": result.extra.get("n", 0),
    }


def _print_row(result, eps) -> None:
    print(
        f"[{result.kind:>20}] cenário {result.scenario} "
        f"eps={round(eps * 255)}/255 q={result.jpeg_quality} "
        f"robust={result.robust_accuracy:.2f}% delta={result.delta_accuracy:.2f}% "
        f"tasr={result.tasr:.3f}"
    )


if __name__ == "__main__":
    main()
