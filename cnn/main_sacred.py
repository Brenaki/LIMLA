"""
Entry point Sacred para treinamento de modelos CNN com rastreabilidade formal.

Espelha main.py mas recebe configuração via Sacred (@ex.config) ao invés de argparse,
e registra métricas/metadados em sacred_runs/ a cada run.

Os CSVs existentes continuam sendo gerados — backward-compat garantido.

Uso:
    # Run único com defaults
    python main_sacred.py

    # Sobrescrever parâmetros via Sacred 'with'
    python main_sacred.py with model=VGG16 train_quality=5 seed=123 data_dir=./data

    # Listar configuração
    python main_sacred.py print_config
"""

from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim

from src.data.augmentation import DeterministicAugmentationV1
from src.data.dataloader import (
    create_dataloaders,
    create_manifest_dataloaders,
    create_manifest_test_loader,
    create_test_loader,
)
from src.data.manifest_dataset import load_manifest
from src.data.quality_paths import (
    find_original_dir,
    manifest_quality_values,
    quality_tag,
)
from src.infrastructure.checkpoint import (
    CheckpointLoadError,
    load_checkpoint,
    quarantine_checkpoint,
    save_checkpoint,
    save_classes_mapping,
    save_results_to_csv,
    save_test_results_to_csv,
)
from src.infrastructure.model_builder import build_model
from src.infrastructure.sacred_experiment import (
    SacredLogger,
    compute_sklearn_metrics,
    ex,
)
from src.infrastructure.seeding import derive_seeds, seed_everything
from src.use_cases.early_stopping import EarlyStopping
from src.use_cases.train import evaluate_test, train_model


@ex.main
def run(_config, _run):
    """Função principal do experimento Sacred."""
    # ── Config ─────────────────────────────────────────────────────────────
    model_name: str = _config["model"]
    train_quality = _config["train_quality"]
    seed: int = _config["seed"]
    data_order_id: int = _config["data_order_id"]
    data_dir: str = _config["data_dir"]
    manifest: str = _config["manifest"]
    split_id: int = _config["split_id"]
    output_dir_str: str = _config["output_dir"]
    epochs: int = _config["epochs"]
    batch_size: int = _config["batch_size"]
    learning_rate: float = _config["learning_rate"]
    patience: int = _config["patience"]
    min_delta: float = _config["min_delta"]
    checkpoint_interval: int = _config["checkpoint_interval"]
    num_workers: int = _config["num_workers"]
    deterministic: bool = _config["deterministic"]

    if not data_dir:
        raise ValueError("Parâmetro 'data_dir' é obrigatório. Use: with data_dir=/caminho/dados")

    # ── Seeds independentes (protocolo controlled-v1) ────────────────────────
    # Quatro eixos independentes: variar data_order_id altera SOMENTE a ordem de
    # apresentação (data_order_seed), sem contaminar split, init do modelo ou
    # augmentation. model_init_seed é reaplicado logo antes de build_model.
    seeds = derive_seeds(base_seed=seed, data_order_id=data_order_id)
    seed_everything(seed, deterministic)  # RNG global base do processo
    print(
        f"Seeds → split={seeds.split_seed} model_init={seeds.model_init_seed} "
        f"augmentation={seeds.augmentation_seed} data_order={seeds.data_order_seed} "
        f"(data_order_id={data_order_id}, determinístico: {deterministic})"
    )

    # ── Dispositivo ─────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Usando dispositivo: {device}\n")

    # ── DataLoaders ─────────────────────────────────────────────────────────
    print("Carregando dados...")
    if manifest:
        print(f"Modo manifest: {manifest} (split_id={split_id})")
        train_loader, val_loader, classes = create_manifest_dataloaders(
            data_dir=data_dir,
            manifest_path=manifest,
            quality=train_quality,
            run_id=split_id,
            batch_size=batch_size,
            num_workers=num_workers,
            seed=seeds.data_order_seed,
            augmentation_seed=seeds.augmentation_seed,
        )
    else:
        train_loader, val_loader, classes = create_dataloaders(
            data_dir=data_dir,
            quality=train_quality,
            batch_size=batch_size,
            num_workers=num_workers,
            seed=seeds.data_order_seed,
            augmentation_seed=seeds.augmentation_seed,
        )

    num_classes = len(classes)
    n_train = len(train_loader.dataset)
    n_val = len(val_loader.dataset)
    print(f"Classes detectadas ({num_classes}): {', '.join(classes)}")
    print(f"Imagens de treinamento: {n_train}")
    print(f"Imagens de validação: {n_val}\n")

    # Metadados iniciais
    SacredLogger.log_metadata(
        {
            "device": device_str,
            "n_train": n_train,
            "n_val": n_val,
            "timestamp_start": datetime.now().isoformat(),
            "classes": classes,
        },
        _run,
    )

    # Proveniência controlled-v1: hash do manifest, 4 seeds, split/data_order,
    # política de augmentation versionada e rótulo de protocolo. A augmentation
    # está sempre ativa aqui (augmentation_seed é sempre passado aos loaders).
    SacredLogger.log_provenance(
        _run,
        manifest_path=manifest or None,
        split_id=split_id,
        data_order_id=data_order_id,
        seeds=seeds,
        augmentation_policy=DeterministicAugmentationV1().describe(),
    )

    # ── Modelo ──────────────────────────────────────────────────────────────
    # Reaplica model_init_seed imediatamente antes de construir o modelo, para
    # que a inicialização dos pesos independa de data_order_id e da criação dos
    # DataLoaders (que consomem RNG do processo).
    seed_everything(seeds.model_init_seed)
    print(f"Construindo modelo {model_name}...")
    model = build_model(model_name=model_name, num_classes=num_classes, pretrained=True)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total de parâmetros: {total_params:,}")
    print(f"Parâmetros treináveis: {trainable_params:,}\n")

    # ── Otimizador e loss ────────────────────────────────────────────────────
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    # ── Diretórios de saída ─────────────────────────────────────────────────
    output_dir = Path(output_dir_str)
    model_dir_name = f"{model_name}_{quality_tag(train_quality)}"
    if seed is not None:
        model_dir_name = f"{model_dir_name}_seed{seed}"
    model_output_dir = output_dir / model_dir_name
    best_model_path = model_output_dir / "best.pt"
    last_checkpoint_path = model_output_dir / "last.pt"

    # ── Resume ──────────────────────────────────────────────────────────────
    start_epoch = 0
    history = None
    resume_from: Optional[Path] = None

    if last_checkpoint_path.exists():
        resume_from = last_checkpoint_path
        print(f"Checkpoint encontrado: {resume_from}. Continuando treinamento...")

    if resume_from:
        resume_candidates = [resume_from]
        if best_model_path.exists() and best_model_path != resume_from:
            resume_candidates.append(best_model_path)

        checkpoint = None
        loaded_checkpoint_path = None

        for candidate in resume_candidates:
            print(f"Carregando checkpoint de: {candidate}")
            try:
                checkpoint = load_checkpoint(str(candidate), model, optimizer)
                loaded_checkpoint_path = candidate
                break
            except CheckpointLoadError as exc:
                quarantined_path = quarantine_checkpoint(candidate)
                print(f"AVISO: Checkpoint inválido: {exc}")
                print(f"Arquivo movido para: {quarantined_path}")

        if checkpoint:
            start_epoch = checkpoint.get("epoch", 0) + 1
            history = checkpoint.get("history", None)
            model = model.to(device)
            print(
                f"Checkpoint carregado: época {checkpoint.get('epoch', 0) + 1}, "
                f"loss={checkpoint.get('loss', 0):.4f}, "
                f"accuracy={checkpoint.get('accuracy', 0):.2f}%"
            )
        else:
            print("Nenhum checkpoint válido. Reiniciando do zero.")

    # ── Early stopping ──────────────────────────────────────────────────────
    early_stopping = EarlyStopping(
        patience=patience,
        min_delta=min_delta,
        mode="min",
        verbose=True,
        save_path=str(best_model_path),
    )

    # ── Callbacks ───────────────────────────────────────────────────────────
    def sacred_log_callback(epoch, train_metrics, val_metrics):
        """Registra métricas por época no Sacred."""
        SacredLogger.log_epoch(epoch, train_metrics, val_metrics, _run)

    def save_periodic_checkpoint(epoch, model, optimizer, history):
        """Salva checkpoint a cada N épocas."""
        if (epoch + 1) % checkpoint_interval == 0:
            val_loss = history["val_loss"][-1] if history["val_loss"] else 0.0
            val_acc = history["val_accuracy"][-1] if history["val_accuracy"] else 0.0
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                loss=val_loss,
                accuracy=val_acc,
                output_dir=str(output_dir),
                model_name=model_dir_name,
                is_best=False,
                history=history,
            )
            print(f"  Checkpoint salvo (época {epoch + 1})")

    # ── Treinamento ─────────────────────────────────────────────────────────
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=epochs,
        early_stopping=early_stopping,
        start_epoch=start_epoch,
        history=history,
        checkpoint_callback=save_periodic_checkpoint,
        sacred_log_callback=sacred_log_callback,
    )

    # ── Salva melhor modelo e último checkpoint ──────────────────────────────
    print("Salvando modelos...")
    best_epoch_idx = 0
    if len(history["val_loss"]) > 0:
        best_epoch_idx = min(
            range(len(history["val_loss"])),
            key=lambda i: history["val_loss"][i],
        )

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=best_epoch_idx,
            loss=history["val_loss"][best_epoch_idx],
            accuracy=history["val_accuracy"][best_epoch_idx],
            output_dir=str(output_dir),
            model_name=model_dir_name,
            is_best=True,
            history=history,
        )

        last_epoch = len(history["train_loss"]) - 1
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=last_epoch,
            loss=history["val_loss"][last_epoch],
            accuracy=history["val_accuracy"][last_epoch],
            output_dir=str(output_dir),
            model_name=model_dir_name,
            is_best=False,
            history=history,
        )
    else:
        print("AVISO: Nenhum histórico disponível para salvar.")

    save_classes_mapping(classes=classes, output_dir=str(output_dir), model_name=model_dir_name)
    print(f"Modelos salvos em: {model_output_dir}")

    # Registra checkpoint no Sacred
    SacredLogger.log_metadata({"checkpoint_path": str(best_model_path)}, _run)
    if best_model_path.exists():
        ex.add_artifact(str(best_model_path), name="best_model.pt")

    # ── CSV backward-compat (train/val) ─────────────────────────────────────
    save_results_to_csv(
        model_name=model_name,
        train_quality=train_quality,
        test_quality=str(train_quality),
        seed=seed,
        history=history,
        output_dir=str(output_dir),
        split="train",
        n_train=n_train,
        n_val=n_val,
        n_test=None,
        device=device_str,
        split_id=split_id,
        data_order_id=data_order_id,
    )

    # ── Avaliação no test split ──────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("AVALIAÇÃO NO TEST SPLIT")
    print("=" * 60)

    # Carrega melhor modelo
    if best_model_path.exists():
        print(f"\nCarregando melhor modelo de: {best_model_path}")
        try:
            checkpoint = load_checkpoint(str(best_model_path), model, optimizer=None)
            best_epoch = checkpoint.get("epoch", best_epoch_idx) + 1
            model = model.to(device)
        except CheckpointLoadError as exc:
            quarantined_path = quarantine_checkpoint(best_model_path)
            print(f"AVISO: Melhor modelo inválido: {exc}")
            print(f"Arquivo movido para: {quarantined_path}")
            best_epoch = best_epoch_idx + 1
    else:
        print("AVISO: Melhor modelo não encontrado, usando modelo atual")
        best_epoch = best_epoch_idx + 1

    # Detecta qualidades disponíveis
    data_dir_path = Path(data_dir)
    test_qualities = []
    original_dir = None

    if manifest:
        # Manifest-mode: qualidades declaradas no manifest, sem varredura de pastas
        manifest_data = load_manifest(manifest)
        test_qualities = [
            str(q) for q in manifest_quality_values(manifest_data, include_unknown=False)
        ]
        print(f"Qualidades do manifest disponíveis para teste: {test_qualities}")
    else:
        # Folder-mode: detecta qualidades por estrutura de pastas
        available_qualities = []
        for item in data_dir_path.iterdir():
            if item.is_dir() and item.name.startswith("q") and item.name[1:].isdigit():
                quality_num = int(item.name[1:])
                if (item / "test").exists():
                    available_qualities.append(quality_num)
        available_qualities.sort()
        test_qualities = [str(q) for q in available_qualities]

        original_dir = find_original_dir(data_dir_path, split="test")
        if original_dir:
            test_qualities.append("original")
            print(f"Pasta original detectada: {original_dir.name}")

        print(f"Qualidades disponíveis para teste: {test_qualities}")

    criterion = nn.CrossEntropyLoss()
    final_accuracy: Optional[float] = None
    final_f1: Optional[float] = None

    for test_q in test_qualities:
        print(f"\nAvaliando com test_quality = {test_q}...")
        try:
            if manifest:
                test_loader, _ = create_manifest_test_loader(
                    data_dir=data_dir,
                    manifest_path=manifest,
                    test_quality=test_q,
                    run_id=split_id,
                    batch_size=batch_size,
                    num_workers=num_workers,
                    classes=classes,
                    seed=seeds.data_order_seed,
                    augmentation_seed=seeds.augmentation_seed,
                )
            else:
                original_data_dir = None
                if test_q == "original" and original_dir:
                    original_data_dir = str(original_dir)

                test_loader, _ = create_test_loader(
                    data_dir=data_dir,
                    test_quality=test_q,
                    batch_size=batch_size,
                    num_workers=num_workers,
                    classes=classes,
                    seed=seeds.data_order_seed,
                    augmentation_seed=seeds.augmentation_seed,
                    original_data_dir=original_data_dir,
                )

            n_test = len(test_loader.dataset)
            print(f"Imagens de teste: {n_test}")

            test_metrics = evaluate_test(
                model=model,
                dataloader=test_loader,
                criterion=criterion,
                device=device,
            )

            print(
                f"  Test ({test_q}) - Loss: {test_metrics['loss']:.4f}, "
                f"Accuracy: {test_metrics['accuracy']:.2f}%"
            )

            # Métricas sklearn (precision, recall, f1)
            sklearn_metrics = compute_sklearn_metrics(
                test_metrics["all_labels"],
                test_metrics["all_preds"],
            )
            print(
                f"  Precision: {sklearn_metrics['precision']:.4f} | "
                f"Recall: {sklearn_metrics['recall']:.4f} | "
                f"F1: {sklearn_metrics['f1']:.4f}"
            )

            # Registra no Sacred
            SacredLogger.log_test_metrics(
                test_q=test_q,
                accuracy=test_metrics["accuracy"],
                loss=test_metrics["loss"],
                sklearn_metrics=sklearn_metrics,
                _run=_run,
            )
            SacredLogger.log_metadata(
                {f"n_test_q{test_q}": n_test},
                _run,
            )

            # Guarda métricas finais para o retorno do experimento
            if final_accuracy is None:
                final_accuracy = test_metrics["accuracy"]
                final_f1 = sklearn_metrics["f1"]

            # CSV backward-compat
            csv_test_metrics = {
                k: v for k, v in test_metrics.items()
                if k not in ("all_labels", "all_preds")
            }
            save_test_results_to_csv(
                model_name=model_name,
                train_quality=train_quality,
                test_quality=test_q,
                seed=seed,
                test_metrics=csv_test_metrics,
                output_dir=str(output_dir),
                best_epoch=best_epoch,
                n_train=n_train,
                n_val=n_val,
                n_test=n_test,
                device=device_str,
                split_id=split_id,
                data_order_id=data_order_id,
            )

        except Exception as e:
            print(f"ERRO ao avaliar com test_quality={test_q}: {e}")
            print("Continuando com próxima qualidade...")
            continue

    SacredLogger.log_metadata({"timestamp_end": datetime.now().isoformat()}, _run)

    print("\n" + "=" * 60)
    print("Treinamento e avaliação concluídos!")

    return {
        "accuracy": final_accuracy,
        "f1": final_f1,
    }


if __name__ == "__main__":
    ex.run_commandline()
