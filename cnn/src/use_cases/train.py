"""
Lógica de treinamento e validação de modelos.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List, Optional
from tqdm import tqdm


def _set_loader_epoch(loader: DataLoader, epoch: int) -> None:
    """
    Informa a época atual ao dataset do loader, se ele suportar.

    Necessário para a augmentation determinística (controlled-v1): o seed por
    amostra depende da época, então cada época precisa atualizar esse valor.
    Datasets sem `set_epoch` (ou loaders sem dataset) são ignorados.
    """
    dataset = getattr(loader, "dataset", None)
    set_epoch = getattr(dataset, "set_epoch", None)
    if callable(set_epoch):
        set_epoch(epoch)


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device
) -> Dict[str, float]:
    """
    Executa uma época de treinamento.
    
    Args:
        model: Modelo a ser treinado
        dataloader: DataLoader com dados de treinamento
        criterion: Função de perda
        optimizer: Otimizador
        device: Dispositivo (CPU ou GPU)
        
    Returns:
        Dicionário com métricas da época (loss, accuracy)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Barra de progresso
    pbar = tqdm(dataloader, desc="Treinamento", leave=False)
    
    for images, labels in pbar:
        # Move dados para dispositivo
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Calcula métricas
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # Atualiza barra de progresso
        current_loss = running_loss / len(dataloader)
        current_acc = 100 * correct / total
        pbar.set_postfix({
            'loss': f'{current_loss:.4f}',
            'acc': f'{current_acc:.2f}%'
        })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_accuracy = 100 * correct / total
    
    return {
        'loss': epoch_loss,
        'accuracy': epoch_accuracy
    }


def validate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Dict[str, float]:
    """
    Executa validação em uma época.
    
    Args:
        model: Modelo a ser validado
        dataloader: DataLoader com dados de validação
        criterion: Função de perda
        device: Dispositivo (CPU ou GPU)
        
    Returns:
        Dicionário com métricas da validação (loss, accuracy)
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Barra de progresso
    pbar = tqdm(dataloader, desc="Validação", leave=False)
    
    with torch.no_grad():
        for images, labels in pbar:
            # Move dados para dispositivo
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Calcula métricas
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Atualiza barra de progresso
            current_loss = running_loss / len(dataloader)
            current_acc = 100 * correct / total
            pbar.set_postfix({
                'loss': f'{current_loss:.4f}',
                'acc': f'{current_acc:.2f}%'
            })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_accuracy = 100 * correct / total
    
    return {
        'loss': epoch_loss,
        'accuracy': epoch_accuracy
    }


def evaluate_test(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Dict:
    """
    Executa avaliação no conjunto de teste.

    Args:
        model: Modelo a ser avaliado
        dataloader: DataLoader com dados de teste
        criterion: Função de perda
        device: Dispositivo (CPU ou GPU)

    Returns:
        Dicionário com métricas do teste (loss, accuracy) e listas de predições
        para cálculo externo de precision/recall/f1 (all_labels, all_preds).
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_labels_list: List[int] = []
    all_preds_list: List[int] = []

    # Barra de progresso
    pbar = tqdm(dataloader, desc="Teste", leave=False)

    with torch.no_grad():
        for images, labels in pbar:
            # Move dados para dispositivo
            images = images.to(device)
            labels = labels.to(device)

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Calcula métricas
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            # Coleta predições para métricas externas (sklearn)
            all_labels_list.extend(labels.cpu().tolist())
            all_preds_list.extend(predicted.cpu().tolist())

            # Atualiza barra de progresso
            current_loss = running_loss / len(dataloader)
            current_acc = 100 * correct / total
            pbar.set_postfix({
                'loss': f'{current_loss:.4f}',
                'acc': f'{current_acc:.2f}%'
            })

    epoch_loss = running_loss / len(dataloader)
    epoch_accuracy = 100 * correct / total

    return {
        'loss': epoch_loss,
        'accuracy': epoch_accuracy,
        'all_labels': all_labels_list,
        'all_preds': all_preds_list,
    }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int,
    early_stopping = None,
    start_epoch: int = 0,
    history: Optional[Dict[str, List[float]]] = None,
    checkpoint_callback = None,
    sacred_log_callback = None,
) -> Dict[str, List[float]]:
    """
    Loop principal de treinamento.

    Args:
        model: Modelo a ser treinado
        train_loader: DataLoader de treinamento
        val_loader: DataLoader de validação
        criterion: Função de perda
        optimizer: Otimizador
        device: Dispositivo (CPU ou GPU)
        epochs: Número máximo de épocas
        early_stopping: Instância de EarlyStopping (opcional)
        start_epoch: Época inicial (para resume, padrão: 0)
        history: Histórico anterior (para resume, padrão: None)
        checkpoint_callback: Função callback para salvar checkpoint (epoch, model, optimizer, history) -> None
        sacred_log_callback: Callback opcional para rastreabilidade Sacred (epoch, train_metrics, val_metrics) -> None

    Returns:
        Dicionário com histórico de treinamento
    """
    # Inicializa histórico
    if history is None:
        history = {
            'train_loss': [],
            'train_accuracy': [],
            'val_loss': [],
            'val_accuracy': []
        }
    
    if start_epoch > 0:
        print(f"\nContinuando treinamento da época {start_epoch + 1}/{epochs}...")
    else:
        print(f"\nIniciando treinamento por {epochs} épocas...")
    print(f"Dispositivo: {device}\n")
    
    for epoch in range(start_epoch, epochs):
        print(f"Época {epoch + 1}/{epochs}")

        # Informa a época ao dataset de treino (augmentation determinística).
        _set_loader_epoch(train_loader, epoch)

        # Treinamento
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device)
        history['train_loss'].append(train_metrics['loss'])
        history['train_accuracy'].append(train_metrics['accuracy'])
        
        # Validação
        val_metrics = validate_epoch(model, val_loader, criterion, device)
        history['val_loss'].append(val_metrics['loss'])
        history['val_accuracy'].append(val_metrics['accuracy'])
        
        # Exibe resumo da época
        print(
            f"  Train - Loss: {train_metrics['loss']:.4f}, "
            f"Accuracy: {train_metrics['accuracy']:.2f}%"
        )
        print(
            f"  Val   - Loss: {val_metrics['loss']:.4f}, "
            f"Accuracy: {val_metrics['accuracy']:.2f}%"
        )
        
        # Verifica early stopping
        if early_stopping:
            should_stop = early_stopping(
                epoch=epoch,
                value=val_metrics['loss'],  # Monitora val_loss
                model=model
            )
            if should_stop:
                print("\nTreinamento interrompido por early stopping.")
                early_stopping.restore_best_model(model)
                break
        
        # Notifica rastreabilidade Sacred se callback fornecido
        if sacred_log_callback:
            sacred_log_callback(epoch, train_metrics, val_metrics)

        # Salva checkpoint periódico se callback fornecido
        if checkpoint_callback:
            checkpoint_callback(epoch, model, optimizer, history)

        print()
    
    return history
