"""
Training loop for EfficientNet-B0 classifier.

Supports:
- Mode A: Real data only
- Mode B: Real + synthetic data
- Mixed precision, gradient accumulation
- Early stopping, cosine annealing
- Checkpoint saving
"""

import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
from torch.amp import GradScaler, autocast
from tqdm import tqdm

from backend.models.classifier import HistopathologyClassifier
from backend.evaluation.metrics import compute_classification_metrics
from backend.utils.logging_utils import ExperimentLogger


def train_classifier(
    model: HistopathologyClassifier,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 30,
    learning_rate: float = 0.0001,
    weight_decay: float = 0.01,
    gradient_accumulation_steps: int = 1,
    mixed_precision: bool = True,
    early_stopping_patience: int = 5,
    checkpoint_dir: str = "checkpoints/classifier",
    device: torch.device = torch.device("cpu"),
    logger: Optional[ExperimentLogger] = None,
    progress_callback: Optional[callable] = None,
    batch_callback: Optional[callable] = None,
) -> dict:
    """Train the classifier with early stopping.

    ``batch_callback(epoch, step, steps_per_epoch, loss)`` is invoked after every
    batch; it may raise to abort training (used for dashboard cancellation).
    """
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    model = model.to(device).train()
    
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    
    scaler = GradScaler("cuda", enabled=mixed_precision and device.type == "cuda")
    
    history = {
        "train_losses": [], "val_losses": [],
        "val_accuracies": [], "best_val_acc": 0.0,
    }
    patience_counter = 0
    
    for epoch in range(epochs):
        # --- Train ---
        model.train()
        train_loss = 0.0
        num_batches = 0
        optimizer.zero_grad()
        
        pbar = tqdm(train_loader, desc=f"Classifier Epoch {epoch+1}/{epochs}")
        for step, (images, labels) in enumerate(pbar):
            images = images.to(device)
            labels = labels.to(device)
            
            with autocast(device_type=device.type, enabled=mixed_precision):
                logits = model(images)
                loss = criterion(logits, labels) / gradient_accumulation_steps
            
            scaler.scale(loss).backward()
            
            if (step + 1) % gradient_accumulation_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            
            train_loss += loss.item() * gradient_accumulation_steps
            num_batches += 1
            pbar.set_postfix({"loss": f"{train_loss/num_batches:.4f}"})
            if batch_callback:
                batch_callback(epoch, step + 1, len(train_loader), train_loss / num_batches)

        if num_batches and num_batches % gradient_accumulation_steps:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        
        scheduler.step()
        avg_train_loss = train_loss / max(num_batches, 1)
        history["train_losses"].append(avg_train_loss)
        
        # --- Validate ---
        val_metrics = evaluate_classifier(model, val_loader, criterion, device, mixed_precision)
        history["val_losses"].append(val_metrics["loss"])
        history["val_accuracies"].append(val_metrics["accuracy"])
        
        # Early stopping and checkpointing
        if val_metrics["accuracy"] > history["best_val_acc"]:
            history["best_val_acc"] = val_metrics["accuracy"]
            patience_counter = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_accuracy": val_metrics["accuracy"],
                "val_metrics": val_metrics,
            }, Path(checkpoint_dir) / "best.pt")
        else:
            patience_counter += 1
        
        if logger:
            logger.log_metrics({
                "classifier_train_loss": avg_train_loss,
                "classifier_val_loss": val_metrics["loss"],
                "classifier_val_acc": val_metrics["accuracy"],
            }, step=epoch)
        
        if progress_callback:
            progress_callback(epoch + 1, epochs, val_metrics["accuracy"])
        
        if patience_counter >= early_stopping_patience:
            if logger:
                logger.logger.info(f"Early stopping at epoch {epoch+1}")
            break
        
        if device.type == "cuda":
            torch.cuda.empty_cache()
    
    # Save final
    torch.save({
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
    }, Path(checkpoint_dir) / "latest.pt")
    
    return history


@torch.no_grad()
def evaluate_classifier(
    model: HistopathologyClassifier,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    mixed_precision: bool = True,
) -> dict:
    """Evaluate classifier on a data loader."""
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    total_loss = 0.0
    num_batches = 0
    
    for images, labels in data_loader:
        images = images.to(device)
        labels = labels.to(device)
        
        with autocast(device_type=device.type, enabled=mixed_precision):
            logits = model(images)
            loss = criterion(logits, labels)
        
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)
        
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        total_loss += loss.item()
        num_batches += 1
    
    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)
    
    metrics = compute_classification_metrics(
        y_true, y_pred, y_prob, num_classes=model.num_classes
    )
    metrics["loss"] = total_loss / max(num_batches, 1)
    
    return metrics
