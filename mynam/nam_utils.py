import torch
from torch import nn
from torch.utils.data import DataLoader
from copy import deepcopy
from typing import Optional, Tuple, List
from tqdm.auto import tqdm
import numpy as np
from torch.optim.lr_scheduler import StepLR
from sklearn.metrics import roc_auc_score

from .nam import * 

class CustomNamLoss(nn.Module):
    def __init__(self, output_penalty: float = 0.0):
        super(CustomNamLoss, self).__init__()
        self.output_penalty = output_penalty
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(self, y_logits: torch.Tensor, y_true: torch.Tensor, feature_outputs: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
        # Base binary cross-entropy loss
        loss = self.bce_loss(y_logits, y_true)
        
        # Add penalty for individual feature network outputs if provided
        if self.output_penalty > 0.0 and feature_outputs is not None:
            penalty = sum(torch.sum(f_out ** 2) for f_out in feature_outputs)
            loss = loss + self.output_penalty * penalty
        
        return loss

def train_bclf_nam(
    model: NAM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    device: Optional[torch.device] = None,
    early_stopping_patience: Optional[int] = 10,
    grad_clip_norm: Optional[float] = None,
    scheduler_step_size: int = 10,
    scheduler_gamma: float = 0.1,
    output_penalty: float = 0.0,  # New parameter
    verbose: bool = True,
) -> Tuple[NAM, List[float], List[float]]:
    """
    Train a NAM model.

    Args:
        model: NAM instance.
        train_loader: DataLoader yielding (X_batch, y_batch) for training.
        val_loader: DataLoader yielding (X_batch, y_batch) for validation.
        epochs: Maximum number of epochs.
        lr: Learning rate for Adam.
        weight_decay: L2 weight decay.
        device: torch.device; defaults to cuda if available else cpu.
        early_stopping_patience: Stop after N epochs without val loss improvement; None disables.
        grad_clip_norm: If set, applies gradient clipping by global norm.
        scheduler_step_size: Period of learning rate decay for StepLR.
        scheduler_gamma: Multiplicative factor of learning rate decay for StepLR.
        output_penalty: Penalty coefficient for individual feature network outputs.
        verbose: Whether to print messages alongside tqdm.

    Returns:
        (best_model, train_losses, val_losses)
    """
    if device is None:
        device = torch.device("cpu")
    
    print(f"Using device: {device}")

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = StepLR(optimizer, step_size=scheduler_step_size, gamma=scheduler_gamma)
    criterion = nn.BCEWithLogitsLoss()

    train_losses: List[float] = []
    val_losses: List[float] = []

    best_val = float("inf")
    best_state = deepcopy(model.state_dict())
    patience_left = early_stopping_patience if early_stopping_patience is not None else None

    epoch_bar = tqdm(range(epochs), desc="Training", unit="epoch")
    for epoch in epoch_bar:
        # Train
        model.train()
        total_loss = 0.0
        total_count = 0

        batch_bar = tqdm(train_loader, desc=f"Train {epoch+1}/{epochs}", leave=False)
        for X_batch, y_batch in batch_bar:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device).float().view(-1)

            optimizer.zero_grad()
            y_logits, feature_outputs = model(X_batch)
            
            # Base loss
            loss = criterion(y_logits, y_batch)
            
            # Add output penalty
            if output_penalty > 0.0 and feature_outputs is not None:
                penalty = sum(torch.sum(f_out ** 2) for f_out in feature_outputs)
                loss = loss + output_penalty * penalty

            loss.backward()

            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

            optimizer.step()

            bs = X_batch.size(0)
            total_loss += loss.item() * bs
            total_count += bs

            batch_bar.set_postfix(loss=loss.item())

        epoch_train_loss = total_loss / max(total_count, 1)
        train_losses.append(epoch_train_loss)

        # Validate
        model.eval()
        val_loss_sum = 0.0
        val_count = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device).float().view(-1)
                y_logits, feature_outputs = model(X_batch)
                
                # Base loss
                loss = criterion(y_logits, y_batch)
                
                # Add output penalty for validation as well
                if output_penalty > 0.0 and feature_outputs is not None:
                    penalty = sum(torch.sum(f_out ** 2) for f_out in feature_outputs)
                    loss = loss + output_penalty * penalty
                
                bs = X_batch.size(0)
                val_loss_sum += loss.item() * bs
                val_count += bs

        epoch_val_loss = val_loss_sum / max(val_count, 1)
        val_losses.append(epoch_val_loss)

        # Step the scheduler
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        epoch_bar.set_postfix(train_loss=f"{epoch_train_loss:.4f}", val_loss=f"{epoch_val_loss:.4f}", lr=f"{current_lr:.2e}")
        if verbose:
            tqdm.write(f"Epoch {epoch+1:03d}/{epochs} - train: {epoch_train_loss:.4f} - val: {epoch_val_loss:.4f} - lr: {current_lr:.2e}")

        # Early stopping
        if epoch_val_loss < best_val - 1e-6:
            best_val = epoch_val_loss
            best_state = deepcopy(model.state_dict())
            if patience_left is not None:
                patience_left = early_stopping_patience
        else:
            if patience_left is not None:
                patience_left -= 1
                if patience_left <= 0:
                    if verbose:
                        tqdm.write("Early stopping.")
                    break

    model.load_state_dict(best_state)
    return model, train_losses, val_losses

def train_reg_nam(
    model: NAM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 50,
    lr: float = 1e-3,
    device: Optional[torch.device] = None,
    early_stopping_patience: Optional[int] = 10,
    loss_fn: str = "mse",  # "mse", "mae", "huber"
    weight_decay: float = 0.0,
    verbose: bool = True,
) -> Tuple[NAM, List[float], List[float]]:
    """
    Train a NAM model for regression.
    """
    if device is None:
        device = torch.device("cpu")

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # Select regression loss function
    if loss_fn == "mse":
        criterion = nn.MSELoss(reduction="mean")
    elif loss_fn == "mae":
        criterion = nn.L1Loss(reduction="mean")
    elif loss_fn == "huber":
        criterion = nn.HuberLoss(reduction="mean")
    else:
        raise ValueError(f"Unsupported loss function: {loss_fn}. Choose from 'mse', 'mae', 'huber'.")

    train_losses: List[float] = []
    val_losses: List[float] = []

    best_val = float("inf")
    best_state = deepcopy(model.state_dict())
    patience_left = early_stopping_patience

    epoch_bar = tqdm(range(epochs), desc="Training", unit="epoch")
    for epoch in epoch_bar:
        # Train
        model.train()
        train_batch_losses = []

        batch_bar = tqdm(train_loader, desc=f"Train {epoch+1}/{epochs}", leave=False)
        for X_batch, y_batch in batch_bar:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            y_pred, _ = model(X_batch)
            loss = criterion(y_pred, y_batch)
            loss.backward()

            optimizer.step()

            train_batch_losses.append(loss.item())
            batch_bar.set_postfix(loss=loss.item())

        epoch_train_loss = sum(train_batch_losses) / len(train_batch_losses)
        train_losses.append(epoch_train_loss)

        # Validate
        model.eval()
        val_batch_losses = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                y_pred, _ = model(X_batch)
                loss = criterion(y_pred, y_batch)
                val_batch_losses.append(loss.item())

        epoch_val_loss = sum(val_batch_losses) / len(val_batch_losses)
        val_losses.append(epoch_val_loss)

        epoch_bar.set_postfix(train_loss=f"{epoch_train_loss:.4f}", val_loss=f"{epoch_val_loss:.4f}")
        if verbose:
            tqdm.write(f"Epoch {epoch+1:03d}/{epochs} - train: {epoch_train_loss:.4f} - val: {epoch_val_loss:.4f}")

        # Early stopping
        if epoch_val_loss < best_val - 1e-6:
            best_val = epoch_val_loss
            best_state = deepcopy(model.state_dict())
            if patience_left is not None:
                patience_left = early_stopping_patience
        else:
            if patience_left is not None:
                patience_left -= 1
                if patience_left <= 0:
                    if verbose:
                        tqdm.write("Early stopping.")
                    break

    model.load_state_dict(best_state)
    return model, train_losses, val_losses


def evaluate_reg_model(model, data_loader, device='cpu'):
    """
    Evaluate a trained regression model on a given dataset.
    
    Args:
        model: The trained model to evaluate
        data_loader: DataLoader containing the evaluation data
        device: Device to run evaluation on (default: 'cpu')
    
    Returns:
        dict: Dictionary containing MSE, RMSE, predictions, and targets
    """
    model.eval()
    predictions = []
    targets = []
    
    model = model.to(device)
    
    with torch.no_grad():
        for batch_X, batch_y in data_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            
            outputs = model(batch_X)[0]
            predictions.extend(outputs.squeeze().cpu().numpy())
            targets.extend(batch_y.cpu().numpy())
    
    predictions = np.array(predictions)
    targets = np.array(targets)
    
    # Calculate metrics
    mse = np.mean((predictions - targets) ** 2)
    rmse = np.sqrt(mse)
    
    return {
        'mse': mse,
        'rmse': rmse,
        'predictions': predictions,
        'targets': targets
    }

def evaluate_bclf_model(model, data_loader, device='cpu'):
    """
    Evaluate a binary classification model on a given dataset.
    
    Args:
        model: The trained model to evaluate
        data_loader: DataLoader containing the evaluation data
        device: Device to run evaluation on (default: 'cpu')
    
    Returns:
        dict: Dictionary containing accuracy, AUC, predictions, and targets
    """
    model.eval()
    predictions = []
    targets = []
    
    model = model.to(device)
    
    with torch.no_grad():
        for batch_X, batch_y in data_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            
            outputs = model(batch_X)
            probabilities = torch.sigmoid(outputs[0])
            
            predictions.extend(probabilities.cpu().numpy())
            targets.extend(batch_y.cpu().numpy())
    
    predictions = np.array(predictions)
    targets = np.array(targets)
    
    # Calculate metrics
    predicted_classes = (predictions > 0.5).astype(int)
    accuracy = (predicted_classes.flatten() == targets).mean()
    auc = roc_auc_score(targets, predictions)
    
    return {
        'accuracy': accuracy,
        'auc': auc,
        'predictions': predictions,
        'targets': targets
    }