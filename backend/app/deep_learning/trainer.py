"""Training & validation loop for 1D CNN and CNN-LSTM with training-only normalization."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, TensorDataset

from backend.app.deep_learning.models import build_dl_model


def compute_channel_stats(epochs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = epochs.mean(axis=(0, 2), keepdims=True).astype(np.float32)
    std = (epochs.std(axis=(0, 2), keepdims=True) + 1e-6).astype(np.float32)
    return mean, std


def standardize_epochs(epochs: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((epochs - mean) / std).astype(np.float32)


def train_dl_fold(
    arch: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    X_eval: np.ndarray,
    n_classes: int,
    dl_cfg: dict[str, Any],
    seed: int = 42,
) -> tuple[np.ndarray, nn.Module, np.ndarray, np.ndarray, list[dict[str, float]]]:
    """Train a deep model with inner participant-level validation for early stopping."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    unique_tr = np.unique(groups_train)
    if len(unique_tr) >= 4:
        inner_cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
        inner_tr, inner_val = next(inner_cv.split(X_train, y_train, groups_train))
    else:
        inner_tr = np.arange(len(X_train))
        inner_val = np.arange(len(X_train))

    mean, std = compute_channel_stats(X_train[inner_tr])
    X_tr_norm = standardize_epochs(X_train[inner_tr], mean, std)
    X_val_norm = standardize_epochs(X_train[inner_val], mean, std)
    X_eval_norm = standardize_epochs(X_eval, mean, std)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_dl_model(
        arch=arch,
        n_ch=X_train.shape[1],
        n_classes=n_classes,
        dropout=float(dl_cfg.get("dropout", 0.5)),
    ).to(device)

    counts = np.bincount(y_train[inner_tr], minlength=n_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (n_classes * counts)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(dl_cfg.get("lr", 1e-3)),
        weight_decay=float(dl_cfg.get("weight_decay", 1e-2)),
    )
    epochs_budget = int(dl_cfg.get("epochs", 25))
    patience = int(dl_cfg.get("patience", 7))
    batch_size = int(dl_cfg.get("batch_size", 32))

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_norm), torch.from_numpy(y_train[inner_tr]).long()),
        batch_size=batch_size,
        shuffle=True,
    )
    val_x_t = torch.from_numpy(X_val_norm).to(device)
    val_y_t = torch.from_numpy(y_train[inner_val]).long().to(device)

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: list[dict[str, float]] = []

    for epoch_idx in range(1, epochs_budget + 1):
        model.train()
        running_loss = 0.0
        correct_tr = 0
        for bx, by in tr_loader:
            bx = bx.to(device) + 0.02 * torch.randn_like(bx.to(device))
            by = by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(bx)
            correct_tr += int((logits.argmax(dim=-1) == by).sum().item())

        tr_loss = running_loss / max(1, len(X_tr_norm))
        tr_acc = correct_tr / max(1, len(X_tr_norm))

        model.eval()
        with torch.no_grad():
            val_logits = model(val_x_t)
            val_loss = float(criterion(val_logits, val_y_t).item())
            val_acc = float((val_logits.argmax(dim=-1) == val_y_t).float().mean().item())

        history.append(
            {
                "epoch": epoch_idx,
                "train_loss": round(tr_loss, 4),
                "val_loss": round(val_loss, 4),
                "train_acc": round(tr_acc, 4),
                "val_acc": round(val_acc, 4),
            }
        )

        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        eval_logits = model(torch.from_numpy(X_eval_norm).to(device))
        probs = torch.softmax(eval_logits, dim=-1).cpu().numpy()

    return probs, model.cpu(), mean, std, history
